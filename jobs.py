"""Owned subprocess jobs, durable status, cancellation, and restart reconciliation."""
from __future__ import annotations
import atexit
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
ACTIVE = {'created', 'queued', 'running', 'waiting_gpu', 'realigning'}
TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}
SPAWN_GRACE_SECONDS = 10


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.02 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


class JobManager:
    def __init__(self, store, jobs_root=None):
        self.store = store
        self.root = Path(jobs_root) if jobs_root else ROOT / 'runtime' / 'jobs'
        self.root.mkdir(parents=True, exist_ok=True)
        self._guard = threading.RLock()
        self._jobs = {}
        self._processes = {}
        self.owner_pid = os.getpid()
        self.owner_started = psutil.Process().create_time()
        self._closed = False
        self.recover_interrupted()
        atexit.register(self.shutdown)

    def _store_root(self):
        return str(Path(self.store.root).resolve())

    def _process_state(self, pid, started):
        """Visibility failures are UNKNOWN, never evidence that a process died."""
        if pid is None or started is None:
            return 'unknown'
        try:
            process = psutil.Process(int(pid))
            if not process.is_running():
                return 'dead'
            if abs(process.create_time() - float(started)) >= 0.05:
                return 'different'
            return 'alive'
        except psutil.NoSuchProcess:
            return 'dead'
        except (psutil.AccessDenied, psutil.Error, OSError, TypeError, ValueError):
            return 'unknown'

    def _same_process(self, pid, started):
        return self._process_state(pid, started) == 'alive'

    def _owned_worker(self, meta):
        if not self._same_process(meta.get('pid'), meta.get('process_started')):
            return None
        try:
            process = psutil.Process(meta['pid'])
            command = [str(item).lower() for item in process.cmdline()]
            worker = str((ROOT / 'worker.py').resolve()).lower()
            request = str(Path(meta['request_path']).resolve()).lower()
            if worker in command and request in command:
                return process
        except (psutil.Error, KeyError):
            pass
        return None

    def _can_stop(self, meta):
        return meta.get('owner_pid') == self.owner_pid and abs(meta.get('owner_started', 0) - self.owner_started) < .05

    def _kill_tree(self, process):
        suspended, postorder = [], []
        def freeze_tree(node):
            try:
                node.suspend()
            except psutil.NoSuchProcess:
                return
            suspended.append(node)
            # Freeze each parent before enumerating direct children: it cannot
            # spawn a child between this enumeration and freezing the next level.
            try:
                children = node.children(recursive=False)
            except psutil.NoSuchProcess:
                return
            for child in children:
                freeze_tree(child)
            postorder.append(node)
        try:
            freeze_tree(process)
            # Windows virtualenv python.exe can be a launcher whose child is the
            # actual lock holder. Wait bottom-up, preserving that lock until every
            # GPU-capable descendant is gone, then stop the launcher last.
            for node in postorder:
                try:
                    node.terminate()
                except psutil.NoSuchProcess:
                    continue
                _, alive = psutil.wait_procs([node], timeout=3)
                for item in alive:
                    try:
                        item.kill()
                    except psutil.NoSuchProcess:
                        pass
                if alive:
                    _, alive = psutil.wait_procs(alive, timeout=3)
                if alive:
                    raise RuntimeError('An owned worker process has not exited. Try Stop again before starting another GPU job.')
            suspended.clear()
        finally:
            for node in reversed(suspended):
                try:
                    node.resume()
                except psutil.NoSuchProcess:
                    pass

    def recover_interrupted(self):
        """Only reconcile matching projects; never restart inference implicitly."""
        # First select the latest job for each project. An old job must never
        # reconcile or interrupt a newer generation while the directory is scanned.
        for metadata_path in self.root.glob('*/job.json'):
            meta = _read(metadata_path)
            if not meta or meta.get('store_root') != self._store_root():
                continue
            try:
                self.store.load(meta['project_id'])
            except Exception:
                continue
            previous = self._jobs.get(meta['project_id'])
            if previous and previous.get('created_at', 0) > meta.get('created_at', 0):
                continue
            self._jobs[meta['project_id']] = meta
        for meta in self._jobs.values():
            status = _read(meta['status_path'], {})
            if (not meta.get('pid') or meta.get('process_started') is None) and status.get('pid'):
                meta.update(pid=status['pid'], process_started=status.get('process_started'))
            if status.get('state') in ACTIVE:
                owner_state = self._process_state(meta.get('owner_pid'), meta.get('owner_started'))
                worker_state = self._process_state(meta.get('pid'), meta.get('process_started'))
                if worker_state == 'dead':
                    self._terminal(meta, 'interrupted', 'The worker exited before this job finished.')
                elif owner_state == 'dead' and worker_state == 'alive':
                    worker = self._owned_worker(meta)
                    if worker is not None:
                        self._kill_tree(worker)
                        self._terminal(meta, 'interrupted', 'The application closed before this job finished.')
                elif (owner_state == 'dead' and meta.get('pid') is None and
                      time.time() - meta.get('created_at', time.time()) > SPAWN_GRACE_SECONDS):
                    self._terminal(meta, 'interrupted', 'The application closed before the worker was started.')
            else:
                self._reconcile_terminal(meta, status)
        # CLI processes and a pre-launch failure have a project-side ownership
        # record even if there is no manager job metadata.
        for summary in self.store.list_projects():
            if summary.get('status') not in ACTIVE - {'created'}:
                continue
            project = self.store.load(summary['id'])
            meta = self._jobs.get(project['id'])
            if meta and (project.get('active_job_id') == meta['job_id'] or
                         ('active_job_id' not in project and not project.get('runner'))):
                continue
            runner = project.get('runner') or {}
            if runner:
                state = self._process_state(runner.get('pid'), runner.get('started'))
                if state == 'dead':
                    self.store.update_status(project['id'], 'interrupted', error='The command-line worker exited before finishing.')
            else:
                self.store.update_status(project['id'], 'interrupted', error='No worker ownership record was saved. No process was stopped.')

    def _reconcile_terminal(self, meta, status):
        if status.get('state') not in TERMINAL:
            return
        project = self._load_project_if_present(meta['project_id'])
        if project is None:
            return
        if project.get('status') not in ACTIVE:
            return
        if 'active_job_id' in project and project.get('active_job_id') != meta['job_id']:
            return
        # An independently running CLI/direct operation is not this old job.
        runner = project.get('runner') or {}
        if project.get('active_job_id') is None and runner and self._process_state(runner.get('pid'), runner.get('started')) != 'dead':
            return
        base = meta.get('base_revision')
        if base is None:
            request = _read(meta.get('request_path', ''), {})
            base = request.get('expected_revision') if meta.get('kind') == 'realign' else 0
        if base is not None and project['revision'] not in (int(base), int(base) + 1):
            return
        try:
            self.store.update_job_status(meta['project_id'], status['state'], meta['job_id'], int(base or 0),
                                         error=status.get('error'))
        except Exception:
            if (self.store.project_dir(meta['project_id']) / 'project.json').exists():
                raise

    def _terminal(self, meta, state, error=None):
        status = _read(meta['status_path'], {})
        status.update(project_id=meta['project_id'], kind=meta['kind'], state=state, stage=state,
                      current=None, total=None, error=error, updated_at=time.time())
        _write(meta['status_path'], status)
        self._reconcile_terminal(meta, status)
        return status

    def _refresh(self, meta):
        status = _read(meta['status_path'], {'state': 'queued', 'stage': 'preparing'})
        if (not meta.get('pid') or meta.get('process_started') is None) and status.get('pid'):
            meta.update(pid=status['pid'], process_started=status.get('process_started'))
        process = self._processes.get(meta['job_id'])
        code = process.poll() if process is not None else None
        if status.get('state') in ACTIVE:
            if (process is not None and code is not None) or self._process_state(meta.get('pid'), meta.get('process_started')) == 'dead':
                status = self._terminal(meta, 'interrupted', 'The worker exited before saving a completed result.')
            elif (meta.get('pid') is None and self._process_state(meta.get('owner_pid'), meta.get('owner_started')) == 'dead'
                  and time.time() - meta.get('created_at', time.time()) > SPAWN_GRACE_SECONDS):
                status = self._terminal(meta, 'interrupted', 'The application closed before the worker was started.')
        else:
            self._reconcile_terminal(meta, status)
        return status

    def active_project_id(self):
        with self._guard:
            for project_id, meta in self._jobs.items():
                if self._load_project_if_present(project_id) is None:
                    continue
                if self._refresh(meta).get('state') in ACTIVE:
                    return project_id
        return None

    def _load_project_if_present(self, project_id):
        try:
            return self.store.load(project_id)
        except Exception:
            # Completed job metadata remains after the user deletes its project.
            # Preserve errors for existing but damaged documents.
            if not (self.store.project_dir(project_id) / 'project.json').exists():
                return None
            raise

    def _start(self, project_id, kind, expected_revision=None):
        with self._guard:
            if self._closed:
                raise RuntimeError('The application is closing.')
            if self.active_project_id():
                raise RuntimeError('Another recording is being processed. Stop it or wait for it to finish.')
            project = self.store.load(project_id)
            if expected_revision is not None and project['revision'] != expected_revision:
                from project_store import ConflictError
                raise ConflictError('This project changed in another window. Reload it first.')
            job_id = uuid.uuid4().hex
            folder = self.root / job_id
            folder.mkdir()
            status_path, request_path = folder / 'status.json', folder / 'request.json'
            request = {'kind': kind, 'job_id': job_id, 'project_id': project_id, 'store_root': self._store_root(),
                       'expected_revision': expected_revision, 'base_revision': project['revision'],
                       'status_path': str(status_path.resolve())}
            _write(request_path, request)
            _write(status_path, {'project_id': project_id, 'kind': kind, 'state': 'queued', 'stage': 'preparing',
                                'current': None, 'total': None, 'error': None, 'updated_at': time.time()})
            log_path = folder / 'worker.log'
            meta = {'job_id': job_id, 'project_id': project_id, 'kind': kind,
                    'created_at': time.time(), 'store_root': self._store_root(), 'pid': None,
                    'process_started': None, 'owner_pid': self.owner_pid, 'owner_started': self.owner_started,
                    'base_revision': project['revision'],
                    'request_path': str(request_path.resolve()), 'status_path': str(status_path.resolve()),
                    'log_path': str(log_path.resolve())}
            self._jobs[project_id] = meta
            # Persist ownership before setting the document busy or spawning.
            _write(folder / 'job.json', meta)
            self.store.update_status(project_id, 'queued', active_job_id=job_id,
                                     runner={'pid': self.owner_pid, 'started': self.owner_started, 'kind': 'launcher'})
            python = ROOT / '.venv' / 'Scripts' / 'python.exe' if os.name == 'nt' else Path(sys.executable)
            environment = os.environ.copy()
            environment.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1')
            process = None
            try:
                with log_path.open('wb') as log:
                    process = subprocess.Popen([str(python), '-u', str(ROOT / 'worker.py'), '--request', str(request_path.resolve())],
                                  cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  env=environment, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                self._processes[job_id] = process
                meta['pid'] = process.pid
                try:
                    meta['process_started'] = psutil.Process(process.pid).create_time()
                except psutil.Error:
                    # The owned Popen remains authoritative; visibility may be
                    # temporarily unavailable across Windows security contexts.
                    meta['process_started'] = None
                _write(folder / 'job.json', meta)
            except Exception as error:
                # A post-spawn metadata failure must not leave an untracked
                # child running behind a document incorrectly marked failed.
                if process is not None:
                    if process.poll() is None:
                        worker = self._owned_worker(meta)
                        if worker is None:
                            raise RuntimeError('Startup failed, but the worker is still tracked. Its ownership could not be verified; stop it before starting another job.') from error
                        try:
                            self._kill_tree(worker)
                        except Exception as cleanup_error:
                            raise RuntimeError('Startup failed and the worker has not exited. It remains tracked; use Stop before starting another job.') from cleanup_error
                    process.wait(timeout=5)
                self._terminal(meta, 'failed', str(error))
                raise
            return project_id

    def start_transcription(self, source, options):
        with self._guard:
            if self.active_project_id():
                raise RuntimeError('Another recording is being processed. Stop it or wait for it to finish.')
            project = self.store.create(Path(source), options)
            return self._start(project['id'], 'transcribe')

    def start_realignment(self, project_id, expected_revision):
        project = self.store.load(project_id)
        if not project.get('needs_realign'):
            return project_id
        return self._start(project_id, 'realign', expected_revision)

    def snapshot(self, project_id):
        if not project_id:
            return {'state': 'idle', 'stage': 'idle', 'current': None, 'total': None, 'log_tail': '', 'error': None}
        with self._guard:
            project = self._load_project_if_present(project_id)
            if project is None:
                return {'project_id': project_id, 'state': 'idle', 'stage': 'idle', 'current': None,
                        'total': None, 'log_tail': '', 'error': None, 'project_missing': True}
            meta = self._jobs.get(project_id)
            if meta is None:
                return {'project_id': project_id, 'state': project.get('status', 'idle'),
                        'stage': project.get('status', 'idle'), 'current': None, 'total': None, 'log_tail': '', 'error': None}
            status = dict(self._refresh(meta))
            try:
                with Path(meta['log_path']).open('rb') as source:
                    source.seek(max(0, source.seek(0, 2) - 24_000))
                    tail = source.read().decode('utf-8', errors='replace')
            except OSError:
                tail = ''
            status.update(project_id=project_id, kind=meta['kind'], log_tail=tail)
            return status

    def stop(self, project_id):
        with self._guard:
            meta = self._jobs.get(project_id)
            if meta is None or self._refresh(meta).get('state') not in ACTIVE:
                return self.snapshot(project_id)
            if not self._can_stop(meta):
                raise RuntimeError('This job belongs to another application window. Stop it from that window.')
            worker = self._owned_worker(meta)
            if worker is not None:
                self._kill_tree(worker)
            elif self._process_state(meta.get('pid'), meta.get('process_started')) != 'dead':
                raise RuntimeError('Worker ownership could not be verified. It was not stopped.')
            process = self._processes.get(meta['job_id'])
            if process is not None:
                process.wait(timeout=5)
            self._terminal(meta, 'cancelled')
            return self.snapshot(project_id)

    def shutdown(self):
        with self._guard:
            if self._closed:
                return
            for project_id, meta in list(self._jobs.items()):
                if self._can_stop(meta):
                    try:
                        self.stop(project_id)
                    except Exception:
                        pass
            self._closed = True
