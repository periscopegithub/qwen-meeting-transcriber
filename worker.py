"""Private child-process entry point for one transcription or realignment job."""
from __future__ import annotations
import argparse
import json
import os
import time
import traceback
from pathlib import Path
import psutil

from transcribe import atomic_json, realign_project, run_project
from project_store import ProjectStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    store = ProjectStore(Path(request['store_root']))
    project_id = request['project_id']
    status_path = Path(request['status_path'])
    snapshot = {'project_id': project_id, 'kind': request['kind'], 'state': 'running',
                'stage': 'preparing', 'current': None, 'total': None, 'error': None,
                'pid': os.getpid(), 'process_started': psutil.Process().create_time(), 'updated_at': time.time()}
    job_id = request.get('job_id') or args.request.parent.name

    def emit(stage, **fields):
        snapshot.update(stage=stage, current=None, total=None, updated_at=time.time())
        snapshot.update(fields)
        atomic_json(status_path, snapshot)

    def set_project_terminal(state, error=None):
        base = request.get('base_revision', request.get('expected_revision') or 0)
        store.update_job_status(project_id, state, job_id, base, error=error)

    try:
        emit('preparing')
        if request['kind'] == 'transcribe':
            run_project(store, project_id, emit, job_id=job_id)
        elif request['kind'] == 'realign':
            realign_project(store, project_id, int(request['expected_revision']), emit, job_id=job_id)
        else:
            raise ValueError('Unknown inference job type.')
        set_project_terminal('completed')
        snapshot.update(state='completed', stage='completed', current=None, total=None)
        emit('completed')
        return 0
    except BaseException as error:
        traceback.print_exc()
        try:
            set_project_terminal('failed', str(error))
        except Exception:
            traceback.print_exc()
        snapshot.update(state='failed', stage='failed', error=str(error), error_type=type(error).__name__)
        emit('failed')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
