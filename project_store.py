"""Durable local recordings, transcript revisions, exports, and explicit presets.

This module does not import the speech models. project.json is the authoritative
editing document; the original recognition output is never rewritten.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parent
ACTIVE_STATUSES = {'creating', 'queued', 'running', 'waiting', 'waiting_gpu', 'preparing', 'realigning'}
PROJECT_ID = re.compile(r'^[a-f0-9]{32}$')
SUPPORTED_LANGUAGES = ('Chinese', 'Cantonese', 'English', 'German', 'Spanish', 'French',
                       'Italian', 'Portuguese', 'Russian', 'Korean', 'Japanese')


class ValidationError(ValueError):
    def __init__(self, message, code='invalid_value', field=None):
        super().__init__(message)
        self.code, self.field = code, field


class ConflictError(RuntimeError):
    def __init__(self, message='This project changed in another window. Reload it before saving.', code='conflict', field=None):
        super().__init__(message)
        self.code, self.field = code, field


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _replace_with_retry(source, target):
    """Allow brief Windows sharing locks without exposing a partial document."""
    for attempt in range(8):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.25))


def atomic_json(path, data):
    """Replace a complete JSON document, never an in-place partial write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8', newline='\n') as output:
            json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')
            output.flush()
            os.fsync(output.fileno())
        _replace_with_retry(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def _atomic_text(path, text, encoding='utf-8-sig'):
    path = Path(path)
    handle, temp_name = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding=encoding, newline='\n') as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        _replace_with_retry(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError('The saved project could not be read.', 'project_unreadable') from error


def _name(value, field='name'):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError('Enter a name.', 'name_required', field)
    if any(ord(char) < 32 for char in value):
        raise ValidationError('Names cannot contain control characters.', 'invalid_name', field)
    return value.strip()


def validate_options(options):
    """Keep canonical choices and exact hint text separate from UI localization."""
    options = copy.deepcopy(options or {})
    language = options.get('language', 'auto')
    if language is None:
        language = 'auto'
    if language not in ('auto', *SUPPORTED_LANGUAGES):
        raise ValidationError('Choose a supported meeting language.', 'invalid_language', 'language')
    context = options.get('context', '')
    if not isinstance(context, str):
        raise ValidationError('Recognition hints must be text.', 'invalid_context', 'context')
    separate = options.get('separate_speakers', True)
    if not isinstance(separate, bool):
        raise ValidationError('Separate speakers must be on or off.', 'invalid_speakers', 'separate_speakers')
    speakers = options.get('speakers')
    if speakers is not None:
        if isinstance(speakers, bool) or not isinstance(speakers, (int, float)) or not math.isfinite(speakers) or speakers != int(speakers) or speakers < 1:
            raise ValidationError('The speaker count must be a positive whole number.', 'invalid_speakers', 'speakers')
        speakers = int(speakers)
    return {'language': language, 'context': context, 'separate_speakers': separate, 'speakers': speakers}


def _seconds(value, field):
    if isinstance(value, bool):
        raise ValidationError('Enter a finite time in seconds.', 'invalid_time', field)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValidationError('Enter a finite time in seconds.', 'invalid_time', field) from None
    if not math.isfinite(result):
        raise ValidationError('Enter a finite time in seconds.', 'invalid_time', field)
    return result


def _timestamp(value, subtitle=False):
    total = max(0, round(float(value) * 1000))
    hours, total = divmod(total, 3_600_000)
    minutes, total = divmod(total, 60_000)
    seconds, milliseconds = divmod(total, 1000)
    return f'{hours:02}:{minutes:02}:{seconds:02}' + (f',{milliseconds:03}' if subtitle else '')


def _export_document(project):
    result = copy.deepcopy(project.get('result') or {})
    aliases = project.get('speaker_names', {})
    for segment in result.get('segments', []):
        segment['speaker_name'] = aliases.get(segment['speaker'], segment['speaker'])
    if result.get('words') is not None:
        for word in result.get('words', []):
            word['speaker_name'] = aliases.get(word.get('speaker'), word.get('speaker', 'Unlabeled'))
    result.update({'project_id': project['id'], 'revision': project['revision'],
                   'speaker_names': copy.deepcopy(aliases),
                   'needs_realign': list(project.get('needs_realign', [])),
                   'alignment_status': 'needs_realign' if project.get('needs_realign') else 'current',
                   'options': copy.deepcopy(project.get('options', {}))})
    if project.get('needs_realign'):
        result['words'] = None
    return result


def _write_exports(directory, result):
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_text(directory / 'transcript.txt', result.get('text', '') + '\n')
    lines, captions = [], []
    for segment in result.get('segments', []):
        text = segment.get('text', '')
        if not text.strip():
            continue
        speaker = segment.get('speaker_name', segment.get('speaker', 'Unlabeled'))
        lines.append(f"[{_timestamp(segment['start'])}] {speaker}: {text}")
        captions.append(f"{len(captions) + 1}\n{_timestamp(segment['start'], True)} --> {_timestamp(segment['end'], True)}\n{speaker}: {text}\n")
    _atomic_text(directory / 'speakers.txt', '\n'.join(lines) + '\n')
    _atomic_text(directory / 'subtitles.srt', '\n'.join(captions))
    atomic_json(directory / 'transcript.json', result)


class ProjectStore:
    def __init__(self, root=None):
        self.root = Path(root if root is not None else ROOT / 'Transcripts').resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / '.locks').mkdir(exist_ok=True)

    def project_dir(self, project_id):
        if not isinstance(project_id, str) or not PROJECT_ID.fullmatch(project_id):
            raise ValidationError('Invalid project identifier.', 'invalid_project')
        directory = (self.root / project_id).resolve()
        if directory.parent != self.root:
            raise ValidationError('The project path is outside the project directory.', 'unsafe_path')
        return directory

    def _lock(self, project_id):
        self.project_dir(project_id)
        return FileLock(str(self.root / '.locks' / (project_id + '.lock')), timeout=15)

    def _load(self, project_id):
        directory = self.project_dir(project_id)
        project = _read_json(directory / 'project.json')
        if project.get('id') != project_id:
            raise ValidationError('The saved project identifier is invalid.', 'invalid_project')
        for key in ('source_path', 'review_path'):
            path = project.get(key)
            if path and not Path(path).resolve().is_relative_to(directory):
                raise ValidationError('A saved media path is outside this project.', 'unsafe_path')
        return project

    def load(self, project_id):
        with self._lock(project_id):
            return self._load(project_id)

    def _write(self, project):
        project['updated_at'] = _now()
        atomic_json(self.project_dir(project['id']) / 'project.json', project)
        return copy.deepcopy(project)

    def _check_revision(self, project, expected_revision):
        if project['revision'] != expected_revision:
            raise ConflictError()

    def _check_editable(self, project):
        if project.get('status') in ACTIVE_STATUSES:
            raise ConflictError('Wait for the current job to finish or stop it before editing.', 'busy')
        if not project.get('result'):
            raise ValidationError('This project does not have a completed transcript to edit.', 'no_transcript')

    def create(self, source, options):
        source = Path(source).expanduser().resolve()
        if not source.is_file():
            raise ValidationError('Choose an existing recording.', 'recording_required', 'recording')
        options = validate_options(options)
        project_id = uuid.uuid4().hex
        directory = self.project_dir(project_id)
        directory.mkdir()
        owned_source = directory / ('recording' + source.suffix.lower())
        # The source is copied; the user's original recording is never modified.
        shutil.copy2(source, owned_source)
        now = _now()
        project = {'id': project_id, 'name': source.stem, 'created_at': now, 'updated_at': now,
                   'source_name': source.name, 'source_path': str(owned_source),
                   'review_path': str(directory / 'review.wav'), 'duration_seconds': None,
                   'options': options, 'status': 'created', 'revision': 0,
                   'result': None, 'speaker_names': {}, 'needs_realign': [], 'alignment_by_segment': {}}
        with self._lock(project_id):
            return self._write(project)

    def list_projects(self):
        projects = []
        for directory in self.root.iterdir():
            if not directory.is_dir() or not PROJECT_ID.fullmatch(directory.name):
                continue
            try:
                project = self.load(directory.name)
            except (ValidationError, OSError):
                continue
            projects.append({key: project.get(key) for key in
                             ('id', 'name', 'created_at', 'updated_at', 'status', 'revision',
                              'duration_seconds', 'source_name', 'options')})
        return sorted(projects, key=lambda project: project.get('created_at') or '', reverse=True)

    def set_audio(self, project_id, review_path, duration_seconds):
        duration = _seconds(duration_seconds, 'duration')
        if duration <= 0:
            raise ValidationError('The recording has no audio duration.', 'empty_audio')
        source = Path(review_path).resolve()
        if not source.is_file():
            raise ValidationError('Decoded recording was not found.', 'audio_missing')
        with self._lock(project_id):
            project = self._load(project_id)
            target = self.project_dir(project_id) / 'review.wav'
            if source != target:
                shutil.copy2(source, target)
            project.update(review_path=str(target), duration_seconds=duration)
            return self._write(project)

    def update_status(self, project_id, status, **fields):
        protected = {'id', 'source_path', 'review_path', 'options', 'revision', 'result',
                     'needs_realign', 'alignment_by_segment', 'speaker_names'}
        if protected.intersection(fields):
            raise ValidationError('Status updates cannot replace transcript data.', 'invalid_status')
        with self._lock(project_id):
            project = self._load(project_id)
            project['status'] = str(status)
            project.update(copy.deepcopy(fields))
            return self._write(project)

    def update_job_status(self, project_id, status, job_id, base_revision, error=None):
        """Reconcile a terminal worker status only for its active project revision.

        This check and the write share one project lock so another server cannot
        start a newer generation between ownership validation and persistence.
        A legacy project with no ownership fields is reconciled conservatively;
        a CLI runner or another job's explicit owner is never overwritten.
        """
        with self._lock(project_id):
            project = self._load(project_id)
            if project.get('status') not in {'created', 'queued', 'running', 'waiting_gpu', 'realigning'}:
                return project
            if (isinstance(base_revision, bool) or not isinstance(base_revision, int)
                    or project.get('revision') not in {base_revision, base_revision + 1}):
                return project
            if 'active_job_id' in project:
                if project['active_job_id'] != job_id:
                    return project
            elif project.get('runner') is not None:
                return project
            project['status'] = status
            project['error'] = error
            return self._write(project)

    def _segments(self, segments, duration, original_ids=None):
        if not isinstance(segments, list):
            raise ValidationError('Transcript sections must be a list.', 'invalid_sections')
        clean, ids, previous_end = [], [], 0.0
        for index, section in enumerate(segments):
            if not isinstance(section, dict):
                raise ValidationError('Invalid transcript section.', 'invalid_sections')
            item = copy.deepcopy(section)
            section_id = item.get('id') or f'seg-{index + 1:06}'
            if not isinstance(section_id, str) or section_id in ids or not section_id:
                raise ValidationError('Section identifiers must be unique.', 'invalid_sections')
            start, end = _seconds(item.get('start'), 'start'), _seconds(item.get('end'), 'end')
            if not (0 <= start < end <= duration + 1e-6):
                raise ValidationError(f'Section {index + 1}: use 0 ≤ start < end ≤ recording duration.', 'invalid_time', 'start')
            end = min(end, duration)
            if end - start > 180.000001:
                raise ValidationError(f'Section {index + 1}: each section must be 180 seconds or shorter.', 'section_too_long', 'end')
            if index and start < previous_end - 1e-6:
                raise ValidationError(f'Section {index + 1} overlaps the previous section.', 'overlap', 'start')
            if not isinstance(item.get('text', ''), str):
                raise ValidationError('Section text must be text.', 'invalid_text', 'text')
            if not isinstance(item.get('speaker', 'Unlabeled'), str) or not item.get('speaker', 'Unlabeled'):
                raise ValidationError('Choose a speaker.', 'invalid_speaker', 'speaker')
            item.update(id=section_id, start=start, end=end, speaker=item.get('speaker', 'Unlabeled'), text=item.get('text', ''))
            item.setdefault('language', None)
            ids.append(section_id)
            clean.append(item)
            previous_end = end
        if original_ids is not None and ids != original_ids:
            raise ValidationError('Existing sections cannot be added, removed, or reordered.', 'invalid_sections')
        return clean

    def _normalize_words(self, words, segments, duration):
        by_id = {section['id']: section for section in segments}
        alignments = {section['id']: [] for section in segments}
        for word in words or []:
            item = copy.deepcopy(word)
            start = _seconds(item.get('start'), 'word_start')
            end = _seconds(item.get('end'), 'word_end')
            if not (0 <= start <= end <= duration + 0.001) or not isinstance(item.get('text'), str):
                raise ValidationError('Invalid word alignment.', 'invalid_alignment')
            section_id = item.get('segment_id')
            if section_id not in by_id:
                if not segments:
                    raise ValidationError('Words require transcript sections.', 'invalid_alignment')
                section_id = max(segments, key=lambda section: (
                    max(0.0, min(end, section['end']) - max(start, section['start'])),
                    -max(section['start'] - end, start - section['end'], 0.0)))['id']
            section = by_id[section_id]
            item.update(start=start, end=min(end, duration), segment_id=section_id, speaker=section['speaker'])
            alignments[section_id].append(item)
        return alignments

    def _refresh_words(self, project):
        result = project['result']
        if project['needs_realign']:
            result['words'] = None
            return
        words = []
        for section in result['segments']:
            for original in project['alignment_by_segment'].get(section['id'], []):
                item = copy.deepcopy(original)
                item.update(segment_id=section['id'], speaker=section['speaker'])
                words.append(item)
        result['words'] = sorted(words, key=lambda word: (word['start'], word['end']))

    def finish_transcription(self, project_id, result, expected_revision=0):
        with self._lock(project_id):
            project = self._load(project_id)
            self._check_revision(project, expected_revision)
            if project.get('result') is not None or (self.project_dir(project_id) / 'original').exists():
                raise ConflictError('The original transcript is already saved.', 'original_exists')
            result = copy.deepcopy(result)
            duration = _seconds(result.get('duration_seconds', project.get('duration_seconds')), 'duration')
            if duration <= 0:
                raise ValidationError('The recording duration is invalid.', 'empty_audio')
            sections = self._segments(result.get('segments', []), duration)
            languages = result.get('languages') or []
            for section in sections:
                if not section.get('language') and len(languages) == 1:
                    section['language'] = languages[0]
            result.update(segments=sections, duration_seconds=duration)
            result.setdefault('text', '\n'.join(section['text'] for section in sections))
            alignments = self._normalize_words(result.get('words') or [], sections, duration)
            project.update(result=result, duration_seconds=duration, status='completed', revision=1,
                           speaker_names={section['speaker']: section['speaker'] for section in sections},
                           needs_realign=[], alignment_by_segment=alignments)
            self._refresh_words(project)
            original = copy.deepcopy(result)
            original['speaker_names'] = copy.deepcopy(project['speaker_names'])
            _write_exports(self.project_dir(project_id) / 'original', original)
            saved = self._write(project)
            _write_exports(self.project_dir(project_id), _export_document(saved))
            return saved

    def save_edits(self, project_id, expected_revision, segments, speaker_names):
        with self._lock(project_id):
            project = self._load(project_id)
            self._check_revision(project, expected_revision)
            self._check_editable(project)
            old = project['result']['segments']
            sections = self._segments(segments, project['duration_seconds'], [section['id'] for section in old])
            known = set(project['speaker_names']) | {section['speaker'] for section in old}
            if not isinstance(speaker_names, dict) or not set(speaker_names).issubset(known):
                raise ValidationError('Speaker names must refer to existing speakers.', 'invalid_speaker', 'speaker')
            aliases = {speaker: _name(speaker_names.get(speaker, project['speaker_names'].get(speaker, speaker)), 'speaker_name') for speaker in known}
            dirty = set(project.get('needs_realign', []))
            for before, after in zip(old, sections):
                if after['speaker'] not in known:
                    raise ValidationError('Choose an existing speaker.', 'invalid_speaker', 'speaker')
                if any(before.get(key) != after.get(key) for key in ('start', 'end', 'text')):
                    dirty.add(after['id'])
                # A hidden language value cannot be modified by caption editing.
                after['language'] = before.get('language')
            project['result']['segments'] = sections
            project['result']['text'] = '\n'.join(section['text'] for section in sections if section['text'].strip())
            project['speaker_names'] = aliases
            project['needs_realign'] = [section['id'] for section in sections if section['id'] in dirty]
            project['revision'] += 1
            self._refresh_words(project)
            saved = self._write(project)
            _write_exports(self.project_dir(project_id), _export_document(saved))
            return saved

    def commit_alignment(self, project_id, expected_revision, alignments):
        with self._lock(project_id):
            project = self._load(project_id)
            self._check_revision(project, expected_revision)
            dirty = set(project.get('needs_realign', []))
            if not isinstance(alignments, dict) or set(alignments) != dirty:
                raise ValidationError('Realignment must finish every changed section before saving.', 'incomplete_alignment')
            sections = {section['id']: section for section in project['result']['segments']}
            normalized = {}
            for section_id, words in alignments.items():
                section = sections[section_id]
                if not isinstance(words, list) or (section['text'].strip() and not words):
                    raise ValidationError('The corrected text could not be aligned.', 'invalid_alignment')
                normalized[section_id] = []
                previous = section['start']
                for word in words:
                    item = copy.deepcopy(word)
                    start, end = _seconds(item.get('start'), 'word_start'), _seconds(item.get('end'), 'word_end')
                    if (start < section['start'] - 0.001 or end > section['end'] + 0.001
                            or start > end or start < previous - 0.001 or not isinstance(item.get('text'), str)):
                        raise ValidationError('Updated words must stay within their section and remain ordered.', 'invalid_alignment')
                    item.update(start=max(start, section['start']), end=min(end, section['end']),
                                speaker=section['speaker'], segment_id=section_id)
                    normalized[section_id].append(item)
                    previous = start
            project['alignment_by_segment'].update(normalized)
            project['needs_realign'] = []
            project['revision'] += 1
            project['status'] = 'completed'
            self._refresh_words(project)
            saved = self._write(project)
            _write_exports(self.project_dir(project_id), _export_document(saved))
            return saved

    def export_paths(self, project_id):
        with self._lock(project_id):
            project = self._load(project_id)
            if not project.get('result'):
                raise ValidationError('No completed transcript is available yet.', 'no_transcript')
            directory = self.project_dir(project_id)
            _write_exports(directory, _export_document(project))
            return {key: str(directory / filename) for key, filename in
                    [('transcript', 'transcript.txt'), ('speakers', 'speakers.txt'),
                     ('subtitles', 'subtitles.srt'), ('json', 'transcript.json')]}

    def preview(self, project_id, start, end):
        project = self.load(project_id)
        start, end = _seconds(start, 'start'), _seconds(end, 'end')
        duration = project.get('duration_seconds')
        if duration is None or not (0 <= start < end <= duration) or end - start > 180:
            raise ValidationError('Choose a valid section of 180 seconds or less.', 'invalid_time')
        source = Path(project['review_path'])
        if not source.is_file():
            raise ValidationError('The saved review recording is unavailable.', 'audio_missing')
        directory = self.project_dir(project_id) / 'previews'
        directory.mkdir(exist_ok=True)
        identity = hashlib.sha256(f'{start:.9f}:{end:.9f}'.encode()).hexdigest()[:20]
        target = directory / (identity + '.wav')
        if not target.exists():
            import soundfile as sf
            with sf.SoundFile(source) as audio:
                first = int(round(start * audio.samplerate))
                count = max(1, int(round(end * audio.samplerate)) - first)
                audio.seek(first)
                samples = audio.read(frames=count, dtype='float32')
                handle, temp_name = tempfile.mkstemp(suffix='.wav', dir=directory)
                os.close(handle)
                try:
                    sf.write(temp_name, samples, audio.samplerate, subtype='PCM_16')
                    os.replace(temp_name, target)
                finally:
                    Path(temp_name).unlink(missing_ok=True)
        return str(target)

    def rename(self, project_id, name):
        name = _name(name)
        with self._lock(project_id):
            project = self._load(project_id)
            project['name'] = name
            return self._write(project)

    def delete(self, project_id):
        with self._lock(project_id):
            project = self._load(project_id)
            if project.get('status') in ACTIVE_STATUSES:
                raise ConflictError('Stop the running job before deleting this project.', 'busy')
            # Re-resolve immediately before recursive deletion; never accept a UI path.
            directory = self.project_dir(project_id)
            if directory.parent != self.root or directory == self.root:
                raise ValidationError('Refusing to delete outside the project directory.', 'unsafe_path')
            shutil.rmtree(directory)


class PresetStore:
    def __init__(self, path=None):
        self.path = Path(path if path is not None else ROOT / 'runtime' / 'presets.json').resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.path) + '.lock', timeout=15)

    def _load(self):
        return _read_json(self.path) if self.path.exists() else []

    def list_presets(self):
        with self.lock:
            return copy.deepcopy(self._load())

    def save(self, name, options, preset_id=None):
        name, options = _name(name), validate_options(options)
        with self.lock:
            presets = self._load()
            if any(item['name'].casefold() == name.casefold() and item['id'] != preset_id for item in presets):
                raise ValidationError('A preset with that name already exists.', 'duplicate_preset', 'name')
            if preset_id is not None and not any(item['id'] == preset_id for item in presets):
                raise ValidationError('The preset no longer exists.', 'preset_missing')
            preset = {'id': preset_id or uuid.uuid4().hex, 'name': name, 'options': options}
            presets = [item for item in presets if item['id'] != preset['id']] + [preset]
            atomic_json(self.path, presets)
            return copy.deepcopy(preset)

    def rename(self, preset_id, name):
        with self.lock:
            presets = self._load()
            current = next((item for item in presets if item['id'] == preset_id), None)
            if current is None:
                raise ValidationError('The preset no longer exists.', 'preset_missing')
            name = _name(name)
            if any(item['name'].casefold() == name.casefold() and item['id'] != preset_id for item in presets):
                raise ValidationError('A preset with that name already exists.', 'duplicate_preset', 'name')
            current['name'] = name
            atomic_json(self.path, presets)
            return copy.deepcopy(current)

    def delete(self, preset_id):
        with self.lock:
            presets = self._load()
            if not any(item['id'] == preset_id for item in presets):
                raise ValidationError('The preset no longer exists.', 'preset_missing')
            atomic_json(self.path, [item for item in presets if item['id'] != preset_id])
