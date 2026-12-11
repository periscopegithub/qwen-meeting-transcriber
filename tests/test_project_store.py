import copy
import json
import math
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_store import ConflictError, PresetStore, ProjectStore, ValidationError
import project_store


OPTIONS = {'language': 'auto', 'context': '會議背景：HVAC。\nNames: Chan Wai Ming',
           'separate_speakers': True, 'speakers': None}


class Projects(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / 'Meeting 原錄音.wav'
        with wave.open(str(self.source), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(b'\0\0' * 16000 * 5)
        self.source_bytes = self.source.read_bytes()
        self.store = ProjectStore(self.base / 'projects')
        self.project = self.store.create(self.source, OPTIONS)
        self.pid = self.project['id']
        self.store.set_audio(self.pid, self.source, 5.0)
        self.result = {
            'text': 'Hello, everyone. The budget is ready.', 'languages': ['English'],
            'duration_seconds': 5.0,
            'segments': [
                {'start': .2, 'end': 2.0, 'speaker': 'Speaker 1', 'text': 'Hello everyone'},
                {'start': 2.2, 'end': 4.5, 'speaker': 'Speaker 2', 'text': 'The budget is ready'},
            ],
            'words': [
                {'start': .2, 'end': .8, 'text': 'Hello', 'speaker': 'Speaker 1'},
                {'start': 1.0, 'end': 2.0, 'text': 'everyone', 'speaker': 'Speaker 1'},
                {'start': 2.2, 'end': 2.5, 'text': 'The', 'speaker': 'Speaker 2'},
                {'start': 2.5, 'end': 3.0, 'text': 'budget', 'speaker': 'Speaker 2'},
                {'start': 3.0, 'end': 3.5, 'text': 'is', 'speaker': 'Speaker 2'},
                {'start': 3.5, 'end': 4.5, 'text': 'ready', 'speaker': 'Speaker 2'},
            ], 'models': ['ASR', 'aligner', 'diarizer'],
        }

    def complete(self):
        return self.store.finish_transcription(self.pid, copy.deepcopy(self.result))

    def test_project_owns_recording_and_reopens_without_model_imports(self):
        owned = Path(self.project['source_path'])
        self.assertNotEqual(owned, self.source)
        self.assertEqual(owned.read_bytes(), self.source_bytes)
        self.assertEqual(self.store.load(self.pid)['options']['context'], OPTIONS['context'])
        self.assertTrue(Path(self.store.load(self.pid)['review_path']).is_file())
        self.assertEqual(self.store.list_projects()[0]['id'], self.pid)
        reopened = ProjectStore(self.base / 'projects').load(self.pid)
        self.assertEqual(reopened['name'], 'Meeting 原錄音')

    def test_finish_sets_stable_ids_languages_and_immutable_original(self):
        project = self.complete()
        self.assertEqual(project['revision'], 1)
        ids = [item['id'] for item in project['result']['segments']]
        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(all(item['language'] == 'English' for item in project['result']['segments']))
        self.assertEqual({word['segment_id'] for word in project['result']['words']}, set(ids))
        original = self.store.project_dir(self.pid) / 'original/transcript.json'
        before = original.read_bytes()
        with self.assertRaises(ConflictError):
            self.store.finish_transcription(self.pid, self.result, expected_revision=1)
        self.assertEqual(original.read_bytes(), before)

    def test_edit_invalidates_word_alignment_and_exports_current_text(self):
        project = self.complete()
        original_file = self.store.project_dir(self.pid) / 'original/transcript.json'
        original_bytes = original_file.read_bytes()
        sections = copy.deepcopy(project['result']['segments'])
        sections[0]['text'] = 'Good morning, everyone.'
        edited = self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.assertEqual(edited['revision'], 2)
        self.assertEqual(edited['needs_realign'], [sections[0]['id']])
        self.assertIsNone(edited['result']['words'])
        exports = self.store.export_paths(self.pid)
        document = json.loads(Path(exports['json']).read_text(encoding='utf-8'))
        self.assertIsNone(document['words'])
        self.assertEqual(document['alignment_status'], 'needs_realign')
        self.assertIn('Good morning, everyone.', Path(exports['transcript']).read_text(encoding='utf-8-sig'))
        self.assertIn('Good morning, everyone.', Path(exports['subtitles']).read_text(encoding='utf-8-sig'))
        self.assertEqual(original_file.read_bytes(), original_bytes)

    def test_speaker_alias_and_assignment_do_not_invalidate_alignment(self):
        project = self.complete()
        sections = copy.deepcopy(project['result']['segments'])
        sections[0]['speaker'] = 'Speaker 2'
        aliases = {'Speaker 1': '陳先生', 'Speaker 2': 'Alice'}
        edited = self.store.save_edits(self.pid, 1, sections, aliases)
        self.assertEqual(edited['needs_realign'], [])
        self.assertEqual(edited['result']['words'][0]['speaker'], 'Speaker 2')
        paths = self.store.export_paths(self.pid)
        self.assertIn('Alice: Hello everyone', Path(paths['speakers']).read_text(encoding='utf-8-sig'))
        document = json.loads(Path(paths['json']).read_text(encoding='utf-8'))
        self.assertEqual(document['speaker_names']['Speaker 1'], '陳先生')
        self.assertEqual(document['segments'][0]['speaker'], 'Speaker 2')
        self.assertEqual(document['segments'][0]['speaker_name'], 'Alice')

    def test_two_tabs_cannot_overwrite_newer_edits(self):
        project = self.complete()
        sections = project['result']['segments']
        self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        second_tab = ProjectStore(self.base / 'projects')
        with self.assertRaises(ConflictError):
            second_tab.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.assertEqual(second_tab.load(self.pid)['revision'], 2)

    def test_all_timing_validation_failures_leave_project_unchanged(self):
        project = self.complete()
        original_bytes = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        bad_values = [(-1, 1), (1, 1), (2, 1), (float('nan'), 1), (0, float('inf')), (.2, 2.3), (.2, 6)]
        for start, end in bad_values:
            with self.subTest(start=start, end=end):
                sections = copy.deepcopy(project['result']['segments'])
                sections[0].update(start=start, end=end)
                with self.assertRaises(ValidationError):
                    self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
                self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), original_bytes)
        for modify in ('remove', 'reorder', 'newid'):
            sections = copy.deepcopy(project['result']['segments'])
            if modify == 'remove': sections.pop()
            if modify == 'reorder': sections.reverse()
            if modify == 'newid': sections[0]['id'] = 'changed'
            with self.assertRaises(ValidationError):
                self.store.save_edits(self.pid, 1, sections, project['speaker_names'])

    def test_one_millisecond_overlap_is_rejected_without_saving(self):
        project = self.complete()
        before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        sections = copy.deepcopy(project['result']['segments'])
        sections[1]['start'] = sections[0]['end'] - .001
        with self.assertRaises(ValidationError) as raised:
            self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.assertEqual(raised.exception.code, 'overlap')
        self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)

    def test_one_millisecond_beyond_recording_is_rejected_without_saving(self):
        project = self.complete()
        before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        sections = copy.deepcopy(project['result']['segments'])
        sections[-1]['end'] = project['duration_seconds'] + .001
        with self.assertRaises(ValidationError) as raised:
            self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.assertEqual(raised.exception.code, 'invalid_time')
        self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)

    def test_180_point_001_second_section_is_rejected_without_saving(self):
        result = copy.deepcopy(self.result)
        result.update(duration_seconds=200, words=[])
        result['segments'][0].update(start=0, end=180)
        result['segments'][1].update(start=180.5, end=199.5)
        project = self.store.finish_transcription(self.pid, result)
        before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        sections = copy.deepcopy(project['result']['segments'])
        sections[0]['end'] = 180.001
        with self.assertRaises(ValidationError) as raised:
            self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.assertEqual(raised.exception.code, 'section_too_long')
        self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)

    def test_rounded_machine_duration_accepts_matching_millisecond_endpoint(self):
        self.store.set_audio(self.pid, self.source, 67.541875)
        result = copy.deepcopy(self.result)
        result.update(duration_seconds=67.542, words=[])
        result['segments'][-1]['end'] = 67.542
        project = self.store.finish_transcription(self.pid, result)
        self.assertEqual(project['duration_seconds'], 67.542)
        self.assertEqual(project['result']['segments'][-1]['end'], 67.542)

    def test_realign_is_atomic_revision_guarded_and_uses_global_times(self):
        project = self.complete()
        sections = copy.deepcopy(project['result']['segments'])
        for section in sections:
            section['text'] = section['text'] + '!'
        edited = self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        first, second = [section['id'] for section in sections]
        before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        with self.assertRaises(ValidationError):
            self.store.commit_alignment(self.pid, 2, {first: [{'start': .2, 'end': 1.8, 'text': 'Hello everyone'}]})
        with self.assertRaises(ValidationError):
            self.store.commit_alignment(self.pid, 2, {
                first: [{'start': .2, 'end': 1.8, 'text': 'Hello everyone'}],
                second: [{'start': .1, 'end': 4, 'text': 'wrong offset'}],
            })
        self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)
        with self.assertRaises(ConflictError):
            self.store.commit_alignment(self.pid, 1, {})
        aligned = self.store.commit_alignment(self.pid, edited['revision'], {
            first: [{'start': .2, 'end': 1.8, 'text': 'Hello everyone!'}],
            second: [{'start': 2.2, 'end': 4.4, 'text': 'The budget is ready!'}],
        })
        self.assertEqual(aligned['revision'], 3)
        self.assertEqual(aligned['needs_realign'], [])
        self.assertEqual(aligned['status'], 'completed')
        self.assertEqual(aligned['result']['words'][1]['start'], 2.2)
        self.assertEqual(aligned['result']['words'][1]['speaker'], 'Speaker 2')

    def test_blank_correction_can_be_aligned_without_fabricated_words(self):
        project = self.complete()
        sections = copy.deepcopy(project['result']['segments'])
        sections[0]['text'] = ''
        edited = self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        aligned = self.store.commit_alignment(self.pid, edited['revision'], {sections[0]['id']: []})
        self.assertEqual(len(aligned['result']['words']), 4)
        subtitles = Path(self.store.export_paths(self.pid)['subtitles']).read_text(encoding='utf-8-sig')
        self.assertNotIn('Hello', subtitles)

    def test_stop_status_does_not_erase_edits_or_change_revision(self):
        project = self.complete()
        sections = copy.deepcopy(project['result']['segments'])
        sections[0]['text'] = 'Corrected text'
        edited = self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.store.update_status(self.pid, 'running', stage='realign')
        with self.assertRaises(ConflictError):
            self.store.save_edits(self.pid, 2, sections, project['speaker_names'])
        with self.assertRaises(ConflictError):
            self.store.delete(self.pid)
        stopped = self.store.update_status(self.pid, 'cancelled', stage='cancelled')
        self.assertEqual(stopped['revision'], edited['revision'])
        self.assertEqual(stopped['needs_realign'], edited['needs_realign'])
        self.assertEqual(stopped['result']['segments'][0]['text'], 'Corrected text')

    def test_job_status_reconciliation_preserves_data_and_matches_owner(self):
        project = self.complete()
        sections = copy.deepcopy(project['result']['segments'])
        sections[0]['text'] = 'Saved correction'
        edited = self.store.save_edits(self.pid, 1, sections, project['speaker_names'])
        self.store.update_status(self.pid, 'realigning', active_job_id='current-job',
                                 runner={'pid': 123, 'started': 1.5})
        current = self.store.load(self.pid)
        saved = self.store.update_job_status(self.pid, 'interrupted', 'current-job', 2, 'worker exited')
        self.assertEqual(saved['status'], 'interrupted')
        self.assertEqual(saved['error'], 'worker exited')
        self.assertEqual(saved['revision'], edited['revision'])
        self.assertEqual(saved['result'], edited['result'])
        self.assertEqual(saved['needs_realign'], edited['needs_realign'])
        self.assertEqual(saved['runner'], current['runner'])
        self.assertEqual(saved['active_job_id'], 'current-job')
        # Terminal projects cannot be replaced by an arriving older status.
        before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        ignored = self.store.update_job_status(self.pid, 'failed', 'current-job', 2, 'late event')
        self.assertEqual(ignored, saved)
        self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)

    def test_late_job_or_wrong_revision_cannot_overwrite_current_generation(self):
        self.complete()
        for owner, incoming, base in [('new-job', 'old-job', 1), (None, 'old-job', 1),
                                       ('new-job', 'new-job', 3), ('new-job', 'new-job', -1)]:
            with self.subTest(owner=owner, incoming=incoming, base=base):
                self.store.update_status(self.pid, 'running', active_job_id=owner)
                before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
                returned = self.store.update_job_status(self.pid, 'interrupted', incoming, base)
                self.assertEqual(returned['status'], 'running')
                self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)

    def test_legacy_status_reconciliation_rejects_runner_records_and_allows_base_plus_one(self):
        self.complete()
        self.store.update_status(self.pid, 'running', runner={'pid': 123, 'started': 1.5})
        before = (self.store.project_dir(self.pid) / 'project.json').read_bytes()
        self.store.update_job_status(self.pid, 'interrupted', 'legacy-job', 1)
        self.assertEqual((self.store.project_dir(self.pid) / 'project.json').read_bytes(), before)
        self.store.update_status(self.pid, 'running', runner=None)
        reconciled = self.store.update_job_status(self.pid, 'interrupted', 'legacy-job', 0)
        self.assertEqual(reconciled['status'], 'interrupted')
        self.assertEqual(reconciled['revision'], 1)

    def test_created_project_can_be_reconciled_after_pre_spawn_crash(self):
        reconciled = self.store.update_job_status(self.pid, 'interrupted', 'pending-job', 0)
        self.assertEqual(reconciled['status'], 'interrupted')
        self.assertEqual(reconciled['revision'], 0)
        self.assertIsNone(reconciled['result'])

    def test_project_paths_and_deletion_stay_inside_owned_root(self):
        for project_id in ['..', '../outside', str(self.source), 'a' * 31, 'a' * 32 + '/..']:
            with self.assertRaises(ValidationError):
                self.store.project_dir(project_id)
        self.complete()
        self.store.rename(self.pid, '更新的會議')
        self.assertEqual(self.store.load(self.pid)['name'], '更新的會議')
        self.store.delete(self.pid)
        self.assertFalse(self.store.project_dir(self.pid).exists())
        self.assertEqual(self.source.read_bytes(), self.source_bytes)

    def test_saved_media_path_cannot_escape_project(self):
        path = self.store.project_dir(self.pid) / 'project.json'
        document = json.loads(path.read_text(encoding='utf-8'))
        document['review_path'] = str(self.source)
        path.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaises(ValidationError):
            self.store.load(self.pid)

    def test_preview_is_bounded_and_rejects_invalid_interval(self):
        path = Path(self.store.preview(self.pid, .5, 1.75))
        self.assertTrue(path.is_relative_to(self.store.project_dir(self.pid)))
        with wave.open(str(path), 'rb') as audio:
            self.assertAlmostEqual(audio.getnframes() / audio.getframerate(), 1.25, places=3)
        with self.assertRaises(ValidationError):
            self.store.preview(self.pid, 4, 6)


class Presets(unittest.TestCase):
    def test_only_explicit_saves_persist_and_preserve_exact_unicode_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'presets.json'
            store = PresetStore(path)
            self.assertEqual(store.list_presets(), [])
            self.assertFalse(path.exists())
            preset = store.save('部門會議', OPTIONS)
            self.assertEqual(PresetStore(path).list_presets()[0]['options']['context'], OPTIONS['context'])
            with self.assertRaises(ValidationError):
                store.save('部門會議', OPTIONS)
            changed = dict(OPTIONS, language='Cantonese')
            updated = store.save('部門會議', changed, preset_id=preset['id'])
            self.assertEqual(updated['id'], preset['id'])
            self.assertEqual(store.rename(preset['id'], '每星期會議')['name'], '每星期會議')
            store.delete(preset['id'])
            self.assertEqual(store.list_presets(), [])

    def test_invalid_choices_or_speaker_count_are_not_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PresetStore(Path(directory) / 'presets.json')
            for options in [dict(OPTIONS, language='繁體中文'), dict(OPTIONS, speakers=1.5),
                            dict(OPTIONS, speakers=0), dict(OPTIONS, speakers=float('inf')),
                            dict(OPTIONS, context=12)]:
                with self.assertRaises(ValidationError):
                    store.save('Invalid', options)
            self.assertEqual(store.list_presets(), [])


class AtomicReplacement(unittest.TestCase):
    def test_transient_sharing_lock_retries_json_and_text_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            for filename, writer, value, expected in [
                ('document.json', project_store.atomic_json, {'message': '新資料'}, '新資料'),
                ('transcript.txt', project_store._atomic_text, '新資料', '新資料'),
            ]:
                with self.subTest(filename=filename):
                    path = Path(directory) / filename
                    path.write_text('old', encoding='utf-8')
                    real_replace = project_store.os.replace
                    attempts = []
                    def locked_then_replace(source, target):
                        attempts.append(1)
                        self.assertEqual(path.read_text(encoding='utf-8'), 'old')
                        if len(attempts) < 3:
                            raise PermissionError('simulated Windows sharing lock')
                        return real_replace(source, target)
                    with patch.object(project_store.os, 'replace', side_effect=locked_then_replace), \
                         patch.object(project_store.time, 'sleep') as sleep:
                        writer(path, value)
                    self.assertEqual(len(attempts), 3)
                    self.assertEqual(sleep.call_count, 2)
                    self.assertIn(expected, path.read_text(encoding='utf-8-sig'))

    def test_permanent_permission_error_is_bounded_and_keeps_old_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'project.json'
            path.write_text('old', encoding='utf-8')
            with patch.object(project_store.os, 'replace', side_effect=PermissionError('locked')) as replace, \
                 patch.object(project_store.time, 'sleep') as sleep:
                with self.assertRaises(PermissionError):
                    project_store.atomic_json(path, {'new': True})
            self.assertEqual(replace.call_count, 8)
            self.assertEqual(sleep.call_count, 7)
            self.assertEqual(path.read_text(), 'old')
            self.assertEqual([item.name for item in Path(directory).iterdir()], ['project.json'])


if __name__ == '__main__':
    unittest.main()
