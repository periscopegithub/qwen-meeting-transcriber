import contextlib
import copy
import json
import sys
import tempfile
import subprocess
import shutil
import time
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch, Mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import transcribe
import jobs
from project_store import ProjectStore


class FakeAligner:
    def __init__(self):
        self.calls = []

    def align(self, **kwargs):
        self.calls.append(kwargs)
        return [[types.SimpleNamespace(text=kwargs['text'], start_time=.1, end_time=.5)]]


class FakeASR:
    def __init__(self, language='English'):
        self.language = language
        self.calls = []
        self.forced_aligner = FakeAligner()

    def transcribe(self, **kwargs):
        self.calls.append(kwargs)
        return [types.SimpleNamespace(text='Project Qwen', language=self.language)]


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.source = self.folder / 'meeting sample.wav'
        sf.write(self.source, np.ones(16000 * 6, dtype=np.float32) * .1, 16000)
        self.store = ProjectStore(self.folder / 'projects')

    def tearDown(self):
        self.temp.cleanup()

    def create_project(self):
        return self.store.create(self.source, {'language': 'English', 'context': 'Exact prompt\n陳先生',
                                'separate_speakers': True, 'speakers': 2})

    def finish_fixture(self):
        project = self.create_project()
        self.store.set_audio(project['id'], self.source, 6.)
        words = [dict(start=.5, end=1., text='one', speaker='Speaker 1', language='English', segment_id='s000001'),
                 dict(start=2.5, end=3., text='two', speaker='Speaker 2', language='English', segment_id='s000002')]
        result = {'text': 'one two', 'languages': ['English'], 'duration_seconds': 6., 'words': words,
                  'segments': [dict(id='s000001', start=.5, end=1., text='one', speaker='Speaker 1', language='English'),
                               dict(id='s000002', start=2.5, end=3., text='two', speaker='Speaker 2', language='English')],
                  'models': ['Qwen/Qwen3-ASR-1.7B', 'Qwen/Qwen3-ForcedAligner-0.6B']}
        return self.store.finish_transcription(project['id'], result)

    def test_context_and_language_passed_to_every_chunk(self):
        model = FakeASR()
        samples = np.ones(16000 * 4, dtype=np.float32)
        splitter = Mock(return_value=[(samples[:32000], 0.), (samples[32000:], 2.)])
        prompt = 'Names: Chan\n術語：HVAC'
        stages = []
        text, languages, words = transcribe.recognize(samples, 'English', self.folder, context=prompt,
                        emit=lambda stage, **fields: stages.append(stage), model=model, splitter=splitter)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual([call['context'] for call in model.calls], [prompt, prompt])
        self.assertEqual([call['language'] for call in model.calls], ['English', 'English'])
        self.assertTrue(all(call['return_time_stamps'] is False for call in model.calls))
        self.assertEqual([word['start'] for word in words], [.1, 2.1])
        self.assertEqual(stages, ['transcribing', 'aligning', 'transcribing', 'aligning'])
        self.assertEqual(languages, ['English', 'English'])
        self.assertEqual(splitter.call_args.kwargs['max_chunk_sec'], 30.)

    def test_auto_language_stays_auto_and_unsupported_keeps_raw_text(self):
        model = FakeASR(language='Arabic')
        samples = np.ones(16000, dtype=np.float32)
        with self.assertRaises(transcribe.UnsupportedAlignmentError):
            transcribe.recognize(samples, 'auto', self.folder, model=model,
                                splitter=lambda *a, **k: [(samples, 0)])
        self.assertIsNone(model.calls[0]['language'])
        self.assertEqual(model.forced_aligner.calls, [])
        self.assertIn('Project Qwen', (self.folder / 'recognized.txt').read_text(encoding='utf-8-sig'))
        self.assertEqual(json.loads((self.folder / 'progress.json').read_text())['recognized_parts'], 1)

    def test_canonical_alignment_language_options(self):
        for language in transcribe.ALIGNMENT_LANGUAGES:
            self.assertEqual(transcribe.normalize_language(language.lower()), language)
        self.assertEqual(transcribe.normalize_language('Mandarin Chinese'), 'Chinese')
        self.assertIsNone(transcribe.normalize_language('auto'))
        with self.assertRaises(ValueError):
            transcribe.normalize_language('Hindi')

    def test_common_runner_honors_speaker_options_and_context(self):
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
        for separate in [True, False]:
            project = self.create_project()
            if not separate:
                # Build separate project rather than mutate recognition history.
                project = self.store.create(self.source, {'language': 'auto', 'context': 'My hints',
                                            'separate_speakers': False, 'speakers': None})
            def recognition(samples, language, folder, context='', emit=None):
                self.assertEqual(context, project['options']['context'])
                return 'test', ['English'], [dict(start=.2, end=.8, text='test', language='English')]
            with patch.dict(sys.modules, {'torch': fake_torch}), \
                 patch.object(transcribe, 'gpu_session', lambda emit=None: contextlib.nullcontext()), \
                 patch.object(transcribe, 'recognize', side_effect=recognition), \
                 patch.object(transcribe, 'diarize_isolated', return_value=[dict(start=0, end=6, speaker='Speaker 1')]) as diarizer:
                result = transcribe.run_project(self.store, project['id'], lambda *a, **k: None)
            self.assertEqual(diarizer.call_count, int(separate))
            if separate:
                self.assertEqual(diarizer.call_args.args[1], 2)
            self.assertTrue(Path(result['review_path']).is_file())
            self.assertEqual(result['result']['segments'][0]['speaker'], 'Speaker 1' if separate else 'Unlabeled')

    def test_realign_offsets_and_blank_corrections(self):
        project = self.finish_fixture()
        edited = copy.deepcopy(project['result']['segments'])
        edited[0].update(text='changed', start=.6, end=1.4)
        edited[1]['text'] = ''
        project = self.store.save_edits(project['id'], project['revision'], edited, project['speaker_names'])
        fake_aligner = FakeAligner()
        factory = types.SimpleNamespace(from_pretrained=lambda *a, **k: fake_aligner)
        fake_torch = types.SimpleNamespace(bfloat16='bfloat16', float32='float32', cuda=types.SimpleNamespace(is_available=lambda: True))
        with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': types.SimpleNamespace(Qwen3ForcedAligner=factory)}), \
             patch.object(transcribe, 'gpu_session', lambda emit=None: contextlib.nullcontext()), \
             patch.object(transcribe, 'free_gpu'):
            aligned = transcribe.realign_project(self.store, project['id'], project['revision'], lambda *a, **k: None)
        self.assertEqual(len(fake_aligner.calls), 1)
        self.assertEqual(aligned['needs_realign'], [])
        self.assertEqual(aligned['result']['words'][0]['start'], .7)
        self.assertEqual(aligned['result']['words'][0]['speaker'], 'Speaker 1')

    def test_alignment_failure_never_commits_partial_results(self):
        project = self.finish_fixture()
        edited = copy.deepcopy(project['result']['segments'])
        edited[0]['text'] = 'changed one'
        edited[1]['text'] = 'changed two'
        project = self.store.save_edits(project['id'], project['revision'], edited, project['speaker_names'])
        fake = FakeAligner()
        successful = fake.align
        count = [0]
        def fail_second(**kwargs):
            count[0] += 1
            if count[0] == 2:
                raise RuntimeError('simulated alignment failure')
            return successful(**kwargs)
        fake.align = fail_second
        factory = types.SimpleNamespace(from_pretrained=lambda *a, **k: fake)
        fake_torch = types.SimpleNamespace(bfloat16='bfloat16', float32='float32', cuda=types.SimpleNamespace(is_available=lambda: True))
        with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': types.SimpleNamespace(Qwen3ForcedAligner=factory)}), \
             patch.object(transcribe, 'gpu_session', lambda emit=None: contextlib.nullcontext()), \
             patch.object(transcribe, 'free_gpu'), self.assertRaises(RuntimeError):
            transcribe.realign_project(self.store, project['id'], project['revision'], lambda *a, **k: None)
        after = self.store.load(project['id'])
        self.assertEqual(after['revision'], project['revision'])
        self.assertEqual(after['needs_realign'], project['needs_realign'])
        self.assertIsNone(after['result']['words'])

    def test_cuda_oom_retries_current_chunk_on_cpu_with_exact_hints(self):
        failed, fallback = FakeASR(), FakeASR()
        failed.transcribe = Mock(side_effect=RuntimeError('CUDA out of memory.'))
        samples = np.ones(32000, dtype=np.float32)
        prompt = '陳先生\nNames exactly as typed'
        with patch.object(transcribe, 'load_asr', side_effect=[failed, fallback]) as loader, \
             patch.object(transcribe, 'free_gpu'):
            text, languages, words = transcribe.recognize(samples, 'Chinese', self.folder, context=prompt,
                            splitter=lambda *a, **k: [(samples[:16000], 0), (samples[16000:], 1)])
        self.assertEqual(loader.call_args_list[-1].kwargs, {'force_cpu': True})
        self.assertEqual(failed.transcribe.call_args.kwargs['context'], prompt)
        self.assertEqual([call['context'] for call in fallback.calls], [prompt, prompt])
        self.assertEqual([word['start'] for word in words], [.1, 1.1])

    def test_cuda_oom_alignment_retries_without_recognizing_again(self):
        original, fallback = FakeASR(), FakeAligner()
        original.forced_aligner.align = Mock(side_effect=RuntimeError('CUDA out of memory.'))
        samples = np.ones(16000, dtype=np.float32)
        with patch.object(transcribe, 'load_asr', return_value=original), \
             patch.object(transcribe, 'load_forced_aligner', return_value=fallback) as loader, \
             patch.object(transcribe, 'free_gpu'):
            text, languages, words = transcribe.recognize(samples, 'English', self.folder,
                                    splitter=lambda *a, **k: [(samples, 0)])
        self.assertEqual(len(original.calls), 1)
        self.assertEqual(loader.call_args.kwargs, {'force_cpu': True})
        self.assertEqual(len(fallback.calls), 1)
        self.assertEqual(words[0]['text'], 'Project Qwen')

    def test_low_ram_recognizes_all_chunks_and_releases_asr_before_alignment(self):
        events, asr_refs, calls = [], [], []
        prompt = 'Exact hints\n陳先生'
        samples = np.ones(64000, dtype=np.float32)
        def make_asr(*args, **kwargs):
            events.append('load_asr')
            result = FakeASR()
            result.local_memory_policy = {'mode': 'cpu', 'dtype': 'bfloat16'}
            def transcribe_part(**fields):
                events.append('transcribe')
                calls.append(fields)
                return [types.SimpleNamespace(text='Project Qwen', language='English')]
            result.transcribe = transcribe_part
            asr_refs.append(weakref.ref(result))
            return result
        def make_aligner(*args, **kwargs):
            self.assertIsNone(asr_refs[0](), 'ASR weights must be released before aligner loading')
            self.assertEqual(kwargs, {'force_cpu': True, 'prefer_bfloat16': True})
            events.append('load_aligner')
            result = FakeAligner()
            original_align = result.align
            def align(**fields):
                events.append('align')
                return original_align(**fields)
            result.align = align
            return result
        with patch.object(transcribe, 'load_speech_model', side_effect=make_asr), \
             patch.object(transcribe, 'load_forced_aligner', side_effect=make_aligner), \
             patch.object(transcribe, 'free_gpu'):
            text, languages, words = transcribe.recognize(samples, 'auto', self.folder, context=prompt,
                        splitter=lambda *a, **k: [(samples[:32000], 0.), (samples[32000:], 2.)])
        self.assertEqual(events, ['load_asr', 'transcribe', 'transcribe', 'load_aligner', 'align', 'align'])
        self.assertEqual([call['context'] for call in calls], [prompt, prompt])
        self.assertEqual([call['language'] for call in calls], [None, None])
        self.assertEqual(text, 'Project Qwen\nProject Qwen')
        self.assertEqual(languages, ['English', 'English'])
        self.assertEqual([word['start'] for word in words], [.1, 2.1])
        progress = json.loads((self.folder / 'progress.json').read_text(encoding='utf-8'))
        self.assertEqual(progress['phase'], 'completed')
        self.assertEqual(progress['completed_parts'], 2)
        self.assertEqual([chunk['offset_seconds'] for chunk in progress['recognized_chunks']], [0., 2.])

    def test_low_ram_unsupported_language_keeps_checkpoint_before_aligner_load(self):
        model = FakeASR(language='Arabic')
        model.alignment_deferred = True
        model.forced_aligner = None
        samples = np.ones(16000, dtype=np.float32)
        with patch.object(transcribe, 'load_asr', return_value=model), \
             patch.object(transcribe, 'load_forced_aligner') as aligner, \
             patch.object(transcribe, 'free_gpu'), self.assertRaises(transcribe.UnsupportedAlignmentError):
            transcribe.recognize(samples, 'auto', self.folder, splitter=lambda *a, **k: [(samples, 0)])
        aligner.assert_not_called()
        self.assertEqual(len(model.calls), 1)
        progress = json.loads((self.folder / 'progress.json').read_text(encoding='utf-8'))
        self.assertEqual(progress['recognized_chunks'][0]['language'], 'Arabic')
        self.assertIn('Project Qwen', (self.folder / 'recognized.txt').read_text(encoding='utf-8-sig'))

    def test_midway_cuda_oom_defers_remaining_cpu_alignment(self):
        original, fallback, aligner = FakeASR(), FakeASR(), FakeAligner()
        initial_calls = []
        def initial_transcription(**kwargs):
            initial_calls.append(kwargs)
            if len(initial_calls) == 2:
                raise RuntimeError('CUDA out of memory')
            return [types.SimpleNamespace(text='first', language='English')]
        original.transcribe = initial_transcription
        fallback.alignment_deferred = True
        fallback.forced_aligner = None
        samples = np.ones(48000, dtype=np.float32)
        with patch.object(transcribe, 'load_asr', side_effect=[original, fallback]), \
             patch.object(transcribe, 'load_forced_aligner', return_value=aligner) as loader, \
             patch.object(transcribe, 'free_gpu'):
            text, languages, words = transcribe.recognize(samples, 'English', self.folder, context='Exact\n陳先生',
                        splitter=lambda *a, **k: [(samples[:16000], 0.), (samples[16000:32000], 1.), (samples[32000:], 2.)])
        self.assertEqual(len(original.forced_aligner.calls), 1)
        self.assertEqual(len(fallback.calls), 2)
        self.assertEqual(len(aligner.calls), 2)
        self.assertEqual(loader.call_args.kwargs, {'force_cpu': True, 'prefer_bfloat16': True})
        self.assertEqual([word['start'] for word in words], [.1, 1.1, 2.1])
        self.assertEqual([call['context'] for call in initial_calls + fallback.calls], ['Exact\n陳先生'] * 4)

    def test_isolated_speakers_exchange_structured_result(self):
        turns = [dict(start=0., end=1., speaker='Speaker 1')]
        def child(*args, **kwargs):
            command = args[0]
            self.assertEqual(command[0], sys.executable)
            self.assertEqual(command[2], '--diarize-request')
            request = json.loads(Path(command[3]).read_text(encoding='utf-8'))
            self.assertEqual(request['speakers'], 2)
            self.assertEqual(request['review_path'], str(self.source.resolve()))
            transcribe.atomic_json(request['result_path'], {'state': 'completed', 'turns': turns})
            return types.SimpleNamespace(returncode=0)
        with patch.object(transcribe.subprocess, 'run', side_effect=child):
            actual = transcribe.diarize_isolated(self.source, 2, self.folder)
        self.assertEqual(actual, turns)
        self.assertFalse((self.folder / '_speaker_request.json').exists())
        self.assertFalse((self.folder / '_speaker_result.json').exists())

    def test_speaker_child_writes_failure_as_structured_error(self):
        request_path = self.folder / 'request.json'
        result_path = self.folder / 'speaker-result.json'
        transcribe.atomic_json(request_path, {'review_path': str(self.source), 'speakers': 2,
                                               'result_path': str(result_path)})
        with patch.object(transcribe, 'diarize', side_effect=RuntimeError('speaker test failure')):
            self.assertEqual(transcribe.diarization_worker(request_path), 1)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(result['state'], 'failed')
        self.assertEqual(result['error'], 'speaker test failure')


class MemoryPolicyTests(unittest.TestCase):
    def test_small_moderate_and_large_gpu_budgets(self):
        gib = transcribe.GIB
        for kind in ('asr', 'aligner'):
            cpu = transcribe.choose_memory_policy(kind, 2 * gib, 32 * gib)
            self.assertEqual(cpu, {'device_map': 'cpu', 'dtype': 'float32', 'mode': 'cpu'})
            gpu = transcribe.choose_memory_policy(kind, 12 * gib, 32 * gib)
            self.assertEqual(gpu['device_map'], 'cuda:0')
            self.assertEqual(gpu['dtype'], 'bfloat16')
        offload = transcribe.choose_memory_policy('asr', 4 * gib, 32 * gib)
        self.assertEqual(offload['device_map'], 'auto')
        self.assertEqual(offload['max_memory'][0], int(2.5 * gib))
        self.assertLess(offload['max_memory']['cpu'], 32 * gib)
        aligner = transcribe.choose_memory_policy('aligner', 3 * gib, 32 * gib, reserve_bytes=int(1.5 * gib))
        self.assertEqual(aligner['mode'], 'offload')
        self.assertEqual(aligner['max_memory'][0], int(1.5 * gib))
        with self.assertRaisesRegex(RuntimeError, 'free RAM'):
            transcribe.choose_memory_policy('asr', 2 * gib, 4 * gib)

    def test_cpu_bfloat16_preserves_weight_and_activation_ram_budget(self):
        gib = transcribe.GIB
        self.assertEqual(transcribe.choose_memory_policy('asr', 2 * gib, 10 * gib)['dtype'], 'bfloat16')
        self.assertEqual(transcribe.choose_memory_policy('aligner', 2 * gib, 4 * gib)['dtype'], 'bfloat16')
        self.assertEqual(transcribe.choose_memory_policy('aligner', 2 * gib, 6 * gib)['dtype'], 'float32')
        self.assertEqual(transcribe.choose_memory_policy('aligner', 2 * gib, 6 * gib,
                                                        prefer_bfloat16=True)['dtype'], 'bfloat16')
        with self.assertRaisesRegex(RuntimeError, 'free RAM'):
            transcribe.choose_memory_policy('asr', 2 * gib, int(5.9 * gib))
        with self.assertRaisesRegex(RuntimeError, 'free RAM'):
            transcribe.choose_memory_policy('aligner', 2 * gib, 2 * gib)

    def test_memory_reading_includes_other_applications(self):
        gib = transcribe.GIB
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True,
                            mem_get_info=lambda *_: (8 * gib, 16 * gib)))
        with patch.object(transcribe.shutil, 'which', return_value='nvidia-smi'), \
             patch.object(transcribe.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='2048\n')):
            self.assertEqual(transcribe.available_cuda_bytes(fake_torch), 2 * gib)

    def test_loads_asr_then_budgets_aligner_with_remaining_memory(self):
        gib = transcribe.GIB
        calls = []
        wrapper = FakeASR()
        aligner = FakeAligner()
        asr_factory = types.SimpleNamespace(from_pretrained=Mock(side_effect=lambda *a, **k: calls.append(('asr', k)) or wrapper))
        aligner_factory = types.SimpleNamespace(from_pretrained=Mock(side_effect=lambda *a, **k: calls.append(('aligner', k)) or aligner))
        fake_torch = types.SimpleNamespace(bfloat16='bf16', float32='fp32', set_num_threads=Mock())
        fake_qwen = types.SimpleNamespace(Qwen3ASRModel=asr_factory, Qwen3ForcedAligner=aligner_factory)
        with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': fake_qwen}), \
             patch.object(transcribe, 'available_cuda_bytes', side_effect=[2 * gib, int(1.8 * gib)]) as available, \
             patch('psutil.virtual_memory', return_value=types.SimpleNamespace(available=32 * gib)):
            result = transcribe.load_asr(lambda *a, **k: None)
        self.assertIs(result.forced_aligner, aligner)
        self.assertEqual([kind for kind, kwargs in calls], ['asr', 'aligner'])
        self.assertTrue(all(kwargs['device_map'] == 'cpu' and kwargs['dtype'] == 'fp32' for kind, kwargs in calls))
        self.assertEqual(calls[0][1]['max_new_tokens'], 4096)
        self.assertEqual(calls[0][1]['max_inference_batch_size'], 1)
        self.assertEqual(available.call_count, 2)
        self.assertNotIn('forced_aligner', calls[0][1])

    def test_model_loading_cuda_oom_falls_back_once(self):
        gib = transcribe.GIB
        factory = types.SimpleNamespace(from_pretrained=Mock(side_effect=[RuntimeError('CUDA out of memory'), FakeAligner()]))
        fake_torch = types.SimpleNamespace(bfloat16='bf16', float32='fp32', set_num_threads=Mock())
        with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': types.SimpleNamespace(Qwen3ForcedAligner=factory)}), \
             patch.object(transcribe, 'available_cuda_bytes', return_value=12 * gib), \
             patch('psutil.virtual_memory', return_value=types.SimpleNamespace(available=32 * gib)), \
             patch.object(transcribe, 'free_gpu'):
            transcribe.load_forced_aligner(lambda *a, **k: None)
        self.assertEqual([call.kwargs['device_map'] for call in factory.from_pretrained.call_args_list], ['cuda:0', 'cpu'])
        self.assertEqual(factory.from_pretrained.call_count, 2)

    def test_compact_cpu_asr_defers_aligner_allocation(self):
        gib = transcribe.GIB
        asr_factory = types.SimpleNamespace(from_pretrained=Mock(return_value=FakeASR()))
        aligner_factory = types.SimpleNamespace(from_pretrained=Mock(return_value=FakeAligner()))
        fake_torch = types.SimpleNamespace(bfloat16='bf16', float32='fp32', set_num_threads=Mock())
        fake_qwen = types.SimpleNamespace(Qwen3ASRModel=asr_factory, Qwen3ForcedAligner=aligner_factory)
        with patch.dict(sys.modules, {'torch': fake_torch, 'qwen_asr': fake_qwen}), \
             patch.object(transcribe, 'available_cuda_bytes', return_value=2 * gib), \
             patch('psutil.virtual_memory', side_effect=[types.SimpleNamespace(available=10 * gib),
                                                        types.SimpleNamespace(available=int(5.5 * gib))]):
            result = transcribe.load_asr(lambda *a, **k: None)
        self.assertEqual(asr_factory.from_pretrained.call_args.kwargs['dtype'], 'bf16')
        aligner_factory.from_pretrained.assert_not_called()
        self.assertEqual(result.local_memory_policy['mode'], 'cpu')
        self.assertTrue(result.alignment_deferred)
        self.assertIsNone(result.forced_aligner)

    def test_speaker_detection_retries_on_cpu_without_changing_speaker_count(self):
        gpu_pipeline, cpu_pipeline = Mock(), Mock()
        gpu_pipeline.side_effect = RuntimeError('CUDA out of memory')
        cpu_pipeline.return_value = types.SimpleNamespace(exclusive_speaker_diarization=[
                                        (types.SimpleNamespace(start=0, end=1), 'speaker-zero')])
        factory = types.SimpleNamespace(from_pretrained=Mock(side_effect=[gpu_pipeline, cpu_pipeline]))
        fake_torch = types.SimpleNamespace(device=lambda value: value,
                                from_numpy=lambda value: types.SimpleNamespace(unsqueeze=lambda dim: value))
        fake_hook = types.SimpleNamespace(ProgressHook=lambda: contextlib.nullcontext())
        with patch.dict(sys.modules, {'torch': fake_torch, 'pyannote.audio': types.SimpleNamespace(Pipeline=factory),
                                     'pyannote.audio.pipelines.utils.hook': fake_hook}), \
             patch.object(transcribe.Path, 'exists', return_value=True), \
             patch.object(transcribe, 'available_cuda_bytes', return_value=3 * transcribe.GIB), \
             patch.object(transcribe, 'free_gpu'):
            turns = transcribe.diarize(np.ones(16000, dtype=np.float32), 2)
        gpu_pipeline.to.assert_called_once_with('cuda')
        cpu_pipeline.to.assert_called_once_with('cpu')
        self.assertEqual(gpu_pipeline.call_args.kwargs['num_speakers'], 2)
        self.assertEqual(cpu_pipeline.call_args.kwargs['num_speakers'], 2)
        self.assertEqual(turns, [{'start': 0., 'end': 1., 'speaker': 'Speaker 1'}])


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        source = self.folder / 'sample.wav'
        sf.write(source, np.ones(16000, dtype=np.float32) * .1, 16000)
        self.store = ProjectStore(self.folder / 'projects')
        self.project = self.store.create(source, {'language': 'English', 'context': '', 'separate_speakers': False, 'speakers': None})
        self.manager = jobs.JobManager(self.store, self.folder / 'jobs')

    def tearDown(self):
        self.manager.shutdown()
        self.temp.cleanup()

    def test_worker_startup_failure_is_structured_and_not_restarted(self):
        project_id = self.manager._start(self.project['id'], 'invalid-test-kind')
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            snapshot = self.manager.snapshot(project_id)
            if snapshot['state'] in jobs.TERMINAL:
                break
            time.sleep(.1)
        self.assertEqual(snapshot['state'], 'failed', snapshot)
        self.assertIn('Unknown inference job type', snapshot['error'])
        self.assertIsNone(self.manager.active_project_id())
        self.assertEqual(self.store.load(project_id)['status'], 'failed')
        count = len(list((self.folder / 'jobs').glob('*/request.json')))
        other = jobs.JobManager(self.store, self.folder / 'jobs')
        try:
            self.assertEqual(other.snapshot(project_id)['state'], 'failed')
            self.assertEqual(len(list((self.folder / 'jobs').glob('*/request.json'))), count)
        finally:
            other.shutdown()

    def test_stop_does_not_mark_cancelled_until_owned_worker_exits(self):
        meta = {'project_id': self.project['id'], 'job_id': 'test', 'kind': 'transcribe',
                'status_path': str(self.folder / 'status.json'), 'log_path': str(self.folder/'worker.log'),
                'owner_pid': self.manager.owner_pid, 'owner_started': self.manager.owner_started,
                'pid': 999999, 'process_started': 1}
        jobs._write(meta['status_path'], {'state': 'running', 'stage': 'transcribing'})
        self.manager._jobs[self.project['id']] = meta
        self.store.update_status(self.project['id'], 'running')
        fake_process = Mock()
        with patch.object(self.manager, '_refresh', return_value={'state': 'running'}), \
             patch.object(self.manager, '_owned_worker', return_value=fake_process), \
             patch.object(self.manager, '_kill_tree', side_effect=RuntimeError('still alive')):
            with self.assertRaises(RuntimeError):
                self.manager.stop(self.project['id'])
        self.assertEqual(self.store.load(self.project['id'])['status'], 'running')
        with patch.object(self.manager, '_refresh', return_value={'state': 'running'}), \
             patch.object(self.manager, '_owned_worker', return_value=fake_process), \
             patch.object(self.manager, '_kill_tree') as kill:
            self.manager.stop(self.project['id'])
        kill.assert_called_once_with(fake_process)
        self.assertEqual(self.store.load(self.project['id'])['status'], 'cancelled')

    def test_foreign_worker_ownership_is_not_stopped(self):
        meta = {'owner_pid': -1, 'owner_started': 0}
        self.assertFalse(self.manager._can_stop(meta))
        with patch.object(self.manager, '_same_process', return_value=True), \
             patch('jobs.psutil.Process') as factory:
            factory.return_value.cmdline.return_value = ['python.exe', 'unrelated.py']
            meta.update(pid=1234, process_started=1, request_path=str(self.folder/'request.json'))
            self.assertIsNone(self.manager._owned_worker(meta))

    def test_kill_tree_holds_parent_until_all_owned_children_exit(self):
        events = []
        launcher, parent, child = Mock(), Mock(), Mock()
        launcher.children.return_value = [parent]
        parent.children.return_value = [child]
        child.children.return_value = []
        launcher.suspend.side_effect = lambda: events.append('suspend_launcher')
        parent.suspend.side_effect = lambda: events.append('suspend_parent')
        child.suspend.side_effect = lambda: events.append('suspend_child')
        launcher.terminate.side_effect = lambda: events.append('terminate_launcher')
        parent.terminate.side_effect = lambda: events.append('terminate_parent')
        child.terminate.side_effect = lambda: events.append('terminate_child')
        def wait_processes(processes, timeout):
            if processes == [child]:
                events.append('child_exited')
            if processes == [parent]:
                events.append('parent_exited')
            if processes == [launcher]:
                events.append('launcher_exited')
            return (processes, [])
        with patch('jobs.psutil.wait_procs', side_effect=wait_processes):
            self.manager._kill_tree(launcher)
        self.assertEqual(events, ['suspend_launcher', 'suspend_parent', 'suspend_child', 'terminate_child',
                                 'child_exited', 'terminate_parent', 'parent_exited', 'terminate_launcher', 'launcher_exited'])
        parent.resume.assert_not_called()

    def test_deleted_project_metadata_does_not_block_manager(self):
        meta = self._metadata('deleted-project-job', self.manager.owner_pid, self.manager.owner_started, state='completed')
        self.manager._jobs[self.project['id']] = meta
        self.store.update_status(self.project['id'], 'completed')
        self.assertEqual(self.manager.snapshot(self.project['id'])['state'], 'completed')
        self.store.delete(self.project['id'])
        self.assertIsNone(self.manager.active_project_id())
        self.assertTrue(self.manager.snapshot(self.project['id'])['project_missing'])
        self.assertEqual(self.manager.snapshot(self.project['id'])['state'], 'idle')
        self.assertEqual(self.store.list_projects(), [])
        # Reopening a manager also ignores durable jobs whose project was deleted.
        reopened = jobs.JobManager(self.store, self.folder / 'jobs')
        try:
            self.assertIsNone(reopened.active_project_id())
        finally:
            reopened.shutdown()

    def test_access_denied_and_identity_mismatch_are_not_process_death(self):
        import psutil
        with patch('jobs.psutil.Process', side_effect=psutil.AccessDenied(123)):
            self.assertEqual(self.manager._process_state(123, 1), 'unknown')
        with patch('jobs.psutil.Process') as factory:
            factory.return_value.is_running.return_value = True
            factory.return_value.create_time.return_value = 3
            self.assertEqual(self.manager._process_state(123, 1), 'different')

    def _metadata(self, job_id, owner_pid, owner_started, pid=None, started=None, state='running'):
        folder = self.folder / 'jobs' / job_id
        folder.mkdir(parents=True, exist_ok=True)
        meta = {'project_id':self.project['id'], 'job_id':job_id, 'kind':'transcribe', 'created_at':time.time(),
                'store_root':str(self.store.root.resolve()), 'status_path':str(folder/'status.json'),
                'request_path':str(folder/'request.json'), 'log_path':str(folder/'worker.log'),
                'owner_pid':owner_pid, 'owner_started':owner_started, 'pid':pid, 'process_started':started,
                'base_revision':0}
        jobs._write(folder/'job.json',meta)
        jobs._write(folder/'status.json', {'state':state,'stage':state,'project_id':self.project['id']})
        return meta

    def test_independent_manager_preserves_live_owner_when_owner_access_is_denied(self):
        import psutil
        processes=[]
        try:
            for _ in range(2):
                processes.append(subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0))
            owner,worker=processes
            owner_started=psutil.Process(owner.pid).create_time()
            worker_started=psutil.Process(worker.pid).create_time()
            meta=self._metadata('live-owner',owner.pid,owner_started,worker.pid,worker_started)
            self.store.update_status(self.project['id'],'running',active_job_id=meta['job_id'],
                                     runner={'pid':worker.pid,'started':worker_started,'kind':'transcribe'})
            real_process=psutil.Process
            def inspect_process(pid=None):
                if pid == owner.pid:
                    raise psutil.AccessDenied(pid)
                return real_process(pid)
            with patch('jobs.psutil.Process',side_effect=inspect_process), \
                 patch.object(jobs.JobManager,'_kill_tree') as kill:
                observer=jobs.JobManager(self.store,self.folder/'jobs')
                try:
                    self.assertEqual(observer.snapshot(self.project['id'])['state'],'running')
                    self.assertEqual(observer.active_project_id(),self.project['id'])
                    self.assertEqual(self.store.load(self.project['id'])['status'],'running')
                    self.assertIsNone(owner.poll())
                    self.assertIsNone(worker.poll())
                    kill.assert_not_called()
                finally:
                    observer.shutdown()
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=5)

    def test_latest_terminal_status_reconciles_busy_document(self):
        meta=self._metadata('terminal',self.manager.owner_pid,self.manager.owner_started,state='failed')
        self.store.update_status(self.project['id'],'running',active_job_id=meta['job_id'])
        observer=jobs.JobManager(self.store,self.folder/'jobs')
        try:
            self.assertEqual(observer.snapshot(self.project['id'])['state'],'failed')
            self.assertEqual(self.store.load(self.project['id'])['status'],'failed')
        finally:
            observer.shutdown()

    def test_terminal_status_cannot_overwrite_a_new_generation(self):
        self._metadata('old-terminal',self.manager.owner_pid,self.manager.owner_started,state='failed')
        self.store.update_status(self.project['id'],'running',active_job_id='new-job',
                runner={'pid':self.manager.owner_pid,'started':self.manager.owner_started,'kind':'launcher'})
        observer=jobs.JobManager(self.store,self.folder/'jobs')
        try:
            self.assertEqual(self.store.load(self.project['id'])['status'],'running')
        finally:
            observer.shutdown()

    def test_killed_cli_and_pre_spawn_crash_are_recovered(self):
        import psutil
        owner=subprocess.Popen([sys.executable,'-c','pass'])
        started=psutil.Process(owner.pid).create_time()
        owner.wait(timeout=5)
        self.store.update_status(self.project['id'],'running',active_job_id=None,
                runner={'pid':owner.pid,'started':started,'kind':'transcribe'})
        observer=jobs.JobManager(self.store,self.folder/'jobs')
        try:
            self.assertEqual(self.store.load(self.project['id'])['status'],'interrupted')
        finally:
            observer.shutdown()
        meta=self._metadata('pre-spawn',owner.pid,started,state='queued')
        meta['created_at'] = time.time() - 60
        jobs._write(Path(meta['status_path']).parent/'job.json',meta)
        self.store.update_status(self.project['id'],'queued',active_job_id=meta['job_id'],
                runner={'pid':owner.pid,'started':started,'kind':'launcher'})
        observer=jobs.JobManager(self.store,self.folder/'jobs')
        try:
            self.assertEqual(observer.snapshot(self.project['id'])['state'],'interrupted')
            self.assertEqual(self.store.load(self.project['id'])['status'],'interrupted')
        finally:
            observer.shutdown()

    def _fake_worker_root(self):
        """Isolated real process using production gpu_session, never the real GPU lock."""
        application = self.folder / 'fake-application'
        scripts = application / '.venv' / 'Scripts'
        scripts.mkdir(parents=True)
        shutil.copy2(sys.executable, scripts / 'python.exe')
        shutil.copy2(ROOT / '.venv' / 'pyvenv.cfg', application / '.venv' / 'pyvenv.cfg')
        script = '''import json, os, sys, time, subprocess
from pathlib import Path
sys.path[:0] = [APP, str(Path(APP)/'.venv/Lib/site-packages')]
import psutil, transcribe
request=json.loads(Path(sys.argv[sys.argv.index('--request')+1]).read_text(encoding='utf-8'))
status=Path(request['status_path'])
transcribe.GPU_LOCK_PATH=status.parent/'gpu-test.lock'
snapshot={'state':'running','stage':'preparing','pid':os.getpid(),'process_started':psutil.Process().create_time()}
def emit(stage,**fields):
 snapshot.update(stage=stage,**fields)
 transcribe.atomic_json(status,snapshot)
with transcribe.gpu_session(emit):
 child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
 snapshot['child_pid']=child.pid
 snapshot['child_started']=psutil.Process(child.pid).create_time()
 emit('holding_test_lock')
 while True: time.sleep(.1)
'''.replace('APP', repr(str(ROOT)))
        (application / 'worker.py').write_text(script, encoding='utf-8')
        return application

    def _wait_for_fake_worker(self, project_id, timeout=15):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            status=self.manager.snapshot(project_id)
            if status.get('stage')=='holding_test_lock':
                return status
            if status['state'] in jobs.TERMINAL:
                self.fail(status)
            time.sleep(.05)
        self.fail('Fake worker did not reach its isolated test lock.')

    @unittest.skipUnless(sys.platform == 'win32', 'Windows launcher/process-tree integration')
    def test_real_stop_kills_owned_descendants_and_releases_lock_only_after_exit(self):
        import psutil
        from filelock import FileLock, Timeout
        application=self._fake_worker_root()
        unrelated=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        probe = None
        try:
            with patch.object(jobs,'ROOT',application):
                try:
                    project_id=self.manager._start(self.project['id'],'transcribe')
                    status=self._wait_for_fake_worker(project_id)
                    meta=self.manager._jobs[project_id]
                    lock_path=Path(meta['status_path']).parent/'gpu-test.lock'
                    with self.assertRaises(Timeout):
                        with FileLock(str(lock_path),timeout=0):
                            pass
                    probe_result = self.folder / 'lock-release-observation.json'
                    probe_script = ('import sys,json,psutil; from pathlib import Path; from filelock import FileLock; '
                                    'lock=FileLock(sys.argv[1],timeout=20); lock.acquire(); '
                                    'Path(sys.argv[2]).write_text(json.dumps({"child_alive":psutil.pid_exists(int(sys.argv[3]))})); '
                                    'lock.release()')
                    probe = subprocess.Popen([sys.executable, '-c', probe_script, str(lock_path), str(probe_result),
                                              str(status['child_pid'])], creationflags=subprocess.CREATE_NO_WINDOW)
                    real_terminate = psutil.Process.terminate
                    termination_order = []
                    def observe_termination(node):
                        if node.pid == status['pid']:
                            self.assertFalse(psutil.pid_exists(status['child_pid']),
                                             'Actual worker must retain its lock until its child has exited')
                            with self.assertRaises(Timeout):
                                with FileLock(str(lock_path), timeout=0):
                                    pass
                        termination_order.append(node.pid)
                        return real_terminate(node)
                    with patch('jobs.psutil.Process.terminate', new=observe_termination):
                        self.manager.stop(project_id)
                    self.assertLess(termination_order.index(status['child_pid']), termination_order.index(status['pid']))
                    if meta['pid'] != status['pid']:
                        self.assertLess(termination_order.index(status['pid']), termination_order.index(meta['pid']))
                    probe.wait(timeout=20)
                    self.assertFalse(json.loads(probe_result.read_text())['child_alive'],
                                     'The GPU lock must remain held until its owned GPU-capable child exits')
                    self.assertFalse(psutil.pid_exists(meta['pid']))
                    self.assertFalse(psutil.pid_exists(status['child_pid']))
                    self.assertIsNone(unrelated.poll(), 'Unrelated process must remain untouched')
                    with FileLock(str(lock_path),timeout=1):
                        pass
                    self.assertEqual(self.manager.snapshot(project_id)['state'],'cancelled')
                    self.assertEqual(self.store.load(project_id)['status'],'cancelled')
                finally:
                    self.manager.shutdown()
        finally:
            if probe is not None and probe.poll() is None:
                probe.terminate()
                probe.wait(timeout=5)
            if unrelated.poll() is None:
                unrelated.terminate()
            unrelated.wait(timeout=5)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows launcher/process-tree integration')
    def test_post_spawn_metadata_failure_stops_owned_worker_before_marking_failed(self):
        import psutil
        application=self._fake_worker_root()
        original_write=jobs._write
        counts={'metadata':0}
        observed={}
        def fail_final_metadata(path,value):
            if Path(path).name=='job.json':
                counts['metadata']+=1
                if counts['metadata']==2:
                    deadline=time.monotonic()+15
                    while time.monotonic()<deadline:
                        status=jobs._read(value['status_path'],{})
                        if status.get('stage')=='holding_test_lock':
                            observed.update(status)
                            observed['worker_pid']=value['pid']
                            break
                        time.sleep(.05)
                    raise OSError('simulated final metadata failure')
            return original_write(path,value)
        with patch.object(jobs,'ROOT',application), patch('jobs._write',side_effect=fail_final_metadata):
            try:
                with self.assertRaisesRegex(OSError,'simulated final metadata'):
                    self.manager._start(self.project['id'],'transcribe')
                self.assertIn('child_pid', observed)
                self.assertFalse(psutil.pid_exists(observed['worker_pid']))
                self.assertFalse(psutil.pid_exists(observed['child_pid']))
                self.assertEqual(self.manager.snapshot(self.project['id'])['state'],'failed')
                self.assertEqual(self.store.load(self.project['id'])['status'],'failed')
            finally:
                self.manager.shutdown()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows CLI/worker temporary-lock integration')
    def test_real_cli_waits_for_worker_lock_and_recovers_after_interruption(self):
        application=self._fake_worker_root()
        cli=None
        with patch.object(jobs,'ROOT',application):
            try:
                project_id=self.manager._start(self.project['id'],'transcribe')
                self._wait_for_fake_worker(project_id)
                meta=self.manager._jobs[project_id]
                lock_path=Path(meta['status_path']).parent/'gpu-test.lock'
                cli_root=self.folder/'cli-projects'
                cli_log=self.folder/'cli.log'
                hints='Exact CLI hints\n姓名：陳先生'
                program=(f'import sys; sys.path.insert(0,{str(ROOT)!r}); '
                         f'import transcribe; from pathlib import Path; transcribe.GPU_LOCK_PATH=Path({str(lock_path)!r}); '
                         f'sys.argv=["transcribe.py",{str(self.folder/"sample.wav")!r},"--language","English",'
                         f'"--context",{hints!r},"--skip-diarization","--output-dir",{str(cli_root)!r}]; transcribe.main()')
                with cli_log.open('wb') as output:
                    cli=subprocess.Popen([sys.executable,'-u','-c',program],stdout=output,stderr=subprocess.STDOUT,
                                         env={**__import__('os').environ,'PYTHONUTF8':'1'},
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                deadline=time.monotonic()+15
                while time.monotonic()<deadline:
                    content=cli_log.read_text(encoding='utf-8',errors='replace')
                    if 'Waiting for GPU' in content:
                        break
                    if cli.poll() is not None:
                        self.fail(content)
                    time.sleep(.05)
                self.assertIn('Waiting for GPU', content)
                self.assertIsNone(cli.poll())
                cli_store=ProjectStore(cli_root)
                document=cli_store.load(cli_store.list_projects()[0]['id'])
                self.assertEqual(document['options']['context'],hints)
                self.assertFalse(document['options']['separate_speakers'])
                observer=jobs.JobManager(cli_store,self.folder/'cli-jobs')
                try:
                    self.assertEqual(cli_store.load(document['id'])['status'],'running')
                finally:
                    observer.shutdown()
                # Interrupt while still waiting: no Torch import or inference is reached.
                self.manager._kill_tree(jobs.psutil.Process(cli.pid))
                cli.wait(timeout=5)
                observer=jobs.JobManager(cli_store,self.folder/'cli-jobs')
                try:
                    self.assertEqual(cli_store.load(document['id'])['status'],'interrupted')
                finally:
                    observer.shutdown()
            finally:
                if cli is not None and cli.poll() is None:
                    self.manager._kill_tree(jobs.psutil.Process(cli.pid))
                    cli.wait(timeout=5)
                self.manager.shutdown()


if __name__ == '__main__':
    unittest.main()
