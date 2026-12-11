"""Local meeting transcription: Qwen3-ASR-1.7B + Qwen forced alignment + pyannote."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from local_runtime import configure
configure()
os.environ['HF_HOME'] = str(ROOT / 'runtime' / 'huggingface')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
os.environ['DO_NOT_TRACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
GPU_LOCK_PATH = ROOT / 'runtime' / 'gpu.lock'
ALIGNMENT_LANGUAGES = ('Chinese', 'Cantonese', 'English', 'German', 'Spanish', 'French', 'Italian', 'Portuguese', 'Russian', 'Korean', 'Japanese')
GIB = 1024 ** 3


class UnsupportedAlignmentError(ValueError):
    """Recognition was retained, but the detected language cannot be aligned."""


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, suffix='.tmp', delete=False) as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        temporary = Path(output.name)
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


def normalize_language(language):
    if language is None or str(language).strip().lower() in ('', 'auto'):
        return None
    aliases = {name.lower(): name for name in ALIGNMENT_LANGUAGES}
    aliases['mandarin'] = 'Chinese'
    aliases['mandarin chinese'] = 'Chinese'
    result = aliases.get(str(language).strip().lower())
    if result is None:
        raise ValueError('Choose Auto or one of the eleven supported alignment languages.')
    return result


def emit_progress(emit, stage, **fields):
    if emit is not None:
        emit(stage, **fields)
    else:
        log(fields.get('message') or stage.replace('_', ' ').capitalize())


@contextmanager
def gpu_session(emit=None):
    """One OS-backed lock shared by the browser workers and command-line runs."""
    from filelock import FileLock, Timeout
    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(GPU_LOCK_PATH))
    announced = False
    while True:
        try:
            lock.acquire(timeout=0)
            break
        except Timeout:
            if not announced:
                emit_progress(emit, 'waiting_gpu', message='Waiting for GPU')
                announced = True
            time.sleep(0.25)
    try:
        yield
    finally:
        lock.release()


def free_gpu():
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            # CUDA initialization itself can fail when another app occupies VRAM.
            pass


def available_cuda_bytes(torch):
    """Use the conservative available-memory reading, including other applications."""
    if not hasattr(torch.cuda, 'mem_get_info') or not torch.cuda.is_available():
        return 0
    try:
        free, _ = torch.cuda.mem_get_info(0)
        values = [int(free)]
    except (RuntimeError, OSError):
        return 0
    executable = shutil.which('nvidia-smi')
    if executable:
        try:
            result = subprocess.run([executable, '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                        capture_output=True, text=True, timeout=3,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if result.returncode == 0:
                values.append(int(float(result.stdout.splitlines()[0].strip()) * 1024 ** 2))
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass
    return max(0, min(values))


def choose_memory_policy(kind, free_bytes, available_ram, *, force_cpu=False, reserve_bytes=None,
                         prefer_bfloat16=False):
    """Pure policy, so constrained-memory behavior can be tested without a GPU.

    Very small GPU budgets are counterproductive for token-at-a-time offload.
    Use CPU float32 when RAM permits, compact CPU BF16 under RAM pressure,
    BF16/Accelerate offload for moderate GPU budgets, and full CUDA when it fits.
    """
    if kind not in ('asr', 'aligner'):
        raise ValueError('Unknown speech model kind.')
    required = int((4.5 if kind == 'asr' else 1.75) * GIB)
    reserve = int((1.5 if kind == 'asr' else .75) * GIB) if reserve_bytes is None else int(reserve_bytes)
    cpu_threshold = int((3.0 if kind == 'asr' else 2.5) * GIB)
    if force_cpu or free_bytes < cpu_threshold:
        compact = prefer_bfloat16 or available_ram < (16 if kind == 'asr' else 5) * GIB
        required_ram = required * (1 if compact else 2) + reserve
        if available_ram < required_ram:
            raise RuntimeError('There is not enough free RAM for CPU processing while GPU memory is occupied. Free some memory and try again.')
        return {'device_map': 'cpu', 'dtype': 'bfloat16' if compact else 'float32', 'mode': 'cpu'}
    if free_bytes >= required + reserve:
        return {'device_map': 'cuda:0', 'dtype': 'bfloat16', 'mode': 'gpu'}
    return {'device_map': 'auto', 'dtype': 'bfloat16', 'mode': 'offload',
            'max_memory': {0: max(256 * 1024 ** 2, int(free_bytes) - reserve),
                           'cpu': max(512 * 1024 ** 2, int(available_ram * .85))}}


def is_cuda_oom(error):
    return isinstance(error, RuntimeError) and 'out of memory' in str(error).lower() and 'cuda' in str(error).lower()


def model_load_kwargs(torch, policy):
    kwargs = {'dtype': getattr(torch, policy['dtype']), 'device_map': policy['device_map'],
              'attn_implementation': 'sdpa', 'low_cpu_mem_usage': True}
    if policy.get('max_memory'):
        offload = ROOT / 'runtime' / 'model-offload'
        offload.mkdir(parents=True, exist_ok=True)
        kwargs.update(max_memory=policy['max_memory'], offload_folder=str(offload), offload_state_dict=True)
    if policy['mode'] == 'cpu' and hasattr(torch, 'set_num_threads'):
        torch.set_num_threads(min(16, max(4, (os.cpu_count() or 8) // 2)))
    return kwargs


def report_memory_policy(emit, kind, policy, free_bytes, available_ram=None):
    mode = policy['mode']
    descriptions = {'gpu': 'Using the NVIDIA GPU', 'offload': 'GPU memory is in use; sharing model memory with RAM',
                    'cpu': 'GPU memory is in use; processing this model on the CPU'}
    message = descriptions[mode]
    ram_detail = f', {available_ram / GIB:.2f} GiB RAM available' if available_ram is not None else ''
    log(f'{kind}: {message} ({policy["dtype"]}, {free_bytes / GIB:.2f} GiB GPU memory available{ram_detail}).')
    emit_progress(emit, 'loading_models', message=message, device_mode=mode, model_kind=kind,
                  gpu_free_mib=round(free_bytes / 1024 ** 2), model_dtype=policy['dtype'])


def log(message):
    print(message, flush=True)


def join_units(units):
    text = ''
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if text and re.search(r'[A-Za-z0-9]$', text) and re.match(r'[A-Za-z0-9]', unit):
            text += ' '
        text += unit
    return text


def label_words(words, turns):
    """Use greatest duration overlap; keep distant unmatched words unassigned."""
    turns = sorted(turns, key=lambda x: x['start'])
    cursor = 0
    for word in words:
        start, end = word['start'], word['end']
        while cursor < len(turns) and turns[cursor]['end'] < start - 1.0:
            cursor += 1
        candidates = []
        pos = cursor
        while pos < len(turns) and turns[pos]['start'] <= end + 1.0:
            candidates.append(turns[pos])
            pos += 1
        if not candidates:
            word['speaker'] = 'UNKNOWN'
            continue
        def score(turn):
            overlap = max(0.0, min(end, turn['end']) - max(start, turn['start']))
            distance = max(turn['start'] - end, start - turn['end'], 0.0)
            return overlap, -distance
        best = max(candidates, key=score)
        word['speaker'] = best['speaker']
    return words


def group_words(words):
    groups = []
    current = None
    for word in words:
        if (current is None or word['speaker'] != current['speaker']
                or word['start'] - current['end'] > 1.0
                or word['end'] - current['start'] > 6.0
                or len(join_units(current['_units'] + [word['text']])) > 90):
            if current:
                current['text'] = join_units(current.pop('_units'))
                groups.append(current)
            current = {'start': word['start'], 'end': word['end'],
                       'speaker': word['speaker'], '_units': [word['text']]}
        else:
            current['end'] = max(current['end'], word['end'])
            current['_units'].append(word['text'])
    if current:
        current['text'] = join_units(current.pop('_units'))
        groups.append(current)
    return groups


def timestamp(seconds, srt=False):
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f'{hours:02}:{minutes:02}:{secs:02}' + (f',{milliseconds:03}' if srt else '')


def save_results(folder, data):
    (folder / 'transcript.txt').write_text(data['text'] + '\n', encoding='utf-8-sig')
    lines, captions = [], []
    for index, segment in enumerate(data['segments'], 1):
        label = segment['speaker']
        lines.append(f"[{timestamp(segment['start'])}] {label}: {segment['text']}")
        end = max(segment['end'], segment['start'] + 0.1)
        captions.append(f"{index}\n{timestamp(segment['start'], True)} --> {timestamp(end, True)}\n{label}: {segment['text']}\n")
    (folder / 'speakers.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    (folder / 'subtitles.srt').write_text('\n'.join(captions), encoding='utf-8-sig')
    (folder / 'transcript.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def new_output_folder(media, requested):
    parent = Path(requested).resolve() if requested else ROOT / 'Transcripts'
    parent.mkdir(parents=True, exist_ok=True)
    stem = f"{media.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    for index in range(1000):
        folder = parent / (stem if not index else f'{stem}_{index}')
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError('Could not create a unique output folder.')


def diarize(samples, speakers):
    import torch
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.utils.hook import ProgressHook
    model_path = ROOT / 'models' / 'speaker-diarization-community-1'
    if not (model_path / 'config.yaml').exists():
        raise RuntimeError('Pyannote model is missing. Run HuggingFace-Login.cmd, then Download-Models.cmd.')
    device = 'cuda' if available_cuda_bytes(torch) >= 2 * GIB else 'cpu'
    log(f'Finding speakers on your {"GPU" if device == "cuda" else "CPU"}...')
    pipeline = Pipeline.from_pretrained(model_path)
    kwargs = {'num_speakers': speakers} if speakers else {}
    def apply_pipeline():
        pipeline.to(torch.device(device))
        with ProgressHook() as hook:
            return pipeline({'waveform': torch.from_numpy(samples).unsqueeze(0), 'sample_rate': 16000}, hook=hook, **kwargs)
    try:
        output = apply_pipeline()
    except RuntimeError as error:
        if device != 'cuda' or not is_cuda_oom(error):
            raise
        log('GPU memory changed while finding speakers; retrying on CPU.')
        retry_on_cpu = True
    else:
        retry_on_cpu = False
    if retry_on_cpu:
        del pipeline
        free_gpu()
        device = 'cpu'
        pipeline = Pipeline.from_pretrained(model_path)
        output = apply_pipeline()
    annotation = output.exclusive_speaker_diarization
    turns = [{'start': float(turn.start), 'end': float(turn.end), 'speaker': str(speaker)}
             for turn, speaker in annotation]
    original_labels = sorted({turn['speaker'] for turn in turns},
                             key=lambda label: min(x['start'] for x in turns if x['speaker'] == label))
    labels = {label: f'Speaker {i + 1}' for i, label in enumerate(original_labels)}
    for turn in turns:
        turn['speaker'] = labels[turn['speaker']]
    del output, pipeline
    gc.collect()
    free_gpu()
    log(f'Found {len(labels)} speakers.')
    return turns


def diarize_isolated(review_path, speakers, folder):
    """Release pyannote imports and CPU allocators before starting recognition.

    The parent worker keeps the GPU lock while this owned child runs. Its stdout
    remains diagnostics only; control data is read from the atomic JSON result.
    """
    folder = Path(folder)
    request_path = folder / '_speaker_request.json'
    result_path = folder / '_speaker_result.json'
    result_path.unlink(missing_ok=True)
    atomic_json(request_path, {'review_path': str(Path(review_path).resolve()), 'speakers': speakers,
                               'result_path': str(result_path.resolve())})
    completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--diarize-request', str(request_path)],
                              stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONUTF8='1'),
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if not result_path.is_file():
        raise RuntimeError('Speaker detection stopped before saving results. Check diagnostics and try again.')
    result = json.loads(result_path.read_text(encoding='utf-8'))
    if completed.returncode != 0 or result.get('state') != 'completed':
        raise RuntimeError(result.get('error') or 'Speaker detection failed. Check diagnostics and try again.')
    turns = result.get('turns')
    if not isinstance(turns, list):
        raise RuntimeError('Speaker detection returned an invalid result. Try again.')
    request_path.unlink(missing_ok=True)
    result_path.unlink(missing_ok=True)
    return turns


def diarization_worker(request_path):
    """Private subprocess entry point; never obtains the parent's GPU lock."""
    import soundfile as sf
    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    try:
        samples, sample_rate = sf.read(request['review_path'], dtype='float32')
        if sample_rate != 16000:
            raise ValueError('Speaker detection requires the normalized review audio.')
        turns = diarize(samples, request.get('speakers'))
        atomic_json(request['result_path'], {'state': 'completed', 'turns': turns})
        return 0
    except BaseException as error:
        import traceback
        traceback.print_exc()
        atomic_json(request['result_path'], {'state': 'failed', 'error': str(error),
                                            'error_type': type(error).__name__})
        return 1


def load_speech_model(kind, emit=None, *, force_cpu=False, reserve_bytes=None, prefer_bfloat16=False):
    """Budget against currently free VRAM, rather than the GPU's total capacity."""
    import torch
    import psutil
    import qwen_asr
    free_bytes = 0 if force_cpu else available_cuda_bytes(torch)
    available_ram = psutil.virtual_memory().available
    policy = choose_memory_policy(kind, free_bytes, available_ram, force_cpu=force_cpu,
                                  reserve_bytes=reserve_bytes, prefer_bfloat16=prefer_bfloat16)
    report_memory_policy(emit, kind, policy, free_bytes, available_ram)
    factory = qwen_asr.Qwen3ASRModel if kind == 'asr' else qwen_asr.Qwen3ForcedAligner
    model_name = 'Qwen3-ASR-1.7B' if kind == 'asr' else 'Qwen3-ForcedAligner-0.6B'
    kwargs = model_load_kwargs(torch, policy)
    if kind == 'asr':
        kwargs.update(max_inference_batch_size=1, max_new_tokens=4096)
    try:
        model = factory.from_pretrained(str(ROOT / 'models' / model_name), **kwargs)
        model.local_memory_policy = dict(policy)
        return model
    except RuntimeError as error:
        if not is_cuda_oom(error) or policy['mode'] == 'cpu':
            raise
        # Retry once on CPU if another application consumed the measured budget.
        log(f'{kind}: GPU memory changed during loading; retrying on CPU.')
    free_gpu()
    return load_speech_model(kind, emit, force_cpu=True, reserve_bytes=reserve_bytes,
                             prefer_bfloat16=prefer_bfloat16)


def load_forced_aligner(emit=None, *, force_cpu=False, reserve_bytes=None, prefer_bfloat16=False):
    return load_speech_model('aligner', emit, force_cpu=force_cpu, reserve_bytes=reserve_bytes,
                            prefer_bfloat16=prefer_bfloat16)


def load_asr(emit=None, *, force_cpu=False):
    model = load_speech_model('asr', emit, force_cpu=force_cpu)
    try:
        # Allocate the aligner only after ASR, keeping generation headroom free.
        policy = model.local_memory_policy
        compact_cpu = policy['mode'] == 'cpu' and policy['dtype'] == 'bfloat16'
        model.alignment_deferred = compact_cpu
        if compact_cpu:
            # The two CPU models must never be resident together under RAM pressure.
            model.forced_aligner = None
            return model
        model.forced_aligner = load_forced_aligner(emit, force_cpu=force_cpu, reserve_bytes=int(1.5 * GIB),
                                                   prefer_bfloat16=compact_cpu)
        return model
    except BaseException:
        del model
        free_gpu()
        raise


def aligned_items(result, offset, duration, language, speaker=None, segment_id=None):
    words = []
    for item in result:
        start = max(0.0, offset + float(item.start_time))
        end = min(duration, offset + float(item.end_time))
        if end >= start and item.text.strip():
            word = {'start': round(start, 3), 'end': round(end, 3), 'text': item.text, 'language': language}
            if speaker is not None:
                word['speaker'] = speaker
            if segment_id is not None:
                word['segment_id'] = segment_id
            words.append(word)
    return words


def recognize(samples, language, folder, context='', emit=None, *, model=None, splitter=None):
    """Recognize each chunk with the exact same context, then explicitly align it.

    Optional model/splitter injection is used for contract tests, not by the UI.
    The raw recognized text is checkpointed before language/alignment validation.
    """
    import numpy as np
    language = normalize_language(language)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    owns_model = model is None
    if model is None:
        emit_progress(emit, 'loading_models', message='Loading speech models')
        model = load_asr(emit)
    if splitter is None:
        from qwen_asr.inference.utils import split_audio_into_chunks
        splitter = split_audio_into_chunks
    chunks = splitter(samples, 16000, max_chunk_sec=30.0, search_expand_sec=2.0)
    words, texts, languages, recognized_chunks, pending_alignment = [], [], [], [], []
    completed_parts = 0
    aligner = None
    duration = len(samples) / 16000
    def checkpoint(recognized_parts, phase):
        raw_text = '\n'.join(texts)
        (folder / 'recognized.txt').write_text(raw_text + '\n', encoding='utf-8-sig')
        atomic_json(folder / 'progress.json', {'completed_parts': completed_parts,
                    'recognized_parts': recognized_parts, 'total_parts': len(chunks), 'phase': phase,
                    'text': raw_text, 'languages': languages, 'words': words, 'recognized_chunks': recognized_chunks})
    try:
        for index, (chunk, offset) in enumerate(chunks, 1):
            emit_progress(emit, 'transcribing', current=index, total=len(chunks), offset_seconds=offset)
            if len(chunk) == 0 or float(np.max(np.abs(chunk))) < 1e-5:
                continue
            try:
                result = model.transcribe(audio=(chunk, 16000), language=language, context=context,
                                          return_time_stamps=False)[0]
            except RuntimeError as error:
                if not owns_model or not is_cuda_oom(error):
                    raise
                log('GPU memory changed during recognition; retrying this part on CPU.')
                retry_on_cpu = True
            else:
                retry_on_cpu = False
            if retry_on_cpu:
                model = None
                free_gpu()
                model = load_asr(emit, force_cpu=True)
                result = model.transcribe(audio=(chunk, 16000), language=language, context=context,
                                          return_time_stamps=False)[0]
            texts.append(result.text)
            detected = language or str(result.language).strip()
            languages.append(detected)
            recognized_chunks.append({'part': index, 'offset_seconds': offset,
                                       'text': result.text, 'language': detected})
            checkpoint(index, 'transcribing')
            if result.text.strip():
                if detected not in ALIGNMENT_LANGUAGES:
                    raise UnsupportedAlignmentError(
                        f'Recognized {detected or "an unknown language"}, which is not supported by the forced aligner. '
                        'Recognized text was preserved in recognized.txt. Choose a supported meeting language and run again.')
                if owns_model and getattr(model, 'alignment_deferred', False):
                    pending_alignment.append((index, chunk, offset, result.text, detected))
                    continue
                emit_progress(emit, 'aligning', current=index, total=len(chunks), language=detected)
                try:
                    aligned = model.forced_aligner.align(audio=(chunk, 16000), text=result.text, language=detected)[0]
                except RuntimeError as error:
                    if not owns_model or not is_cuda_oom(error):
                        raise
                    log('GPU memory changed during alignment; retrying this part on CPU.')
                    retry_alignment = True
                else:
                    retry_alignment = False
                if retry_alignment:
                    model.forced_aligner = None
                    free_gpu()
                    model.forced_aligner = load_forced_aligner(emit, force_cpu=True)
                    aligned = model.forced_aligner.align(audio=(chunk, 16000), text=result.text, language=detected)[0]
                words.extend(aligned_items(aligned, offset, duration, detected))
            # Deferred earlier parts remain incomplete even if this part was blank.
            if not pending_alignment:
                completed_parts = index
            checkpoint(index, 'transcribing' if pending_alignment else 'aligning')
        if pending_alignment:
            model = None
            free_gpu()
            log('Recognition complete. Released ASR before loading the CPU forced aligner.')
            aligner = load_forced_aligner(emit, force_cpu=True, prefer_bfloat16=True)
            for index, chunk, offset, text, detected in pending_alignment:
                emit_progress(emit, 'aligning', current=index, total=len(chunks), language=detected)
                aligned = aligner.align(audio=(chunk, 16000), text=text, language=detected)[0]
                words.extend(aligned_items(aligned, offset, duration, detected))
                completed_parts = index
                checkpoint(len(chunks), 'aligning')
        completed_parts = len(chunks)
        checkpoint(len(chunks), 'completed')
        return '\n'.join(texts), languages, words
    finally:
        if owns_model:
            model = None
            aligner = None
            free_gpu()


def make_segments(words):
    """Group by speaker and language and associate every retained word with an ID."""
    groups, current, members = [], None, []
    def flush():
        nonlocal current, members
        if current is None:
            return
        if current['end'] > current['start']:
            current['id'] = f's{len(groups) + 1:06d}'
            current['text'] = join_units([word['text'] for word in members])
            for word in members:
                word['segment_id'] = current['id']
            groups.append(current)
        current, members = None, []
    for word in words:
        if (current is None or word['speaker'] != current['speaker']
                or word.get('language') != current['language']
                or word['start'] - current['end'] > 1.0
                or word['end'] - current['start'] > 6.0
                or len(join_units([w['text'] for w in members] + [word['text']])) > 90):
            flush()
            current = {'start': word['start'], 'end': word['end'],
                       'speaker': word['speaker'], 'language': word.get('language', 'English')}
            members = [word]
        else:
            current['end'] = max(current['end'], word['end'])
            members.append(word)
    flush()
    return groups


def decode_recording(source, destination):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('FFmpeg is unavailable. Run Check-Setup.cmd.')
    completed = subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
                 '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(destination)],
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if completed.returncode:
        detail = completed.stderr.decode('utf-8', errors='replace').strip()
        raise RuntimeError('The recording could not be decoded. Check that it contains a readable audio track. ' + detail[-1200:])


def runner_identity(kind):
    import psutil
    return {'pid': os.getpid(), 'started': psutil.Process().create_time(), 'kind': kind}


def run_project(store, project_id, emit=None, *, job_id=None):
    """The common UI/CLI transcription operation; no browser objects enter here."""
    import soundfile as sf
    project = store.load(project_id)
    options = project['options']
    normalize_language(options.get('language'))
    context = options.get('context', '')
    if not isinstance(context, str):
        raise ValueError('Recognition hints must be text.')
    speakers = options.get('speakers') if options.get('separate_speakers', True) else None
    if speakers is not None and (isinstance(speakers, bool) or int(speakers) != speakers or speakers < 1):
        raise ValueError('The number of speakers must be a positive whole number.')
    started = time.monotonic()
    folder = store.project_dir(project_id)
    store.update_status(project_id, 'running', runner=runner_identity('transcribe'), active_job_id=job_id)
    try:
        emit_progress(emit, 'preparing', message='Preparing recording')
        source = Path(project['source_path'])
        review = folder / 'review.wav'
        emit_progress(emit, 'decoding', message='Preparing review audio')
        decode_recording(source, review)
        samples, sample_rate = sf.read(review, dtype='float32')
        if not len(samples) or sample_rate != 16000:
            raise RuntimeError('The recording contains no usable audio.')
        store.set_audio(project_id, review, len(samples) / sample_rate)
        with gpu_session(emit):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('Your NVIDIA GPU is unavailable. Run Check-Setup.cmd.')
            turns = []
            if options.get('separate_speakers', True):
                emit_progress(emit, 'diarization', message='Finding speakers')
                turns = diarize_isolated(review, speakers, folder)
            atomic_json(folder / 'speaker_turns.json', turns)
            text, languages, words = recognize(samples, options.get('language'), folder, context=context, emit=emit)
        words.sort(key=lambda word: (word['start'], word['end']))
        if options.get('separate_speakers', True):
            label_words(words, turns)
        else:
            for word in words:
                word['speaker'] = 'Unlabeled'
        segments = make_segments(words)
        words = [word for word in words if word.get('segment_id')]
        result = {'source': str(source), 'duration_seconds': round(len(samples) / sample_rate, 3),
                  'languages': sorted(set(languages)), 'text': text, 'words': words, 'segments': segments,
                  'speaker_turns': turns, 'options': options,
                  'models': ['Qwen/Qwen3-ASR-1.7B', 'Qwen/Qwen3-ForcedAligner-0.6B'] +
                            (['pyannote/speaker-diarization-community-1'] if options.get('separate_speakers', True) else []),
                  'elapsed_seconds': round(time.monotonic() - started, 2)}
        emit_progress(emit, 'saving', message='Saving transcript')
        finished = store.finish_transcription(project_id, result, expected_revision=project.get('revision', 0))
        (folder / 'progress.json').unlink(missing_ok=True)
        return finished
    except BaseException as error:
        store.update_job_status(project_id, 'cancelled' if isinstance(error, KeyboardInterrupt) else 'failed',
                                job_id, project.get('revision', 0), error=str(error))
        raise


def realign_project(store, project_id, expected_revision, emit=None, *, job_id=None):
    """Realign all changed sections against their selected intervals, atomically."""
    import soundfile as sf
    project = store.load(project_id)
    if project['revision'] != expected_revision:
        from project_store import ConflictError
        raise ConflictError('This project changed in another window. Reload it before updating timestamps.')
    dirty = set(project.get('needs_realign', []))
    if not dirty:
        return project
    sections = [segment for segment in project['result']['segments'] if segment['id'] in dirty]
    for segment in sections:
        if segment['end'] - segment['start'] > 180:
            raise ValueError('Shorten each section to 180 seconds or less before updating timestamps.')
        normalize_language(segment.get('language') or project['options'].get('language'))
    store.update_status(project_id, 'realigning', runner=runner_identity('realign'), active_job_id=job_id)
    alignments = {}
    try:
        with gpu_session(emit):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('Your NVIDIA GPU is unavailable. Run Check-Setup.cmd.')
            emit_progress(emit, 'loading_models', message='Loading the forced aligner')
            model = load_forced_aligner(emit)
            try:
                with sf.SoundFile(project['review_path']) as audio:
                    for index, segment in enumerate(sections, 1):
                        emit_progress(emit, 'aligning', current=index, total=len(sections), segment_id=segment['id'])
                        if not segment['text'].strip():
                            alignments[segment['id']] = []
                            continue
                        audio.seek(round(segment['start'] * audio.samplerate))
                        samples = audio.read(round((segment['end'] - segment['start']) * audio.samplerate), dtype='float32')
                        language = normalize_language(segment.get('language') or project['options'].get('language'))
                        if language is None:
                            raise ValueError('This section has no supported detected language. Choose its meeting language before realignment.')
                        try:
                            aligned = model.align(audio=(samples, audio.samplerate), text=segment['text'], language=language)[0]
                        except RuntimeError as error:
                            if not is_cuda_oom(error):
                                raise
                            log('GPU memory changed during realignment; retrying this section on CPU.')
                            retry_on_cpu = True
                        else:
                            retry_on_cpu = False
                        if retry_on_cpu:
                            del model
                            free_gpu()
                            model = load_forced_aligner(emit, force_cpu=True)
                            aligned = model.align(audio=(samples, audio.samplerate), text=segment['text'], language=language)[0]
                        alignments[segment['id']] = aligned_items(aligned, segment['start'], segment['end'], language,
                                                                   segment['speaker'], segment['id'])
                        if not alignments[segment['id']]:
                            raise RuntimeError('The edited section could not be aligned. Check its words and time range.')
            finally:
                del model
                free_gpu()
        emit_progress(emit, 'saving', message='Saving updated word timestamps')
        return store.commit_alignment(project_id, expected_revision, alignments)
    except BaseException as error:
        store.update_job_status(project_id, 'cancelled' if isinstance(error, KeyboardInterrupt) else 'failed',
                                job_id, expected_revision, error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', nargs='?', help='Local audio or video file; opens a file picker when omitted')
    parser.add_argument('--language', default=None, help='For example English, Chinese, or Cantonese; default auto-detect')
    parser.add_argument('--context', default='', help='Names, vocabulary, and meeting background to guide recognition')
    parser.add_argument('--speakers', type=int, default=None, help='Known speaker count; default auto-detect')
    parser.add_argument('--output-dir', default=None, help='Parent folder for the new transcript folder')
    parser.add_argument('--skip-diarization', action='store_true', help='Transcribe and align without speaker labeling')
    args = parser.parse_args()
    if args.speakers is not None and args.speakers < 1:
        parser.error('--speakers must be at least 1')
    if not args.recording:
        import tkinter as tk
        from tkinter import filedialog
        window = tk.Tk()
        window.withdraw()
        args.recording = filedialog.askopenfilename(title='Choose a meeting recording', filetypes=[('Audio or video', '*.wav *.mp3 *.m4a *.mp4 *.mkv *.flac *.ogg *.wma *.aac *.mov'), ('All files', '*.*')])
        window.destroy()
        if not args.recording:
            return
    media = Path(args.recording).expanduser().resolve()
    if not media.is_file():
        parser.error('The recording must be an existing local file.')
    from project_store import ProjectStore
    store = ProjectStore(Path(args.output_dir).resolve()) if args.output_dir else ProjectStore()
    project = store.create(media, {'language': normalize_language(args.language) or 'auto',
                                  'context': args.context, 'separate_speakers': not args.skip_diarization,
                                  'speakers': args.speakers if not args.skip_diarization else None})
    log(f'Output folder: {store.project_dir(project["id"])}')
    log('Processing locally. Your recording will not be uploaded.')
    def cli_progress(stage, **fields):
        detail = fields.get('message') or stage.replace('_', ' ').capitalize()
        if fields.get('total'):
            detail += f' {fields.get("current", 0)}/{fields["total"]}'
        log(detail)
    run_project(store, project['id'], cli_progress)
    log(f'Finished. Open {store.export_paths(project["id"])["speakers"]}')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--diarize-request':
        raise SystemExit(diarization_worker(sys.argv[2]))
    try:
        main()
    except KeyboardInterrupt:
        log('Stopped. Completed chunks have been kept.')
        sys.exit(130)
    except Exception as error:
        log(f'ERROR: {error}')
        if os.environ.get('QWEN_DEBUG') == '1':
            import traceback
            traceback.print_exc()
        sys.exit(1)
