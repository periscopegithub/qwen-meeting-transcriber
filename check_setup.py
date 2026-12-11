"""Check imports, CUDA, and offline loading of the three requested models."""
import argparse
import importlib.metadata
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from local_runtime import configure
configure()
os.environ['HF_HOME'] = str(ROOT / 'runtime' / 'huggingface')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DO_NOT_TRACK'] = '1'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load-models', action='store_true')
    args = parser.parse_args()
    import torch
    import torchaudio
    try:
        import torchcodec
        codec_available = True
    except (ImportError, RuntimeError, OSError):
        codec_available = False
    from qwen_asr import Qwen3ASRModel
    from pyannote.audio import Pipeline
    report = {'versions': {name: importlib.metadata.version(name) for name in
              ['torch', 'torchaudio', 'torchcodec', 'qwen-asr', 'transformers', 'pyannote.audio']},
              'ffmpeg': shutil.which('ffmpeg'), 'cuda_available': torch.cuda.is_available(),
              'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              'application_audio_decoding': 'Local FFmpeg, passed to pyannote as an in-memory waveform',
              'optional_torchcodec_file_reader_available': codec_available,
              'models': {}}
    if not report['cuda_available']:
        raise RuntimeError('CUDA is not available.')
    # Run an actual GPU operation, not just a driver-presence check.
    tensor = torch.ones((32, 32), device='cuda', dtype=torch.bfloat16)
    report['gpu_computation_ok'] = (tensor @ tensor).float().mean().item() == 32.0
    for name, config in [('Qwen3-ASR-1.7B', 'config.json'),
                         ('Qwen3-ForcedAligner-0.6B', 'config.json'),
                         ('speaker-diarization-community-1', 'config.yaml')]:
        path = ROOT / 'models' / name
        report['models'][name] = (path / config).exists()
    if args.load_models:
        pipeline = Pipeline.from_pretrained(ROOT / 'models' / 'speaker-diarization-community-1')
        pipeline.to(torch.device('cuda'))
        del pipeline
        torch.cuda.empty_cache()
        model = Qwen3ASRModel.from_pretrained(
            str(ROOT / 'models' / 'Qwen3-ASR-1.7B'), dtype=torch.bfloat16,
            device_map='cuda:0', attn_implementation='sdpa', max_inference_batch_size=1,
            forced_aligner=str(ROOT / 'models' / 'Qwen3-ForcedAligner-0.6B'),
            forced_aligner_kwargs={'dtype': torch.bfloat16, 'device_map': 'cuda:0', 'attn_implementation': 'sdpa'})
        del model
        report['offline_model_loading_ok'] = True
    print(json.dumps(report, indent=2))
    (ROOT / 'setup-status.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if not all(report['models'].values()):
        raise SystemExit('Models are incomplete. Run Download-Models.cmd after HuggingFace-Login.cmd.')

if __name__ == '__main__':
    main()
