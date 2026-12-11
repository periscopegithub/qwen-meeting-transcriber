"""Download official models; no recording is sent to a service."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from local_runtime import configure
configure(offline=False)
os.environ['HF_HOME'] = str(ROOT / 'runtime' / 'huggingface')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
os.environ['DO_NOT_TRACK'] = '1'

def main():
    from huggingface_hub import HfApi, snapshot_download
    from filelock import FileLock
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=['qwen', 'asr', 'aligner', 'pyannote', 'all'], default='all')
    parser.add_argument('--download-only', action='store_true', help='Fetch files without loading pyannote dependencies')
    args = parser.parse_args()
    models = []
    if args.only in ['qwen', 'asr', 'all']:
        models += ['Qwen/Qwen3-ASR-1.7B']
    if args.only in ['qwen', 'aligner', 'all']:
        models += ['Qwen/Qwen3-ForcedAligner-0.6B']
    if args.only in ['pyannote', 'all']:
        models += ['pyannote/speaker-diarization-community-1']
    manifest_path = ROOT / 'models' / 'revisions.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for repo in models:
        token = None if repo.startswith('pyannote/') else False
        info = HfApi().model_info(repo, token=token)
        target = ROOT / 'models' / repo.split('/')[-1]
        print(f'Downloading {repo} at revision {info.sha}', flush=True)
        snapshot_download(repo, revision=info.sha, local_dir=target, token=token, max_workers=4)
        with FileLock(str(manifest_path) + '.lock'):
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            manifest[repo] = info.sha
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(f'Ready: {target}', flush=True)
    if args.only in ['pyannote', 'all'] and not args.download_only:
        print('Loading pyannote once to cache any dependent models...', flush=True)
        from pyannote.audio import Pipeline
        pipeline = Pipeline.from_pretrained(ROOT / 'models' / 'speaker-diarization-community-1')
        del pipeline
        print('Pyannote model and dependencies are ready.', flush=True)

if __name__ == '__main__':
    main()
