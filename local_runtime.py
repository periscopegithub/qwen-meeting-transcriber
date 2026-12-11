"""Configure project-local caches and the compatible Windows codec libraries."""
import os
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_dll_handles = []

def configure(offline=True):
    # This application always supplies FFmpeg-decoded waveforms to pyannote.
    # Its optional TorchCodec file reader is not part of the application path.
    warnings.filterwarnings('ignore', message=r'\s*torchcodec is not installed correctly.*',
                            category=UserWarning, module=r'pyannote\.audio\.core\.io')
    matplotlib_dir = ROOT / 'runtime' / 'matplotlib'
    matplotlib_dir.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(matplotlib_dir)
    os.environ['NUMBA_CACHE_DIR'] = str(ROOT / 'runtime' / 'numba')
    os.environ['HF_HOME'] = str(ROOT / 'runtime' / 'huggingface')
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
    os.environ['DO_NOT_TRACK'] = '1'
    if offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    else:
        os.environ.pop('HF_HUB_OFFLINE', None)
        os.environ.pop('TRANSFORMERS_OFFLINE', None)
    codec_dir = ROOT / 'runtime' / 'ffmpeg' / 'ffmpeg-7.1.1-full_build-shared' / 'bin'
    if codec_dir.exists():
        os.environ['PATH'] = str(codec_dir) + os.pathsep + os.environ.get('PATH', '')
        if os.name == 'nt':
            _dll_handles.append(os.add_dll_directory(str(codec_dir)))
