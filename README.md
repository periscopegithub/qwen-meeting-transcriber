# Local Meeting Transcriber

A local Windows meeting transcription workspace using **Qwen3-ASR-1.7B**, **Qwen3-ForcedAligner-0.6B**, **pyannote Community-1**, and **Gradio 6.17.3**.

![English transcript editor with a synthetic example meeting](docs/images/preview-en.png)

## Features

- English and Traditional Chinese controls; Windows-following, light, and dark themes.
- One local audio/video file at a time, with playback, language selection, speaker separation, and optional known speaker count.
- Recognition hints for names, acronyms, vocabulary, and meeting background. The exact hints reach every recognition chunk; hints are not instructions for summaries, translation, or rewritten minutes.
- Paginated timestamped sections, text/time/speaker editing, bounded audio previews, and speaker display names.
- Explicitly saved presets and reopenable projects, with owned recording copies and immutable original results.
- TXT, speaker TXT, SRT, and JSON exports. Text/time edits invalidate word alignment; realignment updates corrected sections atomically.
- Separate inference workers, structured progress, cancellation, revision-conflict protection, and a GPU lock shared with the CLI.
- Memory-aware GPU/CPU offload and CPU fallback. Under RAM pressure, recognition unloads before alignment starts.

## Requirements

The tested environment is **Windows, Python 3.12, and an NVIDIA CUDA-capable GPU**, with PyTorch 2.8.0 + CUDA 12.8. The runner currently requires CUDA availability even when a particular model falls back to CPU; CPU-only machines are not a supported configuration.

Allow disk space for the Python environment, three separately downloaded models, recordings, and review audio. Available GPU memory and RAM determine performance. A busy GPU can make CPU fallback substantially slower.

Install FFmpeg and FFprobe on `PATH`. The tested Windows decoder uses a compatible FFmpeg 7.1.1 shared build; it can alternatively be placed under:

```text
runtime/ffmpeg/ffmpeg-7.1.1-full_build-shared/bin/
```

The optional TorchCodec file reader can have Windows DLL compatibility issues. Application inference uses FFmpeg-decoded waveforms instead.

## Installation

Clone this repository, then run in PowerShell from its directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins direct dependencies; `requirements-lock.txt` records the full tested environment.

Before downloading speaker models:

1. Accept the access conditions for [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) with your own Hugging Face account.
2. Create a read token with access to that model.
3. Run `HuggingFace-Login.cmd` and enter the token in its local console. It is stored under ignored `runtime/huggingface/`, never in application source.
4. Run `Download-Models.cmd` to download the three models and cache dependent models. This step needs internet access.
5. Run `Check-Setup.cmd`. Optional: `python check_setup.py --load-models` performs a larger offline GPU loading check.

Model weights, FFmpeg binaries, credentials, recordings, and transcripts are **not included** in this repository. Model availability and gated access remain subject to upstream requirements.

## Run and stop

Double-click **Open-Transcriber.cmd**. It opens `http://127.0.0.1:7860`; reopening the launcher connects to an existing instance when one is running.

Choose a recording, meeting language, speaker settings, and optional hints, then start transcription. Auto maps to automatic detection; Mandarin Chinese maps to the model's `Chinese` value. Interface language changes labels without translating the meeting.

**Stop processing** cancels the owned inference worker. To exit the application, press **Ctrl+C** in the launcher console, then close it. Closing a browser tab does not stop the server. The app does not install a Windows startup task.

See [UI-GUIDE.txt](UI-GUIDE.txt) for editing, presets, saved projects, and realignment.

### CLI

```powershell
.\.venv\Scripts\python.exe transcribe.py "C:\path\meeting.m4a" --language English --speakers 2 --context "Terms: HVAC, Building A"
.\.venv\Scripts\python.exe transcribe.py "C:\path\meeting.m4a" --skip-diarization
```

`Transcribe.cmd` also provides a file picker. Results live in unique project directories under `Transcripts/`.

## Editing and privacy

Editing preserves original machine results under each project's `original/` directory. Saved corrections drive current exports. If text or timing changes, JSON exposes `words: null` and `needs_realign` until **Update word timestamps** succeeds. Failure/cancellation preserves saved corrections; revision checks prevent a stale browser tab from overwriting newer edits.

Runtime inference is configured offline after setup. The UI binds to `127.0.0.1`, with public sharing and analytics disabled. File serving permits project/cache files and blocks model, credential, and environment directories. Projects and explicitly saved presets remain local and can contain sensitive text; they are ignored by Git.

## Tests and validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The 74 automated tests use mocks and isolated subprocesses, with no model downloads or actual GPU inference. They cover storage, validation, exports, language/context plumbing, UI callbacks, recovery, process ownership, and locking.

A separate browser integration run used a 67.542-second synthetic two-speaker recording: 148 words, 16 sections, cross-chunk timestamps, edited exports, and successful realignment with the original result hash unchanged. The run used CPU BF16 fallback under GPU/RAM pressure and took approximately 229 seconds. This checks integration, not recognition accuracy on noisy real meetings. The fixture and local verification records are excluded from the repository.

The UI was checked in both languages/themes, at narrow widths and 200% layout scaling, with keyboard focus, composition-key events, reduced motion, contrast checks, and conflicting edits from two tabs.

![Traditional Chinese interface](docs/images/preview-zh.png)

## Scope and upstream projects

V1 edits existing sections only. Section split/merge, waveform editing, batch processing, summaries, and translation are not included. Automatic speaker IDs do not identify real people.

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [Gradio](https://github.com/gradio-app/gradio)

This is an independent application integrating those projects. Upstream packages and model weights retain their respective licenses and access terms; they are not redistributed here. No application source-code license has been selected yet.
