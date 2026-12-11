<a id="top"></a>

# Local Meeting Transcriber · 本機會議錄音轉寫

[English](#english) | [繁體中文](#traditional-chinese)

<a id="english"></a>

## English

A local Windows meeting transcription workspace using **Qwen3-ASR-1.7B**, **Qwen3-ForcedAligner-0.6B**, **pyannote Community-1**, and **Gradio 6.17.3**.

![English transcript editor with a synthetic example meeting](docs/images/preview-en.png)

### Features

- English and Traditional Chinese controls; Windows-following, light, and dark themes.
- One local audio/video file at a time, with playback, language selection, speaker separation, and optional known speaker count.
- Recognition hints for names, acronyms, vocabulary, and meeting background. The exact hints reach every recognition chunk; hints are not instructions for summaries, translation, or rewritten minutes.
- Paginated timestamped sections, text/time/speaker editing, bounded audio previews, and speaker display names.
- Explicitly saved presets and reopenable projects, with owned recording copies and immutable original results.
- TXT, speaker TXT, SRT, and JSON exports. Text/time edits invalidate word alignment; realignment updates corrected sections atomically.
- Separate inference workers, structured progress, cancellation, revision-conflict protection, and a GPU lock shared with the CLI.
- Memory-aware GPU/CPU offload and CPU fallback. Under RAM pressure, recognition unloads before alignment starts.

### Requirements

The tested environment is **Windows, Python 3.12, and an NVIDIA CUDA-capable GPU**, with PyTorch 2.8.0 + CUDA 12.8. The runner currently requires CUDA availability even when a particular model falls back to CPU; CPU-only machines are not a supported configuration.

Allow disk space for the Python environment, three separately downloaded models, recordings, and review audio. Available GPU memory and RAM determine performance. A busy GPU can make CPU fallback substantially slower.

Install FFmpeg and FFprobe on `PATH`. The tested Windows decoder uses a compatible FFmpeg 7.1.1 shared build; it can alternatively be placed under:

```text
runtime/ffmpeg/ffmpeg-7.1.1-full_build-shared/bin/
```

The optional TorchCodec file reader can have Windows DLL compatibility issues. Application inference uses FFmpeg-decoded waveforms instead.

### Installation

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
5. Run `Check-Setup.cmd`. Optional: `.\.venv\Scripts\python.exe check_setup.py --load-models` performs a larger offline GPU loading check.

Model weights, FFmpeg binaries, credentials, recordings, and transcripts are **not included** in this repository. Model availability and gated access remain subject to upstream requirements.

### Run and stop

Double-click **Open-Transcriber.cmd**. It opens `http://127.0.0.1:7860`; reopening the launcher connects to an existing instance when one is running.

Choose a recording, meeting language, speaker settings, and optional hints, then start transcription. Auto maps to automatic detection; Mandarin Chinese maps to the model's `Chinese` value. Interface language changes labels without translating the meeting.

**Stop processing** cancels the owned inference worker. To exit the application, press **Ctrl+C** in the launcher console, then close it. Closing a browser tab does not stop the server. The app does not install a Windows startup task.

See [UI-GUIDE.txt](UI-GUIDE.txt) for editing, presets, saved projects, and realignment.

#### CLI

```powershell
.\.venv\Scripts\python.exe transcribe.py "C:\path\meeting.m4a" --language English --speakers 2 --context "Terms: HVAC, Building A"
.\.venv\Scripts\python.exe transcribe.py "C:\path\meeting.m4a" --skip-diarization
```

`Transcribe.cmd` also provides a file picker. Results live in unique project directories under `Transcripts/`.

### Editing and privacy

Editing preserves original machine results under each project's `original/` directory. Saved corrections drive current exports. If text or timing changes, JSON exposes `words: null` and `needs_realign` until **Update word timestamps** succeeds. Failure/cancellation preserves saved corrections; revision checks prevent a stale browser tab from overwriting newer edits.

Runtime inference is configured offline after setup. The UI binds to `127.0.0.1`, with public sharing and analytics disabled. File serving permits project/cache files and blocks model, credential, and environment directories. Projects and explicitly saved presets remain local and can contain sensitive text; they are ignored by Git.

### Tests and validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The 74 automated tests use mocks and isolated subprocesses, with no model downloads or actual GPU inference. They cover storage, validation, exports, language/context plumbing, UI callbacks, recovery, process ownership, and locking.

A separate browser integration run used a 67.542-second synthetic two-speaker recording: 148 words, 16 sections, cross-chunk timestamps, edited exports, and successful realignment with the original result hash unchanged. The run used CPU BF16 fallback under GPU/RAM pressure and took approximately 229 seconds. This checks integration, not recognition accuracy on noisy real meetings. The fixture and local verification records are excluded from the repository.

The UI was checked in both languages/themes, at narrow widths and 200% layout scaling, with keyboard focus, composition-key events, reduced motion, contrast checks, and conflicting edits from two tabs.

### Scope and upstream projects

V1 edits existing sections only. Section split/merge, waveform editing, batch processing, summaries, and translation are not included. Automatic speaker IDs do not identify real people.

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [Gradio](https://github.com/gradio-app/gradio)

This is an independent application integrating those projects. Upstream packages and model weights retain their respective licenses and access terms; they are not redistributed here. No application source-code license has been selected yet.

---

<a id="traditional-chinese"></a>

## 繁體中文

在 Windows 本機執行的會議錄音轉寫工具，採用 **Qwen3-ASR-1.7B**、**Qwen3-ForcedAligner-0.6B**、**pyannote Community-1** 及 **Gradio 6.17.3**。

![繁體中文介面及合成會議範例](docs/images/preview-zh.png)

### 功能

- 英文及繁體中文介面；外觀可跟隨 Windows，或手動選擇淺色／深色。
- 每次處理一個本機音訊或影片檔，支援播放、指定會議語言、區分講者，以及填寫已知講者人數。
- 可提供人名、縮寫、專用詞彙及會議背景作為辨識提示。每個錄音部分均會收到完全相同的提示；提示不能用來要求摘要、翻譯或改寫會議紀錄。
- 分頁顯示含時間標記的段落，可修改文字、時間及講者，試聽指定段落，並設定講者顯示名稱。
- 設定組合須明確按下儲存才會保留；本機專案可重新開啟，包含錄音副本及保留不變的原始辨識結果。
- 可匯出純文字 TXT、含講者標籤的 TXT、SRT 及 JSON。修改文字或時間後，相關字詞時間會標示為需要重新對齊；重新對齊全部成功後才一次儲存。
- 推論在獨立工作程序執行，提供處理進度、取消及版本衝突保護；圖形介面與命令列共用 GPU 鎖，避免同時執行 GPU 工作。
- 按可用記憶體選擇 GPU／CPU 分配或 CPU 後備模式。RAM 不足時，先完成語音辨識並卸載模型，再載入對齊模型。

### 系統要求

已測試環境為 **Windows、Python 3.12 及支援 CUDA 的 NVIDIA GPU**，使用 PyTorch 2.8.0 + CUDA 12.8。目前即使個別模型改用 CPU，工作程序仍要求 CUDA 可用，因此**不支援只有 CPU 的電腦**。

請預留足夠磁碟空間，存放 Python 環境、三個須另行下載的模型、錄音及檢閱用音訊。處理速度取決於可用 GPU 記憶體及 RAM；GPU 被其他程式佔用時，CPU 後備模式可能明顯較慢。

請安裝 FFmpeg 及 FFprobe，並將其加入 `PATH`。已測試的 Windows 解碼環境使用相容的 FFmpeg 7.1.1 shared build；也可將它放在以下位置：

```text
runtime/ffmpeg/ffmpeg-7.1.1-full_build-shared/bin/
```

選用的 TorchCodec 檔案讀取器可能遇到 Windows DLL 相容性問題。本程式的推論流程改用 FFmpeg 解碼後的音訊波形。

### 安裝

複製此儲存庫到電腦後，在其目錄開啟 PowerShell 並執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 固定直接依賴套件的版本；`requirements-lock.txt` 記錄完整的已測試環境。

下載講者模型前，請先完成以下步驟：

1. 使用自己的 Hugging Face 帳戶，接受 [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) 的存取條件。
2. 建立具有該模型存取權限的唯讀存取權杖（read token）。
3. 執行 `HuggingFace-Login.cmd`，在本機命令視窗輸入權杖。權杖只會存放在 Git 忽略的 `runtime/huggingface/`，不會寫入應用程式原始碼。
4. 執行 `Download-Models.cmd`，下載三個模型並快取依賴模型。這個步驟需要連接互聯網。
5. 執行 `Check-Setup.cmd`。如需進一步測試離線載入 GPU 模型，可執行 `.\.venv\Scripts\python.exe check_setup.py --load-models`。

此儲存庫**不包含**模型權重、FFmpeg 執行檔、憑證、錄音或逐字稿。模型是否可下載，以及受限制模型的存取權限，仍須符合上游要求。

### 啟動及停止

按兩下 **Open-Transcriber.cmd**，即可開啟 `http://127.0.0.1:7860`。如果程式已在執行，再次開啟啟動器會連接現有實例。

選擇錄音、會議語言、講者設定及選填的辨識提示，再開始轉寫。「自動偵測」會交由模型判斷語言；「普通話」會對應模型的 `Chinese` 值。切換介面語言只會更改標籤，不會翻譯會議內容。

**停止處理**會取消本程式所屬的推論工作。如要結束整個應用程式，請在啟動器的命令視窗按 **Ctrl+C**，再關閉視窗。只關閉瀏覽器頁籤不會停止伺服器。本程式不會設定 Windows 開機自動啟動工作。

編輯、設定組合、本機專案及重新對齊的詳細用法，請參閱 [UI-GUIDE.txt](UI-GUIDE.txt)。

#### 命令列

```powershell
.\.venv\Scripts\python.exe transcribe.py "C:\path\meeting.m4a" --language English --speakers 2 --context "Terms: HVAC, Building A"
.\.venv\Scripts\python.exe transcribe.py "C:\path\meeting.m4a" --skip-diarization
```

`Transcribe.cmd` 亦提供檔案選擇視窗。結果會存放在 `Transcripts/` 下各自獨立的專案目錄。

### 編輯及私隱

原始機器辨識結果會保留在每個專案的 `original/` 目錄。已儲存的更正會用於目前的匯出版本。修改文字或時間後，JSON 會以 `words: null` 及 `needs_realign` 表示字詞時間需要更新，直至按下**更新字詞時間**並成功完成對齊。失敗或取消不會刪除已儲存的更正；版本檢查可防止舊瀏覽器頁籤覆寫較新的修改。

完成設定後，推論流程會以離線模式執行。介面只監聽 `127.0.0.1`，並停用公開分享及分析功能。檔案服務只允許存取專案及快取檔案，並封鎖模型、憑證及 Python 環境目錄。專案及明確儲存的設定組合只保留在本機，可能包含敏感文字，因此已設定為由 Git 忽略。

### 測試及驗證

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

74 項自動化測試採用模擬物件及隔離的子程序，不會下載模型或實際執行 GPU 推論。測試涵蓋儲存、輸入驗證、匯出、語言及提示傳遞、介面回呼、工作復原、程序擁有權及鎖定機制。

另一次瀏覽器整合測試使用長度為 67.542 秒的合成雙講者錄音，產生 148 個字詞及 16 個段落，並驗證跨錄音部分的時間標記、更正後匯出，以及成功重新對齊後原始結果的雜湊值保持不變。當時 GPU 記憶體及 RAM 受壓，故使用 CPU BF16 後備模式，耗時約 229 秒。此測試用於驗證整合流程，並非量度嘈雜真實會議的辨識準確率。測試錄音及本機驗證紀錄不會上載至此儲存庫。

介面亦已檢查兩種語言及主題、窄視窗、200% 版面縮放、鍵盤焦點、輸入法組字按鍵事件、減少動態效果、文字對比，以及兩個頁籤同時修改時的版本衝突處理。

### 功能範圍及上游專案

V1 只支援編輯現有段落，不包含段落分割／合併、波形編輯、批次處理、摘要或翻譯。自動講者代號不代表已辨識出真人身分。

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [Gradio](https://github.com/gradio-app/gradio)

本程式是整合上述專案的獨立應用程式。上游套件及模型權重仍受各自的授權及存取條件規管，本儲存庫不會重新分發它們。目前尚未為本應用程式的原始碼選定授權條款。

[返回頂部 / Back to top](#top)
