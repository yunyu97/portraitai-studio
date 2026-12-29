# Building PortraitAI Studio

The downloadable apps on the Releases page are the **lite** build: everything except music
**stem separation** (vocals / drums / bass / other), which needs PyTorch and would double the
download. This page explains how to run from source and how to build either version yourself.

Requirements: Python **3.12** (64-bit), about 3 GB free disk for the lite build and 6 GB for the
full one. Commands are for Windows PowerShell; on macOS/Linux use `python3`, and
`.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## 1. Get the code and a Python environment

```powershell
git clone https://github.com/yunyu97/portraitai-studio.git
cd portraitai-studio
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
```

## 2. Install the libraries

Lite (no stem separation):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
```

Full (with stem separation). Install PyTorch first, CPU-only, so pip doesn't fetch the much larger
CUDA build:

```powershell
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-app.txt demucs
```

On macOS, PyTorch's default package is already CPU/Apple-GPU, so use
`pip install torch torchaudio demucs -r requirements-app.txt`.

**Intel Macs:** the newest MediaPipe, ONNX Runtime and Numba no longer support Intel Macs. Add
`-c packaging/intel-mac-constraints.txt` to the install command, which pins the last versions that do.
For the full build on an Intel Mac, PyTorch stops at 2.2: use `"torch==2.2.2" "torchaudio==2.2.2"`
and `numpy<2`.

## 3. Download the perception models

The trained models (`au_decoder_*.npz`, `retouch_unet.onnx`) are in the repository. The MediaPipe
models (Apache-2.0) are downloaded:

```powershell
.venv\Scripts\python.exe scripts\download_models.py
```

## 4. Run from source

```powershell
.venv\Scripts\python.exe -m portrait_ai.app
```

The first stem separation downloads the Demucs `htdemucs` weights (about 80 MB, MIT licence) into
your Hugging Face cache.

## 5. Build the app

```powershell
.venv\Scripts\python.exe -m pip install "pyinstaller>=6.3"
```

Lite:

```powershell
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean PortraitAIStudio.spec
```

Full, with stem separation (the spec keeps PyTorch and Demucs when `PORTRAITAI_FULL=1`):

```powershell
$env:PORTRAITAI_FULL = "1"; .venv\Scripts\python.exe -m PyInstaller --noconfirm --clean PortraitAIStudio.spec
```

macOS/Linux: `PORTRAITAI_FULL=1 .venv/bin/python -m PyInstaller --noconfirm --clean PortraitAIStudio.spec`

The result is `dist/PortraitAIStudio/PortraitAIStudio.exe` (Windows; keep the `_internal` folder next
to it) or `dist/PortraitAIStudio.app` (macOS). The full build is about 1.5 GB.

### Windows installer (optional)

With [Inno Setup 6](https://jrsoftware.org/isinfo.php) installed, after the build above (lite or full):

```powershell
& "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" /DAppVersion=1.1.4 packaging\installer.iss
```

This writes `installer\PortraitAIStudio-windows-setup.exe`. `packaging/test_upgrade.ps1` is the check the
GitHub workflow runs on it (older version uninstalled, user files kept).

## 6. Check the build

The app has a built-in self-test that runs the real pipelines (models, photo and video AI, audio,
ffmpeg, the window and the video player) and writes a report:

```powershell
dist\PortraitAIStudio\PortraitAIStudio.exe --selftest test_media\sample_portrait.jpg --report selftest.json
```

macOS: `dist/PortraitAIStudio.app/Contents/MacOS/PortraitAIStudio --selftest test_media/sample_portrait.jpg --report selftest.json`

Exit code 0 means every required check passed. The GitHub workflow (`.github/workflows/release.yml`)
does steps 2–6 on Windows, Apple Silicon and Intel Macs whenever a `v*` tag is pushed, and attaches
the installer and the zips to a release.

## Training the models yourself

The scripts that built the models are in `scripts/` (see `docs/DATA.md`): `build_dataset.py` and
`train_decoder.py` (muscle / action-unit decoder, from RAVDESS video and LibreFace labels) and
`fetch_ffhqr.py` and `train_retouch.py` (learned retouch, from FFHQR). They need
`requirements-train.txt` and the datasets, which are not redistributed here.
