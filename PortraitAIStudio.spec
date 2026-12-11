# PyInstaller recipe for PortraitAI Studio (Windows folder with .exe, macOS .app).
#
#   python -m PyInstaller --noconfirm --clean PortraitAIStudio.spec
#
# Default ("lite") build leaves out PyTorch/Demucs, so "Separate stems" is unavailable and the
# download is about half the size. Full build with stem separation (see BUILD.md):
#   set PORTRAITAI_FULL=1   (macOS/Linux: export PORTRAITAI_FULL=1)   before running PyInstaller.
import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

FULL = os.environ.get("PORTRAITAI_FULL") == "1"
NAME = "PortraitAIStudio"

models = ["face_landmarker.task", "pose_landmarker_lite.task", "selfie_multiclass_256x256.tflite",
          "au_decoder_photo.npz", "au_decoder_video.npz", "retouch_unet.onnx"]
datas = [(os.path.join("models", m), "models") for m in models]
datas += [("packaging/icon.png", "packaging")]                  # window / taskbar icon
datas += collect_data_files("mediapipe")
datas += collect_data_files("librosa")
datas += collect_data_files("imageio_ffmpeg", include_py_files=False)   # bundled ffmpeg binary
binaries = collect_dynamic_libs("imageio_ffmpeg") + collect_dynamic_libs("onnxruntime")

hidden = ["PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "soundfile", "pyloudnorm", "noisereduce"]
if sys.platform.startswith("linux"):
    # MediaPipe's tasks load their native library (mediapipe/tasks/c/libmediapipe.so) through
    # importlib.resources; on Linux it is a .so that collect_data_files skips
    binaries += collect_dynamic_libs("mediapipe")
    hidden += ["mediapipe.tasks.c"] + collect_submodules("mediapipe.tasks.c")
hidden += [m for m in collect_submodules("portrait_ai")          # app code, minus training/analysis-only parts
           if not any(x in m for x in ("teacher", "viz", "analyze", "__main__"))]
excludes = ["tkinter", "IPython", "jupyter", "notebook", "pytest", "openvino", "gdown",
            "torchvision", "remotezip", "onnx"]
if FULL:
    hidden += ["demucs", "demucs.pretrained", "demucs.apply"]
    datas += collect_data_files("demucs")
else:
    excludes += ["torch", "torchaudio", "demucs"]

a = Analysis(["PortraitAIStudio.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hidden,
             excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)

icon = "packaging/icon.icns" if sys.platform == "darwin" else "packaging/icon.ico"
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME, console=False, icon=icon,
          version="packaging/version_info.txt" if sys.platform == "win32" else None)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME)

if sys.platform == "darwin":
    app = BUNDLE(coll, name=f"{NAME}.app", icon=icon, bundle_identifier="io.github.yunyu97.portraitai",
                 info_plist={"CFBundleName": "PortraitAI Studio", "CFBundleDisplayName": "PortraitAI Studio",
                             "CFBundleShortVersionString": "1.1.3", "CFBundleVersion": "1.1.3",
                             "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "12.0"})
