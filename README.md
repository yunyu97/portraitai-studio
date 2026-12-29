# PortraitAI Studio

A local, anatomy-aware AI photo and video editor for portraits. It runs fully offline on an
ordinary laptop (no NVIDIA GPU needed): layers, crop, per-face AI edits that move real facial
muscles, learned professional retouching, a video timeline with playback, and music tools.

## Download

Get the latest build from the [Releases page](https://github.com/yunyu97/portraitai-studio/releases/latest):

| Platform | File |
|---|---|
| Windows 10/11 (64-bit) | `PortraitAIStudio-windows-setup.exe`: installer (recommended) |
| Windows, without installing | `PortraitAIStudio-windows.zip`: unzip, run `PortraitAIStudio.exe` (keep `_internal` next to it) |
| Mac with Apple Silicon (M1-M4) | `PortraitAIStudio-mac-apple-silicon.zip` |
| Mac with Intel chip | `PortraitAIStudio-mac-intel.zip` |
| Linux x86-64 (Ubuntu 22.04, Debian 12, Fedora 36 or newer) | `PortraitAIStudio-linux-x86_64.AppImage`: `chmod +x` it and run it; add `--install` to put it in your app menu |

Windows: the installer needs no administrator rights. To update, run the newer installer: it uninstalls the
older version first, shows each step, and keeps your photos, videos and projects. The installer isn't
code-signed, so if SmartScreen appears, click **More info**, then **Run anyway**.

macOS: the app isn't notarized by Apple yet. If macOS says it can't check it, click **OK**, then open
**System Settings › Privacy & Security** and click **Open Anyway**.

Linux: the AppImage runs without installing. If it says FUSE is missing, install `libfuse2`
(`libfuse2t64` on Ubuntu 24.04+, `fuse-libs` on Fedora). `--uninstall` removes the menu entry again.
Face tracking uses OpenGL ES from your graphics driver (`libgles2`, installed on normal desktops).

The downloads leave out music **stem separation** (it needs PyTorch, which would double their size).
[BUILD.md](BUILD.md) explains how to run from source or build the full version yourself.

What's new: see [CHANGELOG.md](CHANGELOG.md) (1.1: beat-matched music mixing).

**Free for personal, non-commercial use only.** The learned models were trained on datasets licensed
for non-commercial use (see [Licences](#licences)).

The engine is built around facial muscle anatomy (FACS). It works out which muscles are
active, how they move over time and which emotion they make, so that later editing tools
can change faces the way real muscles would. See [docs/ANATOMY.md](docs/ANATOMY.md).

## Status

| Phase | What | State |
|---|---|---|
| 0 | Environment, models, benchmark | done |
| 1 | Perception: 478 face landmarks, 52 blendshapes, head pose, body pose, 6-class segmentation; `analyze` command | done |
| 2 | Anatomy model: learned AU decoder + rules → muscles → emotion; timing statistics | done: AU agreement r 0.45 → 0.64, emotion 28% → 54% on unseen actors ([results](docs/PHASE2_RESULTS.md)) |
| 3 | Anatomy-aware photo edits: retouch that keeps expression lines, muscle-driven expression edits, slimming, eyes, teeth, background blur, self-verification | done ([results](docs/PHASE3_RESULTS.md)) |
| 4 | Retouching learned from 2,700 professional before/after pairs (FFHQR) | done: +3.1 dB closer to the professional on the pixels they edited; the hand-made retouch never beats doing nothing ([results](docs/PHASE4_RESULTS.md)) |
| 5 | Video editing with temporal consistency, audio kept | done: no added flicker (ratio 0.85-0.89), ~1.8 fps at 720p ([results](docs/PHASE5_RESULTS.md)) |
| 6 | Music/audio tools: beats, tempo, key, loudness, denoise, ducking, stem separation | done ([results](docs/PHASE6_RESULTS.md)) |
| 7 | PortraitAI Studio: layered photo editor + video timeline with the AI built in | done ([user guide](docs/APP.md)) |

## Setup (Windows)

```powershell
python -m pip install --user uv
python -m uv venv --python 3.12 .venv
python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe scripts\download_models.py
```

## Use

Start the app (photo layers + video timeline, AI built in; see [docs/APP.md](docs/APP.md)):

```powershell
.venv\Scripts\python.exe -m portrait_ai.app
```

The trained models (`models/au_decoder_*.npz`, `models/retouch_unet.onnx`) are in the repository;
`scripts/download_models.py` fetches the MediaPipe models.

Edit a video (temporal smoothing, original audio kept):

```powershell
.venv\Scripts\python.exe -m portrait_ai edit-video clip.mp4 --retouch 0.5 --smile 0.3 --pro-retouch 0.8
```

```powershell
.venv\Scripts\python.exe -m portrait_ai analyze photo.jpg
.venv\Scripts\python.exe -m portrait_ai analyze clip.mp4 --seg --max-seconds 20
```

Edit a photo (each edit is checked by re-measuring the result):

```powershell
.venv\Scripts\python.exe -m portrait_ai edit photo.jpg --retouch 0.6 --smile 0.3 --eyes 0.4 --teeth 0.3
.venv\Scripts\python.exe -m portrait_ai edit photo.jpg --intensify sadness --intensify-amount 0.5
.venv\Scripts\python.exe -m portrait_ai edit photo.jpg --au AU1=0.4 --au AU2=0.4 --slim 0.3 --bg-blur 0.5
```

| Option | What it does |
|---|---|
| `--retouch` | frequency-separation skin smoothing; keeps pores and the wrinkles of active muscles |
| `--remove-dark-spots` | also remove moles/freckles (kept by default: identity features) |
| `--smile` | lip-corner pull (zygomaticus major, AU12) + cheek raise (AU6) so it reads genuine; `--posed` for AU12 only; negative relaxes |
| `--au AUx=amt` | contract (or relax) one muscle: AU1, AU2, AU4, AU5, AU6, AU10, AU12, AU15, AU17, AU20 |
| `--intensify` | add the muscles an emotion recruits when it gets stronger (from the Phase 2 measurements) |
| `--slim`, `--eyes`, `--teeth`, `--bg-blur` | jaw narrowing, eye clarity, whitening, portrait-mode blur |
| `--pro-retouch` | the Phase 4 learned retouch, applied inside the skin mask; expression lines protected |

Writes `<name>_edited.png`, a before/after `_compare.jpg` and a `_report.json` with the
verification: for each muscle asked, how far its anatomical distance moved (in SD of natural
variation), whether the tracker also reads it, which other muscles drifted, and the largest
pixel change outside the face (0 = untouched).

Analysis outputs go to `output/`:
- `*_overlay.png` / `*_overlay.mp4`: muscles drawn from origin to insertion and coloured
  by activation (grey = at rest, yellow → red = contracting), the body skeleton, and a side
  panel showing emotions, active Action Units with their muscles, smile genuineness and
  head pose.
- `*_analysis.json`: per-frame AUs (right/left), FACS grades (A–E) for the learned AUs,
  emotions and head pose. For video it also has a summary with each AU's resting baseline,
  its muscle actions (onset / apex / offset) and the learned model's emotion for the clip.

If `models/au_decoder_*.npz` exist, the learned decoder is used automatically; otherwise
the engine falls back to the Phase 1 anatomy rules. The decoder runs in plain NumPy, so
PyTorch is only needed for training (`requirements-train.txt`, see
[docs/DATA.md](docs/DATA.md)).
- `*_timeline.png` (video only): emotion curves and an AU heatmap over time.

## Speed on this laptop (i5-1135G7, Iris Xe, CPU inference)

| Step | Speed |
|---|---|
| Face landmarks + blendshapes | ~13 ms (75 fps) |
| Body pose | ~27 ms (37 fps) |
| Segmentation | ~160 ms (6 fps); on video it runs only every N frames |
| Full `analyze` on 640p video, including overlay rendering | ~5–6 fps |

## Layout

```
portrait_ai/
  perception/   face.py, pose.py, segment.py   pretrained MediaPipe models
  anatomy/      facs.py                        AUs, muscles, emotions, cross-talk rules
                geometry.py                    pose-free anatomical distances (37 features)
                decoder.py                     learned AU decoder (numpy runtime)
  teacher/      libreface.py                   AU teacher used to label training data
  edits/        roi.py                         face crop / paste (edits run on the crop)
                pro_retouch.py                 learned retouch (ONNX), face-aligned, skin only
                masks.py                       skin/eyes/teeth masks + muscle wrinkle zones
                retouch.py                     anatomy-aware frequency-separation retouch
                warp.py                        muscle pulls (insertion -> origin), thin-plate warp
                enhance.py                     eyes, teeth, background blur
                editor.py                      PortraitEditor: recipe -> edit -> verification
  temporal.py                                  One Euro filter, onset/apex/offset events
  video.py                                     edit_video: smoothed per-frame edits, flicker metric, audio mux
  audio.py                                     beats, key, LUFS, normalise, denoise, duck, mix, Demucs stems
  app/          document.py                    layers, blend modes, masks, adjustments, undo, .pai projects
                timeline.py                    clips, beat-snapped cuts, ffmpeg render with ducked music
                main_window.py                 PySide6 app: Photo and Video tabs
  viz/overlay.py                               muscle heatmap and info panel
  analyze.py, __main__.py                      pipeline and CLI
scripts/        benchmark, download_models, landmark_map, check_mirror, check_sidedness,
                prepare_ravdess, build_dataset, train_decoder, timing_stats, edit_eval,
                fetch_ffhqr, train_retouch, audio_eval
tests/          test_anatomy.py, test_decoder.py, test_edits.py, test_phase4_7.py (run each with python)
docs/           ANATOMY.md, PHASE2-6_RESULTS.md, TIMING.md, DATA.md, APP.md
```

## Licences

The PortraitAI Studio name and logo © 2026 yunyu97. All rights reserved; they are not covered by any
licence for the code or the models.

The perception models are Google MediaPipe (Apache-2.0). The learned decoder is derived
from LibreFace (USC Research License) and RAVDESS (CC BY-NC-SA 4.0), and the learned retouch
from FFHQR/FFHQ (non-commercial), so they are for
**non-commercial** use. Details in [docs/DATA.md](docs/DATA.md).
