# Data, models and licences

| Item | Source | Licence | Used for |
|---|---|---|---|
| MediaPipe Face Landmarker, Pose Landmarker, Selfie Multiclass Segmenter | Google, storage.googleapis.com/mediapipe-models | Apache-2.0 | perception (runtime) |
| LibreFace AU models (2 × ResNet-18: DISFA intensity, BP4D detection) | Chang et al., WACV 2024, github.com/ihp-lab/LibreFace (weights from the Google Drive IDs in its official package) | USC Research License: educational, research, non-profit only | teacher labels (training only) |
| RAVDESS, actors 01–08, speech video (480 clips used, 1280×720) | Livingstone & Russo 2018, PLoS ONE; zenodo.org/records/1188976 | CC BY-NC-SA 4.0 | training and evaluation |
| FFHQR, first 3,000 pairs (512 px retouched faces) | Shafaei et al., "AutoRetouch", WACV 2021; part 1 archive from the authors' UBC server | non-commercial research (dataset terms) | Phase 4 training targets |
| FFHQ originals for the same 3,000 IDs | Karras et al. 2019 (NVIDIA); read by range request from the Hugging Face mirror `pravsels/FFHQ_1024` | CC BY-NC-SA 4.0 (images: their own licences) | Phase 4 training inputs |
| Demucs `htdemucs` weights | Meta (facebookresearch/demucs), fetched on first stem separation | MIT | stem separation (runtime) |
| `test_media/sample_portrait.jpg` | "Gray-haired man portrait (Unsplash)", Wikimedia Commons | CC0 1.0 | app self-test (committed) |
| `test_media/portrait.jpg` | MediaPipe public sample image | for local testing | smoke tests |

**Consequence:** the trained decoder (`models/au_decoder_*.npz`) is derived from LibreFace labels
and RAVDESS video, and the learned retouch (`models/retouch_unet.onnx`) from FFHQR/FFHQ, so it is for **personal / research, non-commercial use**. A commercial
version would need commercially licensed AU data or labels, or a licence from USC and RAVDESS.

None of the data or model files are committed (see `.gitignore`).

## Reproduce Phase 2

```powershell
python -m uv pip install --python .venv\Scripts\python.exe -r requirements-train.txt
.venv\Scripts\python.exe scripts\download_models.py --teacher
# download Video_Speech_Actor_01..08.zip from zenodo.org/records/1188976 into data\ravdess\zips
.venv\Scripts\python.exe scripts\prepare_ravdess.py     # unpack (audio+video copy only)
.venv\Scripts\python.exe scripts\check_sidedness.py data\ravdess\videos
.venv\Scripts\python.exe scripts\build_dataset.py       # features + teacher labels, ~7 s/clip
.venv\Scripts\python.exe scripts\train_decoder.py       # ~5 min -> models\au_decoder_*.npz, docs\PHASE2_RESULTS.md
.venv\Scripts\python.exe scripts\timing_stats.py        # -> docs\TIMING.md
```

## Reproduce Phase 4 (learned retouch)

```powershell
python -m uv pip install --python .venv\Scripts\python.exe -r requirements-train.txt
.venv\Scripts\python.exe scripts\fetch_ffhqr.py 3000      # ~2.3 GB of 512 px PNG pairs in data\ffhqr (resumable)
.venv\Scripts\python.exe scripts\train_retouch.py --minutes 180 --crop 192 --bs 8
#   -> models\retouch_unet.pt / .onnx, docs\PHASE4_RESULTS.md, output\retouch_learned_sheet.jpg
#   training packs the PNGs into data\ffhqr\{original,retouched}.npy (4.7 GB) for fast crops
```

After training, `data\ffhqr` (about 7 GB) and `data\ravdess` (about 4 GB) are only needed
to retrain or re-evaluate; the app needs only `models\`.
