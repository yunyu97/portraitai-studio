# Phase 4 results: retouching learned from professionals (FFHQR)

Training: 2700 FFHQR before/after pairs (512 px, face-aligned), 17400 steps of 8x192px crops in 180 min on CPU; U-Net 0.48 M parameters predicting the retoucher's change.
Test: 300 held-out faces. Higher PSNR = closer to the professional result.

| Method | PSNR, whole image | PSNR, pixels the professional edited |
|---|---|---|
| identity | 43.90 dB | 31.35 dB |
| learned | 42.42 dB | 34.47 dB |
| learned, skin only | 43.70 dB | 33.58 dB |
| heuristic 0.3 | 39.82 dB | 31.22 dB |
| heuristic 0.6 | 36.32 dB | 30.35 dB |
| heuristic 0.9 | 33.53 dB | 28.97 dB |

## What this means

- On the pixels the professional edited, the learned model is **3.1 dB closer** to the
  professional result than doing nothing (34.47 vs 31.35 dB). The Phase 3 heuristic retouch
  never beats doing nothing at any strength: it smooths in a different way from how
  professionals edit.
- Over the whole image the raw model scores 1.5 dB below doing nothing, because it also
  makes small changes the professional did not (hair, background, clothes). The app
  applies it **inside the skin mask only** ("learned, skin only"), which recovers almost
  all of that (43.70 vs 43.90 dB) and keeps most of the gain (+2.2 dB on edited pixels).
- Looking at the sample sheet (`output/retouch_learned_sheet.jpg`: original | professional |
  learned | heuristic 0.6), the model has learned the main professional moves: it evens out
  redness and blotchy tone, while keeping pores,
  freckles and expression wrinkles.
- The ONNX export matches PyTorch to within 3e-5 of a grey level. The exported graph
  assumes the input size is a multiple of 16; the runtime always feeds 512 x 512 aligned faces.

Reproduce: `python scripts/fetch_ffhqr.py 3000`, then
`python scripts/train_retouch.py --minutes 180 --crop 192 --bs 8`.
