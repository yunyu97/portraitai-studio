# Phase 2 results: learned AU decoder

Data: 480 RAVDESS clips, 26953 frames, 8 actors (evaluation always on held-out actors, 4-fold grouped CV).

## AU intensity: Pearson r against the LibreFace teacher

| AU | Phase-1 rules | ridge | ridge + person baseline | mlp | mlp + person baseline | hybrid (photo: mlp / rules) | hybrid (video: mlp / rules) |
|---|---|---|---|---|---|---|---|
| AU1 Inner brow raiser | 0.50 | 0.72 | 0.62 | 0.66 | 0.60 | 0.66 | 0.66 |
| AU2 Outer brow raiser | 0.73 | 0.79 | 0.88 | 0.74 | 0.82 | 0.74 | 0.74 |
| AU4 Brow lowerer | 0.49 | 0.41 | 0.38 | 0.45 | 0.37 | 0.49 | 0.49 |
| AU5 Upper lid raiser | 0.79 | 0.75 | 0.83 | 0.73 | 0.85 | 0.79 | 0.79 |
| AU6 Cheek raiser | 0.54 | 0.55 | 0.54 | 0.66 | 0.47 | 0.66 | 0.66 |
| AU9 Nose wrinkler | 0.05 | 0.40 | 0.40 | 0.56 | 0.35 | 0.56 | 0.56 |
| AU12 Lip corner puller | 0.71 | 0.76 | 0.74 | 0.80 | 0.81 | 0.80 | 0.80 |
| AU15 Lip corner depressor | 0.12 | 0.48 | 0.44 | 0.51 | 0.46 | 0.51 | 0.51 |
| AU17 Chin raiser | 0.28 | 0.57 | 0.52 | 0.52 | 0.51 | 0.52 | 0.52 |
| AU20 Lip stretcher | 0.17 | 0.41 | 0.32 | 0.32 | 0.20 | 0.32 | 0.32 |
| AU25 Lips part | 0.42 | 0.89 | 0.87 | 0.92 | 0.91 | 0.92 | 0.92 |
| AU26 Jaw drop | 0.67 | 0.72 | 0.78 | 0.70 | 0.78 | 0.70 | 0.70 |
| **mean** | **0.45** | **0.62** | **0.61** | **0.63** | **0.59** | **0.64** | **0.64** |

Kept: photo decoder = **mlp**, video decoder = **mlp**, each combined
per AU with the Phase-1 rules (rules kept where they score higher on held-out actors):

- photo: rules kept for AU4, AU5
- video: rules kept for AU4, AU5

Training details: inputs are 52 blendshapes, 37 pose-free anatomical distances and the 21
rule-layer AU values; mirror augmentation (left/right swapped); teacher labels median-filtered
over 3 frames. The per-AU rule/learned choice uses the same cross-validation that is reported,
so the hybrid row is slightly optimistic.

## Intensity calibration (FACS 0-5 units, photo decoder)

Quantile mapping per learned AU (held-out predictions -> teacher distribution; fitted on the
same held-out predictions it is scored on, so mildly optimistic).
Bias = mean(predicted - teacher) on strong frames (teacher >= 2.5).

| AU | MAE before | MAE after | strong-frame bias before | after | strong frames |
|---|---|---|---|---|---|
| AU1 | 0.57 | 0.60 | -0.54 | -0.47 | 5232 |
| AU2 | 0.35 | 0.32 | -0.71 | -0.94 | 1088 |
| AU6 | 0.18 | 0.18 | +nan | +nan | 0 |
| AU9 | 0.17 | 0.17 | +nan | +nan | 4 |
| AU12 | 0.29 | 0.30 | -0.47 | -0.31 | 678 |
| AU15 | 0.17 | 0.17 | +nan | +nan | 0 |
| AU17 | 0.13 | 0.14 | +nan | +nan | 0 |
| AU20 | 0.11 | 0.11 | +nan | +nan | 0 |
| AU25 | 0.26 | 0.25 | -0.16 | -0.09 | 6156 |
| AU26 | 0.48 | 0.48 | -0.46 | -0.38 | 2709 |

## Emotion recognition (clip level, 7 classes, chance 0.20)

| Method | Accuracy |
|---|---|
| Phase-1 emotion rules | 0.28 |
| classifier on Phase-1 rule AUs | 0.47 |
| classifier on learned AUs | 0.40 |
| classifier on all 21 rule AUs | 0.54 |
| classifier on merged AUs (engine) | 0.51 |
| classifier on rule + merged AUs | 0.54 |

Confusion matrix (emotion model kept: rules; rows = acted emotion, columns = predicted):

| | angry | disgust | fearful | happy | neutral | sad | surprised |
|---|---|---|---|---|---|---|---|
| angry | 34 | 7 | 10 | 0 | 4 | 1 | 8 |
| disgust | 1 | 46 | 0 | 0 | 4 | 10 | 3 |
| fearful | 10 | 9 | 19 | 3 | 1 | 9 | 13 |
| happy | 0 | 0 | 3 | 53 | 4 | 0 | 4 |
| neutral | 4 | 12 | 1 | 7 | 57 | 12 | 3 |
| sad | 0 | 12 | 6 | 2 | 15 | 27 | 2 |
| surprised | 8 | 6 | 9 | 0 | 10 | 6 | 25 |
