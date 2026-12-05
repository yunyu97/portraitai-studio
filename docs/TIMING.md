# Muscle timing measured on RAVDESS

Teacher AU curves (LibreFace) on acted speech clips, ~3.5 s each, sampled at 15 fps.
**Fires** = share of clips in which the AU makes at least one onset→apex→offset action;
**level** = 90th-percentile intensity (FACS 0..5); durations are medians over actions.

## How to read this

* **Levels are the reliable part.** Going from normal to strong, the biggest changes are in
  secondary upper-face and chin muscles: sadness AU17 0.1→0.7 (fires in 16%→59% of clips),
  surprise AU2 1.2→1.8, disgust AU9 0.6→1.1, sadness AU1 2.2→2.7; the main smile muscle
  barely moves (happiness AU12 2.5→2.7, AU6 1.1→1.2), nor does surprise AU5 (1.2→1.3).
  An 'intensify expression' edit should therefore add the secondary muscles, not just
  exaggerate the main one. (8 actors: treat differences under ~0.3 as noise.)
* **Durations here are speech pulses, not expression onsets.** The 0.1-0.3 s actions match
  syllable rate: actors hold the expression while talking and the AUs pulse with speech.
  True onset/apex/offset of a whole expression needs clips that start from a neutral face.
* AU4 (brow lowerer) fires in ~55-60% of neutral/calm clips: brows move with speech
  emphasis, so AU4 alone is weak evidence of anger or concentration.
* RAVDESS smiles are speech smiles: AU6 only reaches ~1/5. Broad Duchenne smiles are
  absent from this data (see PHASE2_RESULTS.md, calibration).

## happy (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU6 | 94% | 1.1 | 0.13 | 0.13 | 0.20 |
| AU12 | 100% | 2.5 | 0.20 | 0.07 | 0.20 |

## happy (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU6 | 88% | 1.2 | 0.20 | 0.13 | 0.20 |
| AU12 | 100% | 2.7 | 0.27 | 0.07 | 0.20 |

## sad (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU1 | 94% | 2.2 | 0.20 | 0.07 | 0.27 |
| AU4 | 59% | 1.5 | 0.27 | 0.07 | 0.40 |
| AU15 | 12% | 0.5 | 0.07 | 0.13 | 0.33 |
| AU17 | 16% | 0.1 | 0.13 | 0.07 | 0.13 |

## sad (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU1 | 100% | 2.7 | 0.27 | 0.07 | 0.27 |
| AU4 | 72% | 2.5 | 0.20 | 0.03 | 0.27 |
| AU15 | 16% | 0.6 | 0.13 | 0.00 | 0.27 |
| AU17 | 59% | 0.7 | 0.13 | 0.07 | 0.20 |

## angry (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU4 | 53% | 0.8 | 0.20 | 0.07 | 0.40 |
| AU5 | 12% | 0.2 | 0.17 | 0.13 | 0.23 |
| AU9 | 0% | 0.1 | - | - | - |

## angry (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU4 | 88% | 1.7 | 0.20 | 0.07 | 0.20 |
| AU5 | 34% | 0.3 | 0.13 | 0.03 | 0.07 |
| AU9 | 28% | 0.2 | 0.13 | 0.07 | 0.13 |

## fearful (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU1 | 94% | 2.3 | 0.20 | 0.07 | 0.27 |
| AU2 | 25% | 0.4 | 0.27 | 0.07 | 0.13 |
| AU4 | 47% | 1.2 | 0.20 | 0.07 | 0.20 |
| AU5 | 41% | 0.5 | 0.20 | 0.00 | 0.20 |
| AU20 | 3% | 0.1 | 0.13 | 0.07 | 0.20 |

## fearful (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU1 | 97% | 2.7 | 0.13 | 0.07 | 0.27 |
| AU2 | 53% | 0.6 | 0.23 | 0.07 | 0.27 |
| AU4 | 81% | 2.1 | 0.27 | 0.10 | 0.37 |
| AU5 | 47% | 0.5 | 0.13 | 0.13 | 0.20 |
| AU20 | 6% | 0.2 | 0.20 | 0.17 | 0.10 |

## surprised (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU1 | 84% | 2.2 | 0.13 | 0.03 | 0.27 |
| AU2 | 53% | 1.2 | 0.30 | 0.13 | 0.27 |
| AU5 | 62% | 1.2 | 0.27 | 0.13 | 0.23 |
| AU26 | 100% | 2.2 | 0.13 | 0.07 | 0.27 |

## surprised (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU1 | 91% | 2.6 | 0.13 | 0.07 | 0.33 |
| AU2 | 62% | 1.8 | 0.30 | 0.13 | 0.40 |
| AU5 | 72% | 1.3 | 0.20 | 0.07 | 0.13 |
| AU26 | 100% | 2.4 | 0.07 | 0.07 | 0.20 |

## disgust (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU4 | 78% | 3.0 | 0.30 | 0.30 | 0.27 |
| AU9 | 56% | 0.6 | 0.23 | 0.07 | 0.37 |
| AU15 | 19% | 0.7 | 0.13 | 0.07 | 0.47 |
| AU17 | 62% | 0.4 | 0.13 | 0.00 | 0.13 |

## disgust (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU4 | 88% | 3.2 | 0.27 | 0.13 | 0.30 |
| AU9 | 72% | 1.1 | 0.20 | 0.07 | 0.27 |
| AU15 | 38% | 0.8 | 0.20 | 0.07 | 0.23 |
| AU17 | 78% | 1.1 | 0.13 | 0.07 | 0.13 |

## neutral (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU6 | 0% | 0.1 | - | - | - |
| AU12 | 0% | 0.2 | - | - | - |
| AU4 | 59% | 0.7 | 0.17 | 0.07 | 0.33 |

## calm (normal, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU6 | 22% | 0.1 | 0.27 | 0.00 | 0.13 |
| AU12 | 56% | 0.7 | 0.20 | 0.07 | 0.13 |
| AU4 | 53% | 0.7 | 0.20 | 0.03 | 0.33 |

## calm (strong, 32 clips)

| AU | fires | level (0-5) | onset s | apex s | offset s |
|---|---|---|---|---|---|
| AU6 | 22% | 0.3 | 0.20 | 0.07 | 0.13 |
| AU12 | 62% | 0.9 | 0.20 | 0.13 | 0.33 |
| AU4 | 72% | 1.0 | 0.27 | 0.13 | 0.47 |
