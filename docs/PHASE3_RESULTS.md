# Phase 3 results: anatomy-aware edits, verified by re-measurement

9 test faces (8 RAVDESS frames from 8 actors + the MediaPipe sample portrait).
**Anatomy** = share of requested muscle changes whose own anatomical distance (brow height,
brow gap, lid height, mouth-corner height ...) moved >= 0.5 SD of natural variation per unit
asked; **SD/unit** = the mean size of that move. **Tracker** = share that MediaPipe's
blendshapes read as that AU (>= 1/4 of the request): a stricter, indirect check. **Drift** = other AUs that
changed by > 0.12. **Upper-face shift** = RMS movement of forehead/temple/cheekbone landmarks
in interocular units (identity proxy; 0.01 ≈ 1 px at this size). **Outside** = max pixel
change outside the face region (0 = untouched).

| Edit | anatomy | SD/unit | tracker | drift (AUs) | upper-face shift | outside | texture kept | time |
|---|---|---|---|---|---|---|---|---|
| retouch 0.7 | - | - | - | 0.0 | 0.009 | 0 | 100% | 2142 ms |
| smile +0.5 (genuine) | 100% (n=9) | 1.91 | 61% | 1.1 | 0.014 | 0 | - | 806 ms |
| smile +0.5 (posed) | 100% (n=9) | 2.08 | 78% | 1.6 | 0.013 | 0 | - | 823 ms |
| brows up (AU1+2 +0.5) | 100% (n=9) | 1.47 | 39% | 0.4 | 0.035 | 0 | - | 830 ms |
| frown (AU4 +0.5) | 89% (n=9) | 1.05 | 11% | 0.6 | 0.028 | 0 | - | 808 ms |
| sad mouth (AU15 +0.5) | 100% (n=9) | 1.60 | 11% | 1.9 | 0.008 | 0 | - | 817 ms |
| eyes wider (AU5 +0.5) | 100% (n=9) | 0.87 | 0% | 0.2 | 0.014 | 0 | - | 826 ms |
| intensify sadness 0.5 | 83% (n=9) | 1.15 | 25% | 1.4 | 0.018 | 0 | - | 850 ms |
| intensify surprise 0.5 | 100% (n=9) | 1.40 | 22% | 0.3 | 0.038 | 0 | - | 834 ms |
| relax smile -0.5 | 100% (n=4) | 2.58 | 75% | 0.3 | 0.005 | 0 | - | 883 ms |
| slim 0.5 | - | - | - | 0.0 | 0.010 | 0 | - | 840 ms |
| eyes+teeth 0.6 | - | - | - | 0.0 | 0.002 | 0 | - | 790 ms |

## Reading the results

* **Anatomy check:** every single-muscle edit moves its own anatomical distance on 89-100% of
  faces at amount 0.5, at 0.9-2.6 SD of natural variation per unit asked. Pull sizes were
  calibrated to this (frown AU4 and eye-widening AU5 were half as strong at first).
* **Tracker check is much lower (0-78%).** MediaPipe's blendshape network reads static shape
  changes conservatively, especially brows and lids: in real faces those muscles also crease
  the skin, and a warp moves skin without creating new creases. Smiles, which change the
  mouth outline a lot, pass the tracker most often. Closing this gap needs appearance edits
  (synthesising creases), planned with the learned models of Phase 4.
* **Combined edits need anatomy, not addition.** Sadness = AU1 + AU4 makes the OBLIQUE brow
  (inner corners raised and drawn together); simply adding AU4's downward pull cancelled AU1.
  Modelling the interaction raised 'intensify sadness' from 61% to 83%.
* **Locality:** pixels outside the face region never change (max change 0), and the
  forehead/cheekbone outline moves < 0.04 interocular units, mostly from brow edits.
* **Retouch** keeps ~100% of fine skin texture (pores) on these 720p faces; it removes red
  spots by default and keeps moles/freckles unless asked.
* Test faces are mostly RAVDESS frames (frontal, studio lit, 720p): results on side views,
  hard light, glasses or beards are not measured yet.
