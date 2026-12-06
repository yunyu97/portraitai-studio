# PortraitAI Studio: user guide

```powershell
.venv\Scripts\python.exe -m portrait_ai.app
```

## Photo tab

| Area | What it does |
|---|---|
| Canvas | Mouse wheel zooms, drag pans. **Hold to compare** shows the original bottom layer. |
| Layers | The top of the list is the top layer. Tick boxes toggle visibility. Use **Add image** (e.g. a texture or second photo), **Duplicate**, **Delete**, **Up/Down**, plus opacity and blend mode (normal, multiply, screen, overlay, soft light, darken, lighten). |
| Adjust selected layer | Non-destructive brightness, contrast, saturation, temperature, sharpen and blur for one layer. |
| AI | Set the sliders, then **Apply AI edit**. The AI works on everything up to and including the selected layer, and adds the result as a **new layer** above it. Hide it, lower its opacity or delete it to undo. **Analyze face** lists emotions, smile genuineness and the active muscles. |

AI sliders:
- **Skin retouch**: rule-based frequency separation. It keeps pores, and keeps the
  wrinkles of active muscles while "Keep expression lines" is ticked.
- **Pro retouch (learned)**: the Phase 4 model trained on professionally retouched faces
  (FFHQR). It needs `models/retouch_unet.onnx`.
- **Smile / Brows up / Frown / Eyes wider**: muscle contractions (AU12 / AU1+2 / AU4 /
  AU5). Negative values relax a muscle, but never past rest. "Genuine smile" adds the
  cheek raise (AU6).
- **Intensify emotion**: adds the muscles that the emotion recruits as it gets stronger.
- **Slim jaw, Eye clarity, Teeth whitening, Background blur**.
- **Keep moles and freckles**: on by default; they are identity features.

After each AI edit the panel shows the **verification**: for every muscle asked, how far
its anatomical distance moved (in SD of natural variation), whether the face tracker also
reads it, which other muscles drifted, and whether anything outside the face changed.

File menu: open image, save/open project (`project.pai` folder: one PNG per layer plus
JSON), and export the composite as JPG/PNG. Ctrl+Z undoes layer operations.

## Video tab

| Area | What it does |
|---|---|
| Clips | **Add clips** (mp4/mov/avi/mkv/webm), reorder, set **In/Out** trim points; the scrub bar previews frames. |
| AI per clip | **Use the Photo tab's AI settings for this clip** stores the current recipe on the clip (shown as `[AI]`). Rendering applies it with temporal smoothing. |
| Music | **Choose music**. **Analyze** shows tempo, beats, key candidates and loudness. **Snap cuts to beats** trims the clip ends so each cut lands on a beat. **Separate stems** writes vocals/drums/bass/other WAVs next to the song. |
| Levels | Music level, and how far the music ducks while someone speaks. |
| Render | Writes an MP4: clips conformed to 1280x720 at 30 fps, AI edits applied, clip sound plus ducked music, normalised to -16 LUFS. |

## Limits (honest list)

- Everything runs on the CPU. After the face is analysed, a photo AI edit takes 0.2-0.4 s.
  Video AI editing at 1280x720 runs at about 1.8 frames per second (about 1 with Pro retouch
  on), so a 30 s clip at 30 fps takes 8-15 minutes to render. Clips without AI edits render
  at ffmpeg speed.
- Face edits act on the most prominent face only.
- The learned models (AU decoder, pro retouch) were trained on non-commercial datasets,
  so this build is for personal / research use (see DATA.md).
- Tested on frontal, evenly lit faces. Strong side views, heavy shadows, glasses and
  beards are less reliable.
