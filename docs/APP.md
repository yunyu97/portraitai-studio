# PortraitAI Studio: user guide

```powershell
.venv\Scripts\python.exe -m portrait_ai.app
```

## Photo tab

| Area | What it does |
|---|---|
| Tools (above the canvas) | **Pan / zoom** (H): drag to scroll, mouse wheel to zoom. **Move layer** (V): drag the selected photo. **Crop** (C): drag a rectangle; drag inside it to move it. **Fit view** shows the whole image. **Hold to compare** shows the bottom layer. |
| Layers | The top of the list is the top layer, with thumbnails. Tick boxes toggle visibility. **Add photos** places one or more photos as their own layers, fitted inside the canvas without stretching. Also **Duplicate**, **Delete**, **Up/Down**, plus opacity and blend mode (normal, multiply, screen, overlay, soft light, darken, lighten). |
| Position and size | For the selected photo layer: X/Y position, size in %, **Fit canvas**, **Fill canvas**, **100 %**. Each photo keeps its full resolution, so shrinking and enlarging again loses nothing. |
| Crop | Pick an aspect ratio (free, same as canvas, same as selected photo, 1:1, 4:5, 2:3, 3:2, 9:16, 16:9), drag the rectangle, then **Apply crop**. It crops the whole image (every layer) or, with **Crop only the selected layer** ticked, just that photo while the canvas keeps its size. **Select all** starts from the largest rectangle of that shape. Ctrl+Z undoes a crop. |
| Adjust selected layer | Non-destructive brightness, contrast, saturation, temperature, sharpen and blur for one layer. |
| AI | Choose what the AI edits: **Selected layer only** (default: each photo is edited on its own, at its full resolution, whatever is above or below it) or **Everything visible up to the selected layer** (the merged image). Set the sliders, then **Apply AI edit**. The result is a **new layer** above the source. Hide it, lower its opacity or delete it to undo. An AI layer made from a photo moves, resizes and crops together with that photo. **Faces**: **All faces in the photo** (default; group photos: every face is found, even small ones, and edited on its own) or **Largest face only**. **Analyze face** lists each face's emotions, then the largest face's muscles in detail. **Hold to show what the selected AI layer changed** paints every changed pixel magenta, since edits on small faces are easy to miss at full-photo zoom. |

Several photos in one picture (collage):
1. **File > New canvas** (Ctrl+N), for example 1920x1080; or open one photo as the base.
2. **Add photos** (Ctrl+Shift+O), selecting several at once if you like.
3. Select a photo in the list, then place it with **Move layer** or the Position and size box.
4. With that photo selected, set the AI sliders and **Apply AI edit**. Repeat for each photo with different settings.
5. **Crop** to the final framing and **File > Export image**.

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

Help menu: **About** shows the version, the non-commercial notice and credits.

File menu: open image, new canvas, add photos as layers, save/open project (`project.pai`
folder: one PNG per layer, each photo's full-resolution original, plus JSON), and export
the composite as JPG/PNG. Ctrl+Z undoes layer operations, moves and crops.

## Video tab

| Area | What it does |
|---|---|
| Player | **Play** menu: **Selected clip** (plays from its In to its Out point), **Whole timeline, with music** (all clips in order, music underneath at the music level), or **Rendered video** (the finished file, with AI edits and mixed audio; it opens automatically after a render). **Play/Pause** (Space), **Stop**, **Loop**, a seek bar, time display and volume. **Set In here** / **Set Out here** trim the clip under the playhead. |
| Clips | **Add clips** (mp4/mov/avi/mkv/webm), reorder, type **In/Out** trim points or set them from the player. |
| AI per clip | **Use the Photo tab's AI settings for this clip** stores the current recipe on the clip (shown as `[AI]`). Rendering applies it with temporal smoothing. |
| Music | **Choose music**. **Analyze** shows tempo, beats, key candidates and loudness. **Snap cuts to beats** trims the clip ends so each cut lands on a beat. **Separate stems** writes vocals/drums/bass/other WAVs next to the song. |
| Levels | Music level, and how far the music ducks while someone speaks. |
| Mix | **Background music (dips under speech)**: the song plays under the clips and is lowered whenever someone talks. **Beat-matched with the clips' own sound**: for clips that carry their own music (a guitar, a band). The song is lined up with the beat of the clips' sound and nothing is lowered. Choose **Stretch the song to the clips' tempo** (the song is sped up or slowed down to the clips' tempo, then lined up; best within about 8%, refused beyond 25%) or **Keep the song's tempo, line up the beats** (the song is only shifted, so the most beats coincide; if the tempos differ, the beats drift apart over time and the log says so). **Match beats** does the alignment now, reports both tempos, how far the song was stretched or shifted, and whether the two keys go together, and the timeline preview then plays the aligned song. **Nudge song** moves it later or earlier in ¼-beat steps (**+½ beat** is one click): the tempo match is exact, but which beat counts as "the" beat can differ between instruments, so listen to the preview and nudge if the song sits between the clips' beats. Rendering re-matches with the final cuts and keeps your nudge. In this mode the song is brought to the clips' loudness first, and **Music level** is relative to that (0 dB = equally loud). |
| Render | Writes an MP4: clips conformed to 1280x720 at 30 fps, AI edits applied, clip sound plus ducked music, normalised to -16 LUFS. |

## Limits (honest list)

- Beat matching assumes a steady tempo in both recordings (most produced songs and a strummed guitar
  are; a freely played or rubato performance is not). It shifts and stretches the song but does not
  change its key: when the log says the keys may clash, pick another song or a different section.

- The clip and timeline previews play the original clips: AI edits, ducking and the
  1280x720 conform appear in the render. Play the render to see the final result.

- Everything runs on the CPU. After the face is analysed, a photo AI edit takes 0.2-0.4 s.
  Video AI editing at 1280x720 runs at about 1.8 frames per second (about 1 with Pro retouch
  on), so a 30 s clip at 30 fps takes 8-15 minutes to render. Clips without AI edits render
  at ffmpeg speed.
- Photo edits act on every face (up to 12); video edits act on the most prominent face only.
- Edits never push a muscle past its natural range: a smile on a face that is already
  smiling broadly changes little, and the report says so.
- The learned models (AU decoder, pro retouch) were trained on non-commercial datasets,
  so this build is for personal / research use (see DATA.md).
- Tested on frontal, evenly lit faces. Strong side views, heavy shadows, glasses and
  beards are less reliable.
