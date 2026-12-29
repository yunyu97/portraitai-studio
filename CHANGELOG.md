# Changelog

## 1.1.4

- Windows installer (`PortraitAIStudio-windows-setup.exe`): Start menu entry, optional desktop shortcut,
  no administrator rights needed. Installing a newer version uninstalls the older one first and shows each
  step. It asks you to save if the app is open, and offers to delete unzipped copies of earlier versions.
  Photos, videos and projects are kept.

## 1.1.3

- Rebuilt smile edit. The smile and cheek raise are now one smooth deformation in mouth coordinates
  instead of separate landmark pulls with every other landmark pinned, which puffed the lips, made the
  upper lip wavy and bent glasses frames. Upper and lower lip now move together (lip thickness kept),
  the corners curve up from a still centre, and nothing moves within 0.45 eye-widths of the eyes.
  On six test portraits at the default strength the mouth corners move further than before
  (+1.22 vs +0.94 SD of natural variation) and the anatomy check passes on all six.

## 1.1.2

- Beat-matched mix: the song is first brought to the same loudness as the clips' own sound, so loud
  footage (street drums) no longer buries it. In this mode Music level is relative to the clips
  (0 dB = equally loud) and starts at 0 dB.

## 1.1.1

- Beat-matched mix: no more false "keys may clash" warnings when the clips' sound is mostly percussion
  (drums have no key); the log says "no clear key (mostly percussion)" instead.

## 1.1.0

- **Beat-matched music mix** (Video tab, Music › Mix). For clips with their own music, such as a guitar:
  the song is lined up with the clips' beat instead of being lowered under them.
  - *Stretch the song to the clips' tempo*: time-stretches the song (best within about 8%), then aligns the beats.
  - *Keep the song's tempo, line up the beats*: shifts the song so the most beats coincide.
  - **Match beats** reports both tempos, the stretch and shift, and whether the keys go together; the timeline
    preview then plays the aligned song. Snap cuts to beats uses the aligned song in this mode.
  - **Nudge song** (¼-beat steps, +½ beat button): tempo matching is exact (within 0.1% in tests on real music),
    but between different instruments the automatic placement can land half a beat off, so it is adjustable by ear.
- More accurate tempo: fitted through all beats instead of the median spacing (120.0 instead of 117.5 BPM on a
  120 BPM test track at 22 kHz).
- The player no longer says a render includes "AI edits" when no clip used AI.
- New app icon (clapperboard, music notes and scissors), also used for the app's windows. The name and
  logo are © 2026 yunyu97, all rights reserved (noted in the README and Help › About).
- Tests use the CC0 sample portrait shipped in the repository, so the photo-editing tests run on a fresh clone.

## 1.0.0

First release: layered photo editor with anatomy-aware AI edits (every face in group photos), learned
professional retouch, crop, video timeline with playback, beat-snapped cuts, ducked music, stem separation
(full build), Windows and macOS (Apple Silicon and Intel) builds.
