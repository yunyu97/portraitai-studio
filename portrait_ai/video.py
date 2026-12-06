"""Phase 5: temporally consistent portrait video editing.

Per-frame editing flickers: landmarks jitter, masks change shape and detected
spots appear and disappear. This module keeps edits stable over time:

  * landmarks are One-Euro filtered before they drive masks and warps
  * expression edits are ADDITIVE and smoothed: '+smile' is added on top of the
    person's own changing expression, so natural motion (speech, blinks) survives
  * retouch uses no per-frame spot inpainting (spots would pop in and out)
  * segmentation runs on keyframes only; the face masks come from landmarks
  * the original audio track is copied into the output

Flicker is measured: the frame-to-frame change inside the face region of the
edited video, relative to the same quantity in the original (1.0 = no extra flicker).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from . import anatomy
from .anatomy.decoder import AUDecoder, merge_with_rules
from .edits import enhance, roi, warp
from .edits.editor import EditRecipe
from .edits.masks import FaceMasks
from .edits.pro_retouch import pro_retouch
from .edits.retouch import retouch
from .perception import FaceTracker, Segmenter
from .temporal import OneEuro


def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def mux_audio(video_no_audio: Path, source_with_audio: Path, out: Path) -> bool:
    """Copy the source's audio track (if any) into the edited video. Returns True on success."""
    ff = _ffmpeg()
    if not ff:
        shutil.copy(video_no_audio, out)
        return False
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(video_no_audio), "-i", str(source_with_audio),
           "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        shutil.copy(video_no_audio, out)
        return False
    return True


def flicker(frames_a: list[np.ndarray], masks: list[np.ndarray]) -> float:
    """Mean absolute frame-to-frame change inside the given (per-frame) region."""
    d = []
    for i in range(1, len(frames_a)):
        m = (masks[i] > 0.5) & (masks[i - 1] > 0.5)
        if m.sum() > 100:
            d.append(np.abs(frames_a[i].astype(np.int16) - frames_a[i - 1].astype(np.int16))[m].mean())
    return float(np.mean(d)) if d else 0.0


def edit_video(src: str | Path, out: str | Path, recipe: EditRecipe, max_seconds: float | None = None,
               seg_every: int = 15, progress=print) -> dict:
    src, out = Path(src), Path(out)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = FaceTracker(video=True)
    seg_model = Segmenter(video=True) if recipe.bg_blur > 0 else None
    decoder = AUDecoder.load("video")
    lm_f = OneEuro(min_cutoff=1.0, beta=0.01)        # stronger than analysis: edits need steady anchors
    amt_f = OneEuro(min_cutoff=0.8, beta=0.0)        # edit amounts change slowly
    dt = 1.0 / fps
    tmp_dir = Path(tempfile.mkdtemp(prefix="portrait_video_"))
    tmp_video = tmp_dir / "video.mp4"
    writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    requested = recipe.au_amounts()
    codes = sorted(requested)
    stats = {"frames": 0, "face_frames": 0}
    sample_orig, sample_edit, sample_mask = [], [], []
    last_seg = None
    i, t0 = 0, time.time()
    while True:
        ok, bgr = cap.read()
        if not ok or (max_seconds and i / fps >= max_seconds):
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        faces = tracker(rgb, int(i * 1000 / fps))
        img = rgb
        face_mask = np.zeros((H, W), np.float32)
        if faces:
            face = faces[0]
            face.landmarks = lm_f(face.landmarks, dt)
            aus = anatomy.action_units(face.blendshapes)
            if decoder is not None:
                aus = merge_with_rules(aus, decoder(face))
            if i < 240:                                # only needed for the flicker measurement
                face_mask = FaceMasks(rgb.shape, face, None).face_oval()
            # edit a crop around the face only, then paste it back
            img, face_c, _, box = roi.crop_face(rgb, face)
            masks = FaceMasks(img.shape, face_c, None)
            if recipe.pro_retouch > 0:
                img, _ = pro_retouch(img, masks, aus, recipe.pro_retouch, recipe.keep_expression)
            if recipe.retouch > 0:
                img, _ = retouch(img, masks, aus, recipe.retouch, blemishes=False,
                                 keep_expression=recipe.keep_expression)
            if recipe.teeth > 0:
                img = enhance.whiten_teeth(img, masks, recipe.teeth)
            if recipe.eyes > 0:
                openness = 1.0 - max(face.blendshapes.get("eyeBlinkLeft", 0), face.blendshapes.get("eyeBlinkRight", 0))
                img = enhance.enhance_eyes(img, masks, recipe.eyes, eye_openness=openness * 1.5)
            if codes:
                capped = warp.capped_amounts(requested, aus)
                sm = amt_f(np.array([capped[c] for c in codes]), dt)
                amounts = dict(zip(codes, map(float, sm)))
            else:
                amounts = {}
            D = warp.au_displacements(face_c, amounts)
            if recipe.slim > 0:
                D = D + warp.slim_displacements(face_c, recipe.slim)
            img = roi.paste(rgb, warp.warp_image(img, face_c, D), box)
            stats["face_frames"] += 1
        else:
            lm_f.reset()
        if seg_model is not None:
            if i % seg_every == 0 or last_seg is None:
                last_seg = seg_model(rgb, int(i * 1000 / fps))
            img = enhance.blur_background(img, last_seg, recipe.bg_blur)
        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if i < 240:                                   # first ~8 s used for the flicker measurement
            sample_orig.append(rgb); sample_edit.append(img); sample_mask.append(face_mask)
        i += 1
        stats["frames"] = i
        if progress and i % 30 == 0:
            progress(f"  frame {i}  ({i / (time.time() - t0):.1f} fps)")
    cap.release()
    writer.release()
    tracker.close()
    if seg_model:
        seg_model.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    stats["audio_copied"] = mux_audio(tmp_video, src, out)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    f0, f1 = flicker(sample_orig, sample_mask), flicker(sample_edit, sample_mask)
    stats.update(fps=fps, seconds=round(i / fps, 2), processing_fps=round(i / (time.time() - t0), 2),
                 flicker_original=round(f0, 3), flicker_edited=round(f1, 3),
                 flicker_ratio=round(f1 / f0, 3) if f0 > 0 else None)
    out.with_suffix(".json").write_text(json.dumps({"recipe": recipe.__dict__, **stats}, indent=1, default=str))
    return stats
