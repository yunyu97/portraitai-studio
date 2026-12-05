"""Analyze a portrait photo or video: what every facial muscle is doing, frame by frame.

Outputs (in the output folder):
  <name>_overlay.png / .mp4   muscle heatmap + skeleton + info panel
  <name>_analysis.json         per-frame AUs, muscles, emotions, head pose; plus summary
  <name>_timeline.png          (video) AU heatmap and emotion curves over time
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import anatomy
from .anatomy.decoder import AUDecoder, facs_grade, merge_with_rules
from .perception import FaceTracker, PoseTracker, Segmenter
from .temporal import OneEuro, movement_events
from .viz import overlay

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def _frame_record(face, pose, t: float | None = None, decoder: AUDecoder | None = None
                  ) -> tuple[dict, dict | None]:
    rec: dict = {"t": t} if t is not None else {}
    acts = None
    if face is not None:
        rule_aus = anatomy.action_units(face.blendshapes)
        aus, learned = rule_aus, None
        if decoder is not None:
            learned = decoder(face)
            aus = merge_with_rules(rule_aus, learned)
        acts = anatomy.muscle_activations(aus)
        rec["face"] = {
            "au_source": f"learned ({decoder.kind}) + rules" if decoder else "rules",
            "aus": {k: [round(r, 3), round(l, 3)] for k, (r, l) in aus.items()},
            "facs_grade": {k: facs_grade(v) for k, v in learned.items()} if learned else None,
            # per-frame emotion prototypes are tuned to the rule layer's scale (and the rule AUs
            # carried more emotion signal in Phase 2), so they are scored on the rule values
            "emotions": {k: round(v, 3) for k, v in anatomy.emotions(rule_aus).items()},
            "smile_genuineness": anatomy.smile_genuineness(aus),
            "head_pose": [round(x, 1) for x in face.head_pose_deg],
        }
        if decoder is not None:
            rec["face"]["aus_rules"] = {k: round(float(np.mean(v)), 3) for k, v in rule_aus.items()}
    if pose is not None:
        rec["pose_visible"] = int((pose.visibility > 0.5).sum())
    return rec, acts


def _resize(bgr: np.ndarray, max_side: int | None) -> np.ndarray:
    if max_side and max(bgr.shape[:2]) > max_side:
        s = max_side / max(bgr.shape[:2])
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return bgr


def analyze_image(path: Path, out_dir: Path, seg: bool = True, pose: bool = True,
                  max_side: int | None = 1280) -> dict:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Cannot read image {path}")
    bgr = _resize(bgr, max_side)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    faces = FaceTracker()(rgb)
    face = faces[0] if faces else None
    p = PoseTracker()(rgb) if pose else None
    s = Segmenter()(rgb) if seg else None
    rec, acts = _frame_record(face, p, decoder=AUDecoder.load("photo"))
    vis = overlay.compose(bgr, rec, face, acts, p, s)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{path.stem}_overlay.png"), vis)
    result = {"source": str(path), "type": "image", "size": [bgr.shape[1], bgr.shape[0]],
              "faces_found": len(faces), "frame": rec}
    (out_dir / f"{path.stem}_analysis.json").write_text(json.dumps(result, indent=1))
    return result


def analyze_video(path: Path, out_dir: Path, seg: bool = False, seg_every: int = 10,
                  pose: bool = True, max_side: int | None = 720, max_seconds: float | None = None,
                  smooth: bool = True, progress=print) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    face_t, pose_t = FaceTracker(video=True), (PoseTracker(video=True) if pose else None)
    seg_t = Segmenter(video=True) if seg else None
    lm_filter, bs_filter = OneEuro(min_cutoff=1.5, beta=0.02), OneEuro(min_cutoff=2.0, beta=0.5)
    decoder = AUDecoder.load("video")

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    frames, last_seg = [], None
    i, t0 = 0, time.perf_counter()
    dt = 1.0 / fps
    while True:
        ok, bgr = cap.read()
        if not ok or (max_seconds and i / fps >= max_seconds):
            break
        bgr = _resize(bgr, max_side)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ts = int(i * 1000 / fps)
        faces = face_t(rgb, ts)
        face = faces[0] if faces else None
        if face is not None and smooth:
            face.landmarks = lm_filter(face.landmarks, dt)
            names = list(face.blendshapes)
            vals = bs_filter(np.array([face.blendshapes[n] for n in names]), dt)
            face.blendshapes = dict(zip(names, map(float, vals)))
        elif face is None:
            lm_filter.reset(); bs_filter.reset()
        p = pose_t(rgb, ts) if pose_t else None
        if seg_t and i % seg_every == 0:
            last_seg = seg_t(rgb, ts)
        rec, acts = _frame_record(face, p, t=round(i / fps, 3), decoder=decoder)
        frames.append(rec)
        vis = overlay.compose(bgr, rec, face, acts, p, last_seg)
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_overlay.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        i += 1
        if progress and i % 30 == 0:
            el = time.perf_counter() - t0
            progress(f"  frame {i}/{n_total or '?'}  ({i / el:.1f} fps)")
    cap.release()
    if writer:
        writer.release()
    for tr in (face_t, pose_t, seg_t):
        if tr:
            tr.close()

    summary = summarize(frames)
    if decoder is not None:
        ce = decoder.clip_emotion_from_records([f["face"] for f in frames if "face" in f])
        if ce:
            summary["clip_emotion_learned"] = {k: round(v, 3) for k, v in sorted(ce.items(), key=lambda kv: -kv[1])}
    result = {"source": str(path), "type": "video", "fps": fps, "frames": len(frames),
              "summary": summary, "per_frame": frames}
    (out_dir / f"{path.stem}_analysis.json").write_text(json.dumps(result))
    if frames:
        plot_timeline(frames, out_dir / f"{path.stem}_timeline.png", title=path.name)
    return result


def summarize(frames: list[dict]) -> dict:
    """Per-AU statistics and muscle-movement events (onset/apex/offset) over a clip."""
    with_face = [f for f in frames if "face" in f]
    if not with_face:
        return {"face_frames": 0}
    t = np.array([f["t"] for f in with_face])
    out = {"face_frames": len(with_face), "action_units": {}, "emotion_share": {}}
    for code, au in anatomy.ACTION_UNITS.items():
        v = np.array([np.mean(f["face"]["aus"][code]) for f in with_face])
        out["action_units"][code] = {
            "name": au.name,
            "muscles": [anatomy.MUSCLES[m].latin for m in au.muscles],
            "mean": round(float(v.mean()), 3),
            "peak": round(float(v.max()), 3),
            "resting_baseline": round(float(np.percentile(v, 5)), 3),
            "events": movement_events(t, v),
        }
    dom = [max(f["face"]["emotions"], key=f["face"]["emotions"].get) for f in with_face]
    for e in set(dom):
        out["emotion_share"][e] = round(dom.count(e) / len(dom), 3)
    return out


def plot_timeline(frames: list[dict], out_path: Path, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([f["t"] for f in frames])
    codes = list(anatomy.ACTION_UNITS)
    M = np.array([[np.mean(f["face"]["aus"][c]) if "face" in f else np.nan for f in frames] for c in codes])
    emos = list(anatomy.EMOTION_PROTOTYPES) + ["contempt"]
    E = {e: [f["face"]["emotions"][e] if "face" in f else np.nan for f in frames] for e in emos}

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 2.2]})
    for e in emos:
        a1.plot(t, E[e], label=e, lw=1.6)
    a1.set_ylabel("emotion score"); a1.set_ylim(0, 1); a1.legend(ncol=7, fontsize=8, loc="upper right")
    a1.set_title(f"Muscle activity timeline  {title}")
    a1.grid(alpha=0.25)
    im = a2.imshow(M, aspect="auto", cmap="inferno", vmin=0, vmax=1, interpolation="nearest",
                   extent=[t[0], t[-1] if len(t) > 1 else 1, len(codes) - 0.5, -0.5])
    labels = [f"{c} {anatomy.ACTION_UNITS[c].name}" for c in codes]
    a2.set_yticks(range(len(codes)), labels, fontsize=8)
    a2.set_xlabel("time (s)")
    fig.colorbar(im, ax=a2, fraction=0.025, label="AU intensity")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def analyze(path: str | Path, out_dir: str | Path = "output", **kw) -> dict:
    path, out_dir = Path(path), Path(out_dir)
    if path.suffix.lower() in VIDEO_EXT:
        return analyze_video(path, out_dir, **kw)
    kw.pop("seg_every", None); kw.pop("max_seconds", None); kw.pop("smooth", None)
    return analyze_image(path, out_dir, **kw)
