"""Turn video clips into training data: per-frame features + teacher AU labels.

For every `--step`-th frame: MediaPipe blendshapes + geometric features
(portrait_ai.anatomy.geometry) and LibreFace AU intensities on the aligned
face. Writes one .npz per clip to data/features/. Already-processed clips
are skipped, so it can be re-run as more data arrives.

Usage:  python scripts/build_dataset.py [video_folder] [--step 2]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai.anatomy import geometry  # noqa: E402
from portrait_ai.perception import FaceTracker  # noqa: E402
from portrait_ai.teacher.libreface import LibreFaceTeacher, align_face  # noqa: E402
from prepare_ravdess import parse_name  # noqa: E402

OUT = ROOT / "data" / "features"


def process_clip(path: Path, teacher: LibreFaceTeacher, step: int):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = FaceTracker(video=True)
    t, feats, pose, crops = [], [], [], []
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        faces = tracker(rgb, int(i * 1000 / fps))      # track every frame, keep every `step`-th
        if faces and i % step == 0:
            f = faces[0]
            t.append(i / fps)
            feats.append(geometry.feature_vector(f))
            pose.append(f.head_pose_deg)
            crops.append(align_face(rgb, f.landmarks))
        i += 1
    tracker.close()
    if not feats:
        return None
    inten, det = [], []
    for k in range(0, len(crops), 32):
        a, b = teacher(crops[k:k + 32])
        inten.append(a); det.append(b)
    return dict(t=np.array(t, np.float32), X=np.stack(feats), head_pose=np.array(pose, np.float32),
                au_intensity=np.concatenate(inten), au_detect=np.concatenate(det),
                feature_names=np.array(geometry.FEATURE_NAMES), fps=fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(ROOT / "data" / "ravdess" / "videos"))
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = LibreFaceTeacher()
    clips = sorted(Path(args.folder).glob("*.mp4"))
    todo = [c for c in clips if not (OUT / f"{c.stem}.npz").exists()]
    print(f"{len(clips)} clips, {len(todo)} to process", flush=True)
    t0 = time.perf_counter()
    for n, clip in enumerate(todo, 1):
        d = process_clip(clip, teacher, args.step)
        if d is None:
            print(f"  no face: {clip.name}", flush=True)
            continue
        meta = parse_name(clip.name)
        np.savez_compressed(OUT / f"{clip.stem}.npz", **d, emotion=meta["emotion"],
                            intensity=meta["intensity"], actor=meta["actor"])
        if n % 10 == 0 or n == len(todo):
            el = time.perf_counter() - t0
            print(f"  {n}/{len(todo)}  {el / n:.1f} s/clip, ~{el / n * (len(todo) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
