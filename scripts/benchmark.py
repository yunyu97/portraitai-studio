"""Measure how fast each perception model runs on this machine.

Usage:  python scripts/benchmark.py [image]
"""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from portrait_ai.perception import FaceTracker, PoseTracker, Segmenter  # noqa: E402


def bench(name, fn, n=20):
    fn()  # warm-up
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    ms = (time.perf_counter() - t) / n * 1000
    print(f"{name:<28} {ms:7.1f} ms   ({1000 / ms:5.1f} fps)")
    return out


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else "test_media/portrait.jpg"
    bgr = cv2.imread(img_path)
    if bgr is None:
        sys.exit(f"Cannot read {img_path}")
    print(f"Image {img_path}: {bgr.shape[1]}x{bgr.shape[0]}\n")
    for size in (None, 720):
        img = bgr
        if size and max(bgr.shape[:2]) > size:
            s = size / max(bgr.shape[:2])
            img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"-- at {rgb.shape[1]}x{rgb.shape[0]}")
        face, pose, seg = FaceTracker(), PoseTracker(), Segmenter()
        faces = bench("face landmarks+blendshapes", lambda: face(rgb))
        bench("body pose", lambda: pose(rgb))
        bench("segmentation (6 classes)", lambda: seg(rgb))
        print(f"   faces found: {len(faces)}\n")
        face.close(); pose.close(); seg.close()


if __name__ == "__main__":
    main()
