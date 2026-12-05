"""Verify the left/right landmark mirror table by reflecting across the facial midline.

Usage:  python scripts/check_mirror.py [frontal_photo]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai.perception import FaceTracker
from portrait_ai.anatomy.facs import MIRROR
bgr = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "test_media" / "portrait.jpg"))
f = FaceTracker()(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))[0]
P = f.landmarks[:, :2]; io = f.interocular
mid = P[[10,151,9,8,168,6,197,195,5,4,1,0,17,18,200,199,175,152]]
c = mid.mean(0); u,s,vt = np.linalg.svd(mid-c); d = vt[0]; n = np.array([-d[1], d[0]])
def refl(p): return p - 2*np.dot(p-c, n)*n
bad = 0
for r, l in MIRROR.items():
    q = refl(P[r]); err = np.linalg.norm(q-P[l])/io
    nn = int(np.argmin(np.linalg.norm(P-q,axis=1)))
    if err > 0.08 and nn != l:
        bad += 1; print(f"{r}->{l}: err {err:.2f}, nearest {nn} ({np.linalg.norm(P[nn]-q)/io:.2f})")
print("checked", len(MIRROR), "bad", bad)
