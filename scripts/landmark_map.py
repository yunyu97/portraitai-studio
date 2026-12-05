"""Render all 478 face-mesh landmark numbers on an enlarged face crop.

Used to pick the landmark chains that trace each muscle (anatomy/facs.py).
Usage:  python scripts/landmark_map.py out.png [photo]
"""
import sys
from pathlib import Path

import cv2
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai.perception import FaceTracker
bgr = cv2.imread(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "test_media" / "portrait.jpg"))
f = FaceTracker()(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))[0]
p = f.landmarks[:, :2]
x0, y0 = p.min(0) - 20; x1, y1 = p.max(0) + 20
S = 2600 / (x1 - x0)
crop = cv2.resize(bgr[int(y0):int(y1), int(x0):int(x1)], None, fx=S, fy=S)
crop = (crop * 0.6).astype("uint8")
for i, (x, y) in enumerate(p):
    q = (int((x - x0) * S), int((y - y0) * S))
    cv2.circle(crop, q, 3, (0, 255, 255), -1)
    cv2.putText(crop, str(i), (q[0] + 3, q[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(sys.argv[1], crop)
print(crop.shape, f.head_pose_deg)
