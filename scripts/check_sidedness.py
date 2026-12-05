"""Settle which side MediaPipe's '...Left' blendshapes refer to.

Geometry is unambiguous: on an unmirrored camera image, landmark 263/386/374
is the subject's LEFT eye (image right) and 33/159/145 the subject's right
(verified by scripts/landmark_map.py). Over many frames we correlate the
left-minus-right DIFFERENCE in geometry with the left-minus-right difference
in blendshapes. Positive correlation for 'eye closedness' and 'corner lift'
means '...Left' = subject's left (ARKit convention).

Usage:  python scripts/check_sidedness.py data/ravdess/videos [max_clips]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from portrait_ai.perception import FaceTracker  # noqa: E402


def eye_open(P, up, lo, a, b):
    return np.linalg.norm(P[up] - P[lo]) / np.linalg.norm(P[a] - P[b])


def main():
    folder = Path(sys.argv[1])
    max_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    clips = sorted(folder.glob("*.mp4"))[:max_clips]
    geo_eye, bs_eye, geo_smile, bs_smile = [], [], [], []
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        tracker = FaceTracker(video=True)
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % 2 == 0:
                faces = tracker(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), int(i * 1000 / 30))
                if faces:
                    f = faces[0]
                    P, b = f.landmarks[:, :2], f.blendshapes
                    closed_l = 1 - eye_open(P, 386, 374, 263, 362)   # subject's left eye
                    closed_r = 1 - eye_open(P, 159, 145, 33, 133)    # subject's right eye
                    geo_eye.append(closed_l - closed_r)
                    bs_eye.append(b["eyeBlinkLeft"] - b["eyeBlinkRight"])
                    mid = (P[13] + P[14]) / 2                        # lip centre
                    lift_l = (mid[1] - P[291, 1]) / f.interocular    # image y grows downward
                    lift_r = (mid[1] - P[61, 1]) / f.interocular
                    geo_smile.append(lift_l - lift_r)
                    bs_smile.append(b["mouthSmileLeft"] - b["mouthSmileRight"])
            i += 1
        tracker.close()
    n = len(geo_eye)
    r_eye = np.corrcoef(geo_eye, bs_eye)[0, 1]
    r_smile = np.corrcoef(geo_smile, bs_smile)[0, 1]
    print(f"frames: {n} from {len(clips)} clips")
    print(f"eye closedness  corr(geometry L-R, eyeBlinkLeft-Right)    = {r_eye:+.3f}")
    print(f"corner lift     corr(geometry L-R, mouthSmileLeft-Right)  = {r_smile:+.3f}")
    verdict = ("'...Left' = SUBJECT's left (ARKit convention)" if r_eye > 0 and r_smile > 0 else
               "'...Left' = IMAGE left (mirrored)" if r_eye < 0 and r_smile < 0 else "inconclusive")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
