"""Anatomical measurements from the 3D face mesh, with head pose removed.

Blendshapes describe surface shape; these features measure the distances
each muscle changes, e.g. the corrugator (AU4) pulls the inner brows
TOGETHER, which the orbicularis oculi (AU6) does not. All distances are in
interocular units, so they do not depend on image size or face distance.
"""
from __future__ import annotations

import numpy as np

from ..perception.face import FaceResult


def canonical_landmarks(face: FaceResult) -> np.ndarray:
    """(478, 3) landmarks rotated into the face's own frame and scaled by interocular distance.

    x: subject's right -> left (image left -> right), y: up, z: toward camera.
    """
    P = face.landmarks.astype(np.float64).copy()
    P[:, 1] *= -1                                   # image y-down -> y-up
    P[:, 2] *= -1                                   # MediaPipe z (smaller = closer) -> toward camera
    P -= P[168]                                     # origin at the nasion (bridge of the nose)
    R = face.transform[:3, :3].astype(np.float64)
    R /= np.cbrt(abs(np.linalg.det(R))) or 1.0      # strip any scale
    P = P @ R                                       # camera -> face frame (row vectors)
    io = np.linalg.norm(P[468] - P[473]) or 1.0
    return P / io


def _d(P, a, b):
    return float(np.linalg.norm(P[a] - P[b]))


def _side_features(P: np.ndarray, s: str) -> dict[str, float]:
    # landmark ids for subject's right (R) and left (L)
    ids = {
        "R": dict(brow_in=107, brow_mid=105, brow_out=70, eye_in=133, eye_out=33, lid_up=159, lid_lo=145,
                  cheek=118, corner=61, ala=64, lip_up=37, lip_lo=84, nasolabial=206),
        "L": dict(brow_in=336, brow_mid=334, brow_out=300, eye_in=362, eye_out=263, lid_up=386, lid_lo=374,
                  cheek=347, corner=291, ala=294, lip_up=267, lip_lo=314, nasolabial=426),
    }[s]
    i = ids
    eye_mid_y = (P[i["eye_in"], 1] + P[i["eye_out"], 1]) / 2
    eye_w = _d(P, i["eye_in"], i["eye_out"])
    lip_c = (P[13] + P[14]) / 2
    return {
        f"brow_in_h_{s}": P[i["brow_in"], 1] - P[i["eye_in"], 1],       # AU1 up / AU4 down
        f"brow_mid_h_{s}": P[i["brow_mid"], 1] - eye_mid_y,
        f"brow_out_h_{s}": P[i["brow_out"], 1] - P[i["eye_out"], 1],     # AU2
        f"eye_open_{s}": _d(P, i["lid_up"], i["lid_lo"]) / eye_w,         # AU5 up / AU7, AU43, AU45 down
        f"upper_lid_h_{s}": P[i["lid_up"], 1] - eye_mid_y,               # AU5
        f"lower_lid_h_{s}": P[i["lid_lo"], 1] - eye_mid_y,               # AU6/AU7 push it up
        f"cheek_h_{s}": P[i["cheek"], 1] - eye_mid_y,                    # AU6 lifts cheek
        f"corner_lift_{s}": P[i["corner"], 1] - lip_c[1],                # AU12 up / AU15 down
        f"corner_out_{s}": abs(P[i["corner"], 0] - lip_c[0]),            # AU12/AU20 out, AU18/22 in
        f"corner_depth_{s}": P[i["corner"], 2] - lip_c[2],               # AU14 dimpler pulls in
        f"ala_h_{s}": P[i["ala"], 1] - P[2, 1],                          # AU9 nostril lift
        f"upper_lip_h_{s}": P[i["lip_up"], 1] - P[2, 1],                 # AU10
        f"lower_lip_h_{s}": P[i["lip_lo"], 1] - P[152, 1],               # AU16 / AU17
        f"fold_{s}": _d(P, i["nasolabial"], i["corner"]),                # nasolabial fold length
    }


def geometric_features(face: FaceResult) -> dict[str, float]:
    P = canonical_landmarks(face)
    f = {**_side_features(P, "R"), **_side_features(P, "L")}
    f.update({
        "brow_gap": _d(P, 107, 336),                 # AU4 corrugator narrows it
        "glabella_h": P[9, 1] - P[168, 1],           # procerus pulls it down
        "nose_len": _d(P, 168, 2),                   # AU9 shortens
        "mouth_open": _d(P, 13, 14),                 # AU25
        "jaw_drop": _d(P, 168, 152),                 # AU26/27
        "mouth_w": _d(P, 61, 291),
        "upper_lip_thick": _d(P, 0, 13),             # AU28 / AU24 thin the lips
        "lower_lip_thick": _d(P, 14, 17),
        "chin_h": _d(P, 17, 152),                    # AU17 compresses
        "lip_protrude": P[0, 2] - P[2, 2],           # AU18/22 push the lips forward
    })
    return {k: float(v) for k, v in f.items()}


FEATURE_NAMES: list[str] = []  # filled lazily by feature_vector()


def feature_vector(face: FaceResult) -> np.ndarray:
    """52 blendshapes (sorted by name) followed by the geometric features."""
    global FEATURE_NAMES
    g = geometric_features(face)
    bs_names = sorted(n for n in face.blendshapes if n != "_neutral")
    if not FEATURE_NAMES:
        FEATURE_NAMES = [f"bs:{n}" for n in bs_names] + [f"geo:{k}" for k in g]
    return np.array([face.blendshapes[n] for n in bs_names] + list(g.values()), np.float32)
