"""Region masks for editing, built from the face mesh and segmentation.

All masks are float32 (H, W) in 0..1, feathered so edits blend in.

Besides the usual regions (skin, eyes, lips, teeth) this builds WRINKLE ZONES:
where each muscle folds the skin when it contracts. The retouch step uses them
to keep the lines that belong to the current expression (removing crow's feet
from a Duchenne smile makes it read as fake).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..perception.face import FaceResult
from ..perception.segment import Segmentation

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
BROW_R = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
BROW_L = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
NOSTRIL_R = [98, 97, 2, 326, 327]  # nose base; nostrils are excluded as a band along it
IRIS_R, IRIS_L = (468, 469), (473, 474)  # centre, a point on the iris edge

FOREHEAD = [70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300, 284, 332, 297, 338, 10, 109, 67, 103, 54]
GLABELLA = [107, 9, 336, 285, 8, 55]


def _poly(shape, pts, value=1.0):
    m = np.zeros(shape[:2], np.float32)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], value, cv2.LINE_AA)
    return m


def _line(shape, pts, width):
    m = np.zeros(shape[:2], np.float32)
    cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 1.0, max(1, int(width)), cv2.LINE_AA)
    return m


def _ellipse(shape, center, axes, angle_deg):
    m = np.zeros(shape[:2], np.float32)
    cv2.ellipse(m, (int(center[0]), int(center[1])), (max(1, int(axes[0])), max(1, int(axes[1]))),
                angle_deg, 0, 360, 1.0, -1, cv2.LINE_AA)
    return m


def feather(m: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.3:
        return m
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(m, (k, k), sigma)


class FaceMasks:
    """Lazily built masks for one face in one image."""

    def __init__(self, shape: tuple, face: FaceResult, seg: Segmentation | None = None):
        self.shape = shape
        self.face = face
        self.P = face.landmarks[:, :2]
        self.io = face.interocular
        self.seg = seg
        self._cache: dict[str, np.ndarray] = {}
        # face frame: 'right' = subject's right->left (image left->right), 'up' = chin->forehead
        self.x_axis = self.P[473] - self.P[468]
        self.x_axis /= np.linalg.norm(self.x_axis)
        up = self.P[10] - self.P[152]
        self.up = up / np.linalg.norm(up)
        self.angle = float(np.degrees(np.arctan2(self.x_axis[1], self.x_axis[0])))

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # ---- basic regions --------------------------------------------------------------
    def face_oval(self):
        return self._get("oval", lambda: feather(_poly(self.shape, self.P[FACE_OVAL]), 0.04 * self.io))

    def eyes(self, dilate=0.0):
        def make():
            m = _poly(self.shape, self.P[EYE_R]) + _poly(self.shape, self.P[EYE_L])
            if dilate:
                k = max(1, int(dilate * self.io))
                m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
            return np.clip(m, 0, 1)
        return self._get(f"eyes{dilate}", make)

    def iris(self):
        def make():
            m = np.zeros(self.shape[:2], np.float32)
            for c, e in (IRIS_R, IRIS_L):
                r = np.linalg.norm(self.P[c] - self.P[e])
                cv2.circle(m, tuple(np.round(self.P[c]).astype(int)), max(1, int(r)), 1.0, -1, cv2.LINE_AA)
            return m * self.eyes()          # only the visible part, inside the lids
        return self._get("iris", make)

    def sclera(self):
        return self._get("sclera", lambda: np.clip(self.eyes() - cv2.dilate(self.iris(), None), 0, 1))

    def brows(self):
        return self._get("brows", lambda: feather(
            _poly(self.shape, self.P[BROW_R]) + _poly(self.shape, self.P[BROW_L]), 0.02 * self.io))

    def lips(self):
        return self._get("lips", lambda: feather(
            np.clip(_poly(self.shape, self.P[LIPS_OUTER]) - _poly(self.shape, self.P[LIPS_INNER]), 0, 1),
            0.01 * self.io))

    def mouth_inside(self):
        return self._get("mouth_in", lambda: _poly(self.shape, self.P[LIPS_INNER]))

    def teeth(self, rgb: np.ndarray):
        """Bright, low-saturation pixels inside the mouth opening."""
        def make():
            inside = self.mouth_inside()
            if inside.sum() < 20:
                return inside * 0
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
            sel = inside > 0.5
            thr = np.percentile(L[sel], 40)
            m = ((L > thr) & (np.hypot(a, b) < 30)).astype(np.float32) * inside
            return feather(m, 0.01 * self.io)
        return self._get("teeth", make)

    def skin(self):
        """Face skin excluding eyes, brows, lips, mouth and nostrils; from segmentation when available."""
        def make():
            m = self.face_oval()
            if self.seg is not None:
                m = m * np.clip(self.seg.confidence["face_skin"] * 1.3, 0, 1)
            excl = np.clip(self.eyes(dilate=0.05) + _poly(self.shape, self.P[BROW_R]) + _poly(self.shape, self.P[BROW_L])
                           + _poly(self.shape, self.P[LIPS_OUTER]) + _line(self.shape, self.P[NOSTRIL_R], 0.09 * self.io), 0, 1)
            excl = feather(excl, 0.02 * self.io)
            return np.clip(m * (1 - excl), 0, 1)
        return self._get("skin", make)

    # ---- wrinkle zones: where each muscle folds the skin ----------------------------
    def wrinkle_zones(self) -> dict[str, np.ndarray]:
        """AU code -> soft mask of the skin lines that AU produces."""
        def make():
            s, P, io = self.shape, self.P, self.io
            out_r, out_l = -self.x_axis, self.x_axis
            z = {}
            # AU6 / AU7: crow's feet lateral to the eye corners + the lower-lid bulge
            cf = sum(_ellipse(s, P[c] + o * 0.22 * io, (0.2 * io, 0.17 * io), self.angle)
                     for c, o in ((33, out_r), (263, out_l)))
            under = sum(_ellipse(s, P[c] - self.up * 0.13 * io, (0.2 * io, 0.07 * io), self.angle) for c in (145, 374))
            z["AU6"] = np.clip(cf + under, 0, 1)
            z["AU7"] = np.clip(cf * 0.6 + under, 0, 1)
            # AU1 / AU2: horizontal forehead lines (frontalis)
            z["AU1"] = z["AU2"] = _poly(s, P[FOREHEAD])
            # AU4: vertical lines between the brows (corrugator, procerus)
            z["AU4"] = _poly(s, P[GLABELLA])
            # AU9: 'bunny lines' on the nose bridge
            z["AU9"] = _ellipse(s, P[6], (0.28 * io, 0.13 * io), self.angle)
            # AU10 / AU12: nasolabial folds (and smile cheek bunching for AU12)
            nl = _line(s, P[[129, 203, 206, 216, 57]], 0.14 * io) + _line(s, P[[358, 423, 426, 436, 287]], 0.14 * io)
            z["AU10"] = np.clip(nl, 0, 1)
            z["AU12"] = np.clip(nl, 0, 1)
            # AU14: dimples beside the lip corners
            z["AU14"] = sum(_ellipse(s, P[c] + o * 0.12 * io, (0.08 * io, 0.1 * io), self.angle)
                            for c, o in ((61, out_r), (291, out_l)))
            # AU15: marionette lines below the corners
            z["AU15"] = np.clip(_line(s, P[[57, 43, 202]], 0.1 * io) + _line(s, P[[287, 273, 422]], 0.1 * io), 0, 1)
            # AU17: chin dimpling (mentalis)
            z["AU17"] = _ellipse(s, (P[200] + P[199]) / 2, (0.3 * io, 0.17 * io), self.angle)
            return {k: feather(v, 0.05 * io) for k, v in z.items()}
        return self._get("wrinkles", make)

    def expression_keep(self, aus: dict[str, tuple[float, float]], strength: float = 0.85) -> np.ndarray:
        """How much to protect each pixel from smoothing: active AU -> its wrinkle zone kept."""
        keep = np.zeros(self.shape[:2], np.float32)
        for code, zone in self.wrinkle_zones().items():
            level = float(np.mean(aus.get(code, (0.0, 0.0))))
            w = float(np.clip((level - 0.1) / 0.3, 0, 1)) * strength   # grade A and up starts protecting
            if w > 0:
                keep = np.maximum(keep, zone * w)
        return keep
