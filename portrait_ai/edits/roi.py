"""Run edits on a crop around the face instead of the whole frame (3-5x faster on 720p+).

Every edit is local to the face (the warp field fades to zero within 0.5 interocular
distances of the landmarks), so editing a crop with a larger margin and pasting it
back gives the same result as editing the full frame.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..perception.face import FaceResult
from ..perception.segment import Segmentation


def face_box(face: FaceResult, shape, pad_io: float = 0.9) -> tuple[int, int, int, int]:
    H, W = shape[:2]
    P = face.landmarks[:, :2]
    pad = pad_io * face.interocular
    x0, y0 = np.maximum(np.floor(P.min(0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(P.max(0) + pad), [W, H]).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def crop_face(rgb: np.ndarray, face: FaceResult, seg: Segmentation | None = None, pad_io: float = 0.9):
    """Return (crop, face_in_crop, seg_in_crop, box)."""
    x0, y0, x1, y1 = face_box(face, rgb.shape, pad_io)
    lm = face.landmarks.copy()
    lm[:, 0] -= x0
    lm[:, 1] -= y0
    fc = replace(face, landmarks=lm, image_size=(x1 - x0, y1 - y0))
    sc = None
    if seg is not None:
        sc = Segmentation(seg.labels[y0:y1, x0:x1], {k: v[y0:y1, x0:x1] for k, v in seg.confidence.items()})
    return rgb[y0:y1, x0:x1].copy(), fc, sc, (x0, y0, x1, y1)


def paste(rgb: np.ndarray, crop: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    out = rgb.copy()
    out[y0:y1, x0:x1] = crop
    return out
