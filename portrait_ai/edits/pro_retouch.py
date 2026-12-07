"""Learned professional retouch (Phase 4), applied to any photo.

The U-Net was trained on FFHQR (faces aligned FFHQ-style at 512 px), so at runtime:
  1. the face is aligned the same way (eye/mouth landmarks -> 512x512 crop)
  2. the ONNX model predicts the retoucher's change in that aligned space
  3. the CHANGE (not the image) is warped back onto the original photo, so nothing
     outside the face moves and the photo keeps its full resolution elsewhere
  4. it is applied on skin, scaled by strength, and - the anatomy part - damped in the
     wrinkle zones of active muscles, like the rule-based retouch

Model licence: trained on FFHQR (CC BY-NC-SA 4.0) -> non-commercial use.
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import paths
from .masks import FaceMasks, feather

MODEL = paths.MODELS / "retouch_unet.onnx"
_session = None


def available() -> bool:
    return MODEL.exists()


def _sess():
    global _session
    if _session is None:
        import onnxruntime as ort
        _session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    return _session


def _align_matrix(landmarks: np.ndarray, size: int = 512) -> np.ndarray:
    """2x3 affine from image to the FFHQ-aligned crop (same construction as the teacher's alignment)."""
    from ..perception.landmark_groups import _LEFT_EYE, _LIPS, _RIGHT_EYE
    lm = landmarks[:, :2].astype(np.float64)
    eye_l, eye_r = lm[_RIGHT_EYE].mean(0), lm[_LEFT_EYE].mean(0)
    lips = lm[_LIPS]
    mouth = (lips[lips[:, 0].argmin()] + lips[lips[:, 0].argmax()]) / 2
    eye_avg, eye_to_eye = (eye_l + eye_r) / 2, eye_r - eye_l
    eye_to_mouth = mouth - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    src = np.float32([c - x - y, c - x + y, c + x + y])
    dst = np.float32([[0, 0], [0, size], [size, size]])
    return cv2.getAffineTransform(src, dst)


def pro_retouch(rgb: np.ndarray, masks: FaceMasks, aus: dict | None = None, strength: float = 1.0,
                keep_expression: float = 0.85) -> tuple[np.ndarray, dict]:
    if not available() or strength <= 0:
        return rgb, {"applied": False}
    H, W = rgb.shape[:2]
    M = _align_matrix(masks.face.landmarks)
    aligned = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_AREA if np.linalg.det(M[:, :2]) < 1 else cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT)
    x = aligned.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    y = _sess().run(None, {"image": x})[0][0].transpose(1, 2, 0)
    change = (y - x[0].transpose(1, 2, 0)) * 255.0                       # retoucher's change, aligned space
    Minv = cv2.invertAffineTransform(M)
    change_img = cv2.warpAffine(change, Minv, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    inside = cv2.warpAffine(np.ones((512, 512), np.float32), Minv, (W, H), flags=cv2.INTER_LINEAR)
    region = feather(masks.skin(), 0.02 * masks.io) * inside
    if aus and keep_expression > 0:
        region = region * (1 - masks.expression_keep(aus, keep_expression))
    out = rgb.astype(np.float32) + change_img * (strength * region)[..., None]
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    out = np.where((region > 1e-3)[..., None], out, rgb)
    return out, {"applied": True, "mean_change": round(float(np.abs(change_img)[region > 0.5].mean()) if (region > 0.5).any() else 0.0, 2)}
