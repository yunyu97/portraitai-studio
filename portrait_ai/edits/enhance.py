"""Local enhancements: eyes, teeth, background blur.

Each is deliberately conservative: real sclera is never pure white and real
teeth are never blue-white, so the edits move colour TOWARD neutral, not to it.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..perception.segment import Segmentation
from .masks import FaceMasks, feather


def _to_lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def _from_lab(lab):
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def enhance_eyes(rgb: np.ndarray, masks: FaceMasks, strength: float = 0.5,
                 eye_openness: float = 1.0) -> np.ndarray:
    """Clear the sclera (less red/yellow, slightly brighter) and add local contrast to the iris.

    Scaled down when the eyes are nearly closed (blink, squint), where the masks are unreliable.
    """
    s = strength * float(np.clip(eye_openness, 0, 1))
    if s <= 0.01:
        return rgb
    lab = _to_lab(rgb)
    io = masks.io
    scl = feather(masks.sclera(), 0.008 * io)[..., None] * s
    target_ab = np.array([128.0, 128.0])                       # neutral
    lab[..., 1:] = lab[..., 1:] * (1 - 0.6 * scl) + target_ab * 0.6 * scl
    lab[..., :1] = lab[..., :1] + scl * 0.08 * (255 - lab[..., :1])
    # iris: unsharp-mask the lightness for crisper detail, a touch brighter
    iris = feather(masks.iris(), 0.006 * io)[..., None] * s
    L = lab[..., :1]
    blur = cv2.GaussianBlur(L, (0, 0), max(1.0, 0.02 * io))[..., None]
    lab[..., :1] = L + iris * (0.8 * (L - blur) + 4.0)
    touched = (np.maximum(scl, iris)[..., 0] > 1e-3)[..., None]
    return np.where(touched, _from_lab(lab), rgb)


def whiten_teeth(rgb: np.ndarray, masks: FaceMasks, strength: float = 0.5) -> np.ndarray:
    """Reduce yellow (b*) and lift lightness slightly on visible teeth only."""
    m = masks.teeth(rgb)
    if m.sum() < 10 or strength <= 0:
        return rgb
    lab = _to_lab(rgb)
    t = (m * strength)[..., None]
    b = lab[..., 2:3]
    lab[..., 2:3] = b - t * 0.6 * np.maximum(b - 132.0, 0)        # pull yellow toward slight warm neutral
    lab[..., 1:2] = lab[..., 1:2] - t * 0.3 * np.maximum(lab[..., 1:2] - 130.0, 0)
    lab[..., :1] = lab[..., :1] + t * 0.10 * (245 - lab[..., :1])
    return np.where((t > 1e-3), _from_lab(lab), rgb)


def blur_background(rgb: np.ndarray, seg: Segmentation, strength: float = 0.6) -> np.ndarray:
    """Portrait-mode blur. Blurs only background pixels (normalised by the mask, so the
    subject's colours don't bleed into the background as a halo)."""
    if strength <= 0:
        return rgb
    H, W = rgb.shape[:2]
    person = feather(seg.person, max(1.0, 0.003 * max(H, W)))
    bg = 1.0 - person
    sigma = max(1.0, strength * 0.012 * np.hypot(H, W))
    img = rgb.astype(np.float32)
    num = cv2.GaussianBlur(img * bg[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(bg, (0, 0), sigma)[..., None]
    blurred = np.where(den > 1e-3, num / np.maximum(den, 1e-3), img)
    out = img * person[..., None] + blurred * bg[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)
