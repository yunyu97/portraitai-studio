"""Anatomy-aware skin retouching.

Three-band frequency separation on skin only:
  fine band  (pores, skin grain)            -> always kept: this is what avoids 'plastic' skin
  mid band   (blemishes, blotches, fine lines) -> reduced by `strength`
  low band   (tone, shading)                -> gently evened with an edge-preserving filter
Inside the wrinkle zones of ACTIVE muscles (masks.expression_keep) the mid band is
kept, so the lines that make an expression genuine (crow's feet in a Duchenne
smile, forehead lines in surprise) survive the retouch.

Small spots are found as local anomalies in the mid band and filled from their
surroundings, keeping the fine texture on top. By default only RED spots (acne,
irritation: temporary) are removed; dark spots (moles, freckles, beauty marks)
are part of a person's identity and are only removed when asked
(remove_dark_spots=True).
"""
from __future__ import annotations

import cv2
import numpy as np

from .masks import FaceMasks, feather


def _blur(x, sigma):
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(x, (k, k), sigma)


def find_blemishes(rgb: np.ndarray, masks: FaceMasks, sensitivity: float = 1.0,
                   include_dark: bool = False) -> np.ndarray:
    """Mask of small red spots on the skin; with include_dark also small dark spots (moles, freckles)."""
    io = masks.io
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a = lab[..., 0], lab[..., 1]
    r = max(1.5, 0.035 * io)                         # typical blemish radius
    dL = _blur(L, 3 * r) - _blur(L, r * 0.6)         # positive where locally darker
    da = _blur(a, r * 0.6) - _blur(a, 3 * r)         # positive where locally redder
    skin = masks.skin() > 0.6
    nd, na = dL[skin].std() + 1e-3, da[skin].std() + 1e-3
    score = np.maximum(dL / nd, da / na) if include_dark else da / na
    cand = ((score > 3.2 / sensitivity) & skin).astype(np.uint8)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    out = np.zeros(cand.shape, np.uint8)
    max_area = np.pi * (2.2 * r) ** 2
    for i in range(1, n):
        if 2 <= stats[i, cv2.CC_STAT_AREA] <= max_area:
            out[lab_cc == i] = 1
    k = max(1, int(r * 0.6))
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


def retouch(rgb: np.ndarray, masks: FaceMasks, aus: dict | None = None, strength: float = 0.6,
            blemishes: bool = True, remove_dark_spots: bool = False,
            keep_expression: float = 0.85) -> tuple[np.ndarray, dict]:
    """Return (retouched RGB uint8, info)."""
    io = masks.io
    img = rgb.astype(np.float32)
    info = {}

    # 1. spot removal: inpaint spots on the smooth layer, keep fine grain on top
    if blemishes:
        spots = find_blemishes(rgb, masks, include_dark=remove_dark_spots)
        info["blemishes"] = int(cv2.connectedComponents(spots)[0] - 1)
        if spots.any():
            fine = img - _blur(img, max(1.0, 0.012 * io))
            base = np.clip(img - fine, 0, 255).astype(np.uint8)
            filled = cv2.inpaint(base, spots, max(3, int(0.05 * io)), cv2.INPAINT_TELEA).astype(np.float32)
            sm = feather(spots.astype(np.float32), 1.0)[..., None]
            img = img * (1 - sm) + (filled + fine * 0.7) * sm

    # 2. three-band separation
    s_fine = max(1.0, 0.012 * io)       # ~pore scale
    s_mid = max(3.0, 0.09 * io)         # blemish / fine-line scale
    g1, g2 = _blur(img, s_fine), _blur(img, s_mid)
    fine, mid, low = img - g1, g1 - g2, g2
    # even the tone a little, without crossing strong edges (nose, jaw shadows)
    d = max(5, int(0.12 * io) | 1)
    if hasattr(cv2, "ximgproc"):     # guided filter: edge-preserving like bilateral, but O(N)
        low_s = cv2.ximgproc.guidedFilter(low, low, d // 2, 12.0 ** 2)
    else:
        low_s = cv2.bilateralFilter(low, d, 12, d / 2)

    keep = masks.expression_keep(aus or {}, keep_expression) if aus else np.zeros(img.shape[:2], np.float32)
    skin = masks.skin()
    a = (strength * skin * (1 - keep))[..., None]
    out = low * (1 - a * 0.5) + low_s * (a * 0.5) + mid * (1 - 0.85 * a) + fine
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = np.where((a > 1e-3) | (img.astype(np.uint8) != rgb), out, rgb)   # untouched pixels stay byte-identical

    info["texture_kept"] = texture_ratio(rgb, out, skin)
    return out, info


def texture_ratio(before: np.ndarray, after: np.ndarray, region: np.ndarray) -> float:
    """Fine-detail energy after / before inside `region` (1 = untouched, <0.5 looks plastic)."""
    m = region > 0.6
    if m.sum() < 50:
        return 1.0
    def hf(x):
        g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.Laplacian(g, cv2.CV_32F)[m].var()
    return float(hf(after) / (hf(before) + 1e-6))
