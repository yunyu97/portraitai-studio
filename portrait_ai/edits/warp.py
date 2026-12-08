"""Muscle-driven face deformation.

Expression edits are modelled as muscle contractions: a muscle pulls the skin
around its INSERTION toward its ORIGIN (the direction it can actually pull).
Each Action Unit below lists its insertion landmarks, pull direction and size.
The landmark displacements become a smooth dense field (thin-plate spline),
with every other landmark and the image border pinned in place, so nothing
moves except what the muscle would move. The smile (AU12) and cheek raise (AU6)
are instead one smooth field in mouth coordinates (smile_displacement): pinning
hundreds of nearby lip landmarks made those edits ripple and puff the lips.

Amounts are in 'contraction' units, calibrated so +1 moves the muscle's own anatomical
distance by roughly 1-2.5 SD of natural variation (measured by scripts/edit_eval.py); negative values relax a muscle, but never past
its resting state (you cannot relax a muscle that is not contracted).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from ..perception.face import FaceResult


@dataclass(frozen=True)
class Pull:
    """One muscle pull. Landmark ids are for the subject's right; left uses the mirror ids."""
    insertion: tuple[int, ...]          # landmarks the muscle moves, strongest first
    toward: int | str | tuple           # origin landmark, 'up'/'down'/'medial'/'lateral', or ((dir, w), ...)
    size: float                         # displacement at full contraction, interocular units
    radius: float                       # falloff radius around the insertion, interocular units
    weights: tuple[float, ...] = ()     # optional per-insertion weights


# Mirror table for the landmarks used below (subject right -> left)
_M = {61: 291, 227: 447, 40: 270, 39: 269, 37: 267, 185: 409, 146: 375, 91: 321, 169: 394, 215: 435,
      145: 374, 153: 380, 144: 373, 163: 390, 7: 249, 154: 381, 155: 382, 118: 347, 117: 346, 119: 348,
      50: 280, 101: 330, 70: 300, 46: 276, 63: 293, 53: 283, 107: 336, 66: 296, 55: 285, 65: 295, 105: 334,
      52: 282, 159: 386, 158: 385, 160: 387, 161: 388, 157: 384, 246: 466, 173: 398, 84: 314, 181: 405,
      83: 313, 201: 421, 208: 428, 129: 358, 98: 327, 36: 266, 205: 425, 123: 352}

AU_PULLS: dict[str, list[Pull]] = {
    # zygomaticus major: lip corner up and back toward the cheekbone
    "AU12": [Pull((61, 185, 146, 40, 91), 227, 0.20, 0.30, (1.0, 0.55, 0.5, 0.3, 0.25)),
             Pull((50, 205, 36), "up", 0.05, 0.25)],                     # cheek bunches up
    # orbicularis oculi (orbital): cheek and lower lid pushed up, lateral brow dips
    "AU6": [Pull((118, 117, 119, 50, 101), "up", 0.10, 0.20),
            Pull((145, 153, 144, 163, 7, 154), "up", 0.04, 0.06),
            Pull((70, 46), "down", 0.02, 0.10)],
    # frontalis: inner (AU1) and outer (AU2) brow raise
    "AU1": [Pull((107, 55, 66, 65), "up", 0.16, 0.18)],
    "AU2": [Pull((70, 46, 63, 53, 105), "up", 0.16, 0.18)],
    # corrugator + procerus: brows down and together
    "AU4": [Pull((107, 55, 66, 65, 105, 52), "down", 0.15, 0.16),
            Pull((107, 55), "medial", 0.11, 0.12)],
    # levator palpebrae: upper lid up (lower lid stays)
    "AU5": [Pull((159, 158, 160, 161, 157, 246, 173), "up", 0.11, 0.05)],
    # levator labii superioris: upper lip up beside the philtrum
    "AU10": [Pull((40, 39, 37), "up", 0.05, 0.12)],
    # depressor anguli oris: lip corner mostly DOWN, a little out (a sideways pull reads as AU20)
    "AU15": [Pull((61, 146, 91), (("down", 0.85), ("lateral", 0.45)), 0.12, 0.22, (1.0, 0.5, 0.35))],
    # mentalis: chin up, lower lip pushed up
    "AU17": [Pull((83, 201, 208, 84, 181), "up", 0.05, 0.15)],
    # risorius: lip corner straight sideways
    "AU20": [Pull((61, 146, 185), 215, 0.10, 0.22, (1.0, 0.4, 0.4))],
}


def face_axes(face: FaceResult):
    P = face.landmarks[:, :2]
    x = P[473] - P[468]
    x /= np.linalg.norm(x)              # subject right -> left (image left -> right)
    up = P[10] - P[152]
    up /= np.linalg.norm(up)
    return x, up


def au_displacements(face: FaceResult, amounts: dict[str, float]) -> np.ndarray:
    """(478, 2) pixel displacement of every landmark for the requested AU contractions."""
    P = face.landmarks[:, :2]
    io = face.interocular
    xa, up = face_axes(face)
    D = np.zeros_like(P)
    # AU1+AU4 together (sadness, fear) make the oblique brow: inner corners RAISED and drawn
    # together. AU4's downward pull is then suppressed in proportion; its medial pull stays.
    au1, au4 = amounts.get("AU1", 0.0), amounts.get("AU4", 0.0)
    au4_down_scale = 1.0 - min(1.0, au1 / au4) if (au1 > 0 and au4 > 0) else 1.0
    for code, amt in amounts.items():
        if abs(amt) < 1e-4 or code not in AU_PULLS:
            continue
        for pull in AU_PULLS[code]:
            if code == "AU4" and pull.toward == "down":
                amt_p = amt * au4_down_scale
            else:
                amt_p = amt
            for side, lateral in (("R", -xa), ("L", xa)):
                ids = pull.insertion if side == "R" else tuple(_M.get(i, i) for i in pull.insertion)
                w = pull.weights or (1.0,) * len(ids)
                Dp = np.zeros_like(P)
                for i, wi in zip(ids, w):
                    named = {"up": up, "down": -up, "lateral": lateral, "medial": -lateral}
                    if isinstance(pull.toward, str):
                        d = named[pull.toward]
                    elif isinstance(pull.toward, tuple):
                        d = sum(named[k] * wk for k, wk in pull.toward)
                        d = d / (np.linalg.norm(d) + 1e-6)
                    else:
                        o = pull.toward if side == "R" else _M.get(pull.toward, pull.toward)
                        d = P[o] - P[i]
                        d = d / (np.linalg.norm(d) + 1e-6)
                    # spread the pull to nearby landmarks with a smooth falloff
                    dist = np.linalg.norm(P - P[i], axis=1) / io
                    fall = np.exp(-(dist / pull.radius) ** 2)
                    Dp += wi * fall[:, None] * d[None, :]
                # overlapping falloffs add up: rescale so the peak equals the pull size
                peak = np.linalg.norm(Dp, axis=1).max()
                if peak > 0:
                    D += Dp * (amt_p * pull.size * io / peak)
    return D


def slim_displacements(face: FaceResult, amount: float) -> np.ndarray:
    """Narrow the lower face along the jaw (masseter / jaw-angle area), chin kept in place."""
    P = face.landmarks[:, :2]
    io = face.interocular
    xa, _ = face_axes(face)
    mid = (P[168] + P[152]) / 2
    D = np.zeros_like(P)
    jaw = {93: 0.3, 132: 0.6, 58: 0.9, 172: 1.0, 136: 1.0, 150: 0.8, 149: 0.55, 176: 0.3, 148: 0.15,
           323: 0.3, 361: 0.6, 288: 0.9, 397: 1.0, 365: 1.0, 379: 0.8, 378: 0.55, 400: 0.3, 377: 0.15}
    for i, w in jaw.items():
        side = np.sign(np.dot(P[i] - mid, xa))
        D[i] = -side * xa * amount * 0.07 * io * w
    # carry part of the motion to the cheek just inside the jaw line
    for i in np.where(np.abs(D).sum(1) > 0)[0]:
        dist = np.linalg.norm(P - P[i], axis=1) / io
        near = (dist < 0.25) & (np.abs(D).sum(1) == 0)
        D[near] += D[i] * np.exp(-(dist[near] / 0.15) ** 2)[:, None] * 0.5
    return D


def warp_image(rgb: np.ndarray, face: FaceResult, D: np.ndarray, grid_step: int = 4) -> np.ndarray:
    """Apply landmark displacements D (478, 2) as a smooth dense warp."""
    if np.abs(D).max() < 0.25:
        return rgb.copy()
    H, W = rgb.shape[:2]
    P = face.landmarks[:, :2].astype(np.float64)
    io = face.interocular
    # region of influence: face box + margin; its border is pinned (zero motion)
    pad = 0.5 * io
    x0, y0 = np.maximum(P.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(P.max(0) + pad, [W - 1, H - 1]).astype(int)
    bx = np.linspace(x0, x1, 12)
    by = np.linspace(y0, y1, 12)
    border = np.array([[x, y0] for x in bx] + [[x, y1] for x in bx] + [[x0, y] for y in by] + [[x1, y] for y in by])
    dst = np.vstack([P + D, border])                        # where points END UP
    disp = np.vstack([-D, np.zeros_like(border)])          # backward map: output -> source
    rbf = RBFInterpolator(dst, disp, kernel="thin_plate_spline", smoothing=1.0)
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1, grid_step), np.arange(y0, y1 + 1, grid_step))
    field = rbf(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape + (2,)).astype(np.float32)
    rw, rh = x1 - x0 + 1, y1 - y0 + 1
    fx = cv2.resize(field[..., 0], (rw, rh), interpolation=cv2.INTER_CUBIC)
    fy = cv2.resize(field[..., 1], (rw, rh), interpolation=cv2.INTER_CUBIC)
    # fade the field to exactly zero at the region border
    wy = np.minimum(np.arange(rh), np.arange(rh)[::-1]) / max(1, 0.15 * rh)
    wx = np.minimum(np.arange(rw), np.arange(rw)[::-1]) / max(1, 0.15 * rw)
    fade = np.clip(np.minimum.outer(wy, wx), 0, 1).astype(np.float32)
    mx, my = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
    roi = cv2.remap(rgb, mx + fx * fade, my + fy * fade, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    out = rgb.copy()
    out[y0:y1 + 1, x0:x1 + 1] = roi
    return out


def capped_amounts(requested: dict[str, float], current: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Clamp requests so a muscle is never relaxed below rest or pushed past full contraction."""
    out = {}
    for code, amt in requested.items():
        level = float(np.mean(current.get(code, (0.0, 0.0))))
        out[code] = float(np.clip(amt, -level, 1.0 - level))
    return out


# ------------------------------------------------------------------ smile (AU12 + AU6) as one smooth field
SMILE_AUS = ("AU12", "AU6")


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def smile_displacement(face: FaceResult, au12: float, au6: float, X: np.ndarray, Y: np.ndarray):
    """Forward displacement (dx, dy) at pixel positions X, Y for a smile.

    A smile is modelled as one smooth field in mouth coordinates rather than as separate landmark
    pulls: every point at the same horizontal position moves together (upper and lower lip alike, so
    lip thickness is kept), the movement is zero at the mouth's centre and grows toward the corners,
    which go up and a little outward (zygomaticus major, AU12), fading smoothly toward the nose and
    the chin. The cheek raise (AU6) lifts the cheeks but is held at zero in a band around the eyes,
    so eyelids and glasses frames do not move."""
    P = face.landmarks[:, :2].astype(np.float64)
    io = face.interocular
    c = (P[61] + P[291]) / 2
    ex = P[291] - P[61]
    hw = np.linalg.norm(ex) / 2
    ex = ex / (2 * hw + 1e-9)
    up = P[10] - P[152]
    up = up - np.dot(up, ex) * ex
    up = up / (np.linalg.norm(up) + 1e-9)
    rx, ry = X - c[0], Y - c[1]
    u = (rx * ex[0] + ry * ex[1]) / hw                       # -1 .. 1 between the corners
    v = (rx * up[0] + ry * up[1]) / io                       # + above the mouth line
    a = np.abs(u)
    s = np.where(a <= 1, a ** 1.5, np.exp(-((a - 1) / 0.55) ** 2))
    g = (1 - _smoothstep((v - 0.30) / 0.35)) * (1 - _smoothstep((-v - 0.40) / 0.40))
    lift, widen = au12 * 0.13 * io, au12 * 0.045 * io
    w = s * g
    side = np.sign(u)
    dx = w * (lift * up[0] + widen * side * ex[0])
    dy = w * (lift * up[1] + widen * side * ex[1])
    if abs(au6) > 1e-4:
        for e in (P[468], P[473]):                            # iris centres
            k = e - 0.85 * io * up                            # mid-cheek, below the eye
            d2 = ((X - k[0]) ** 2 + (Y - k[1]) ** 2) / (0.45 * io) ** 2
            ve = ((X - e[0]) * up[0] + (Y - e[1]) * up[1]) / io
            keep_eye = _smoothstep((-ve - 0.45) / 0.30)       # 0 within 0.45 io below the eye centre
            off_mid = _smoothstep((a - 0.6) / 0.5)           # not the lips' centre or the nose
            cw = np.exp(-d2) * keep_eye * off_mid * au6 * 0.075 * io
            dx += cw * up[0]
            dy += cw * up[1]
    return dx, dy


def smile_warp(rgb: np.ndarray, face: FaceResult, au12: float, au6: float = 0.0) -> np.ndarray:
    """Apply a smile (or, with negative amounts, relax one) as a smooth backward warp."""
    if abs(au12) < 1e-4 and abs(au6) < 1e-4:
        return rgb.copy()
    H, W = rgb.shape[:2]
    P = face.landmarks[:, :2]
    io = face.interocular
    x0, y0 = np.maximum(P.min(0) - 0.3 * io, 0).astype(int)
    x1, y1 = np.minimum(P.max(0) + 0.3 * io, [W - 1, H - 1]).astype(int)
    X, Y = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
    # backward map: find the source of each output pixel (two fixed-point steps of p = q + d(q))
    sx, sy = X.copy(), Y.copy()
    for _ in range(2):
        dx, dy = smile_displacement(face, au12, au6, sx, sy)
        sx, sy = (X - dx).astype(np.float32), (Y - dy).astype(np.float32)
    roi = cv2.remap(rgb, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    out = rgb.copy()
    out[y0:y1 + 1, x0:x1 + 1] = roi
    return out


def apply_expression(rgb: np.ndarray, face: FaceResult, amounts: dict[str, float],
                     extra: np.ndarray | None = None) -> np.ndarray:
    """All expression edits: smile and cheek raise as one smooth field, other muscles as landmark pulls
    (plus `extra` landmark displacements, e.g. jaw slimming)."""
    other = {k: v for k, v in amounts.items() if k not in SMILE_AUS}
    D = au_displacements(face, other)
    if extra is not None:
        D = D + extra
    out = warp_image(rgb, face, D)
    return smile_warp(out, face, amounts.get("AU12", 0.0), amounts.get("AU6", 0.0))
