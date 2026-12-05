"""Debug overlays: muscle activation heatmap, skeleton, segmentation tint, info panel."""
from __future__ import annotations

import cv2
import numpy as np

from ..anatomy import MUSCLES, muscle_strands
from ..perception.face import FaceResult
from ..perception.pose import POSE_BONES, PoseResult
from ..perception.segment import CLASS_COLORS, Segmentation

PANEL_W = 380


def _heat_color(a: float) -> tuple[int, int, int]:
    """Activation 0..1 -> BGR, cool yellow to hot red."""
    a = float(np.clip(a, 0, 1))
    return (int(40 * (1 - a)), int(230 * (1 - a) + 30 * a), 255)


def _chaikin(pts: np.ndarray, closed: bool, iters: int = 2) -> np.ndarray:
    """Smooth a landmark chain so muscles look like curves rather than zig-zags."""
    for _ in range(iters):
        p = np.vstack([pts, pts[:1]]) if closed else pts
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2), np.float32)
        mid[0::2], mid[1::2] = q, r
        pts = mid if closed else np.vstack([p[:1], mid, p[-1:]])
    return pts


def draw_muscles(img: np.ndarray, face: FaceResult, activations: dict, min_show: float = 0.15,
                 full: float = 0.7) -> np.ndarray:
    """Paint each muscle along its origin->insertion path, coloured by activation."""
    H, W = img.shape[:2]
    io = face.interocular
    # Work only inside the face's bounding box (plus margin): much faster on video.
    pad = int(0.6 * io)
    (fx0, fy0), (fx1, fy1) = face.landmarks[:, :2].min(0), face.landmarks[:, :2].max(0)
    x0, y0 = max(0, int(fx0) - pad), max(0, int(fy0) - pad)
    x1, y1 = min(W, int(fx1) + pad), min(H, int(fy1) + pad)
    if x1 <= x0 or y1 <= y0:
        return img
    roi = img[y0:y1, x0:x1]
    h, w = roi.shape[:2]
    offset = np.array([x0, y0], np.float32)
    color = np.zeros_like(roi, dtype=np.float32)
    alpha = np.zeros((h, w), np.float32)
    for key, m in MUSCLES.items():
        for side, chain in muscle_strands(m):
            a = activations[key][side]
            pts = _chaikin(face.landmarks[list(chain), :2] - offset, m.closed)
            thick = max(2, int(m.width * io))
            layer = np.zeros((h, w), np.uint8)
            cv2.polylines(layer, [pts.astype(np.int32)], m.closed, 255, thick, cv2.LINE_AA)
            # faint outline so inactive muscles are still visible as anatomy
            # grey below FACS grade A (~0.15); yellow -> red up to grade D (~0.7)
            show = float(np.clip((a - min_show) / (full - min_show), 0, 1)) if a >= min_show else -1.0
            amask = layer.astype(np.float32) / 255 * (0.12 + 0.68 * (0.25 + 0.75 * show if show >= 0 else 0))
            col = _heat_color(show) if show >= 0 else (200, 200, 200)
            upd = amask > alpha
            alpha = np.where(upd, amask, alpha)
            color[upd] = col
    k = max(3, int(io * 0.06) | 1)
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)[..., None]
    color = cv2.GaussianBlur(color, (k, k), 0)
    out = img.copy()
    out[y0:y1, x0:x1] = (roi * (1 - alpha) + color * alpha).astype(np.uint8)
    return out


def draw_pose(img: np.ndarray, pose: PoseResult, min_vis: float = 0.5) -> np.ndarray:
    kp, vis = pose.keypoints, pose.visibility
    t = max(2, img.shape[1] // 300)
    for a, b in POSE_BONES:
        if vis[a] > min_vis and vis[b] > min_vis:
            cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), (255, 200, 0), t, cv2.LINE_AA)
    for i in range(11, 33):
        if vis[i] > min_vis:
            cv2.circle(img, tuple(kp[i, :2].astype(int)), t + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def draw_segmentation(img: np.ndarray, seg: Segmentation, strength: float = 0.35) -> np.ndarray:
    tint = CLASS_COLORS[seg.labels][..., ::-1].astype(np.float32)  # RGB -> BGR
    m = (seg.labels > 0)[..., None] * strength
    return (img * (1 - m) + tint * m).astype(np.uint8)


def info_panel(height: int, frame_info: dict) -> np.ndarray:
    """Side panel listing emotions, strongest AUs/muscles and head pose."""
    p = np.full((height, PANEL_W, 3), 24, np.uint8)
    y = 28

    def text(s, x=14, scale=0.5, col=(230, 230, 230), bold=1):
        nonlocal y
        cv2.putText(p, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, bold, cv2.LINE_AA)
        y += int(26 * scale / 0.5)

    if not frame_info.get("face"):
        text("No face detected", col=(120, 120, 255))
        return p
    f = frame_info["face"]
    text("EMOTION", scale=0.55, col=(255, 210, 120), bold=2)
    for emo, v in sorted(f["emotions"].items(), key=lambda kv: -kv[1]):
        cv2.rectangle(p, (110, y - 12), (110 + int(240 * v), y - 2), (90, 170, 255), -1)
        text(f"{emo:<10}", scale=0.45)
    g = f.get("smile_genuineness")
    if g is not None:
        text(f"Smile genuineness (AU6/AU12): {g:.0%}", scale=0.45, col=(160, 255, 160))
    yaw, pitch, roll = f["head_pose"]
    text(f"Head  yaw {yaw:+.0f}  pitch {pitch:+.0f}  roll {roll:+.0f} deg", scale=0.45)
    y += 6
    text("ACTIVE MUSCLES  (R / L)", scale=0.55, col=(255, 210, 120), bold=2)
    from ..anatomy import ACTION_UNITS
    top = sorted(f["aus"].items(), key=lambda kv: -max(kv[1]))[:8]
    for code, (r, l) in top:
        if max(r, l) < 0.05 or y > height - 30:
            break
        au = ACTION_UNITS[code]
        grade = (f.get("facs_grade") or {}).get(code)
        text(f"{code} {au.name}  {r:.2f} / {l:.2f}" + (f"  [{grade}]" if grade else ""), scale=0.43)
        names = ", ".join(MUSCLES[m].latin.replace("M. ", "") for m in au.muscles) or "relaxation, no single muscle"
        text("   " + names[:48], scale=0.38, col=(170, 170, 170))
    return p


def compose(frame_bgr: np.ndarray, frame_info: dict, face: FaceResult | None,
            activations: dict | None, pose: PoseResult | None, seg: Segmentation | None) -> np.ndarray:
    out = frame_bgr.copy()
    if seg is not None:
        out = draw_segmentation(out, seg)
    if pose is not None:
        out = draw_pose(out, pose)
    if face is not None and activations is not None:
        out = draw_muscles(out, face, activations)
        out = face_inset(out, face)
    return np.hstack([out, info_panel(out.shape[0], frame_info)])


def face_inset(img: np.ndarray, face: FaceResult, max_face_frac: float = 0.3) -> np.ndarray:
    """When the face is small in frame, paste an enlarged copy in the top-left corner."""
    h, w = img.shape[:2]
    (x0, y0), (x1, y1) = face.landmarks[:, :2].min(0), face.landmarks[:, :2].max(0)
    if (x1 - x0) > max_face_frac * w:
        return img
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 0.65 * max(x1 - x0, y1 - y0)
    xa, ya = int(max(0, cx - half)), int(max(0, cy - half))
    xb, yb = int(min(w, cx + half)), int(min(h, cy + half))
    crop = img[ya:yb, xa:xb]
    size = int(0.38 * min(h, w))
    if crop.size == 0 or size < 64:
        return img
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    out = img.copy()
    m = 10
    out[m:m + crop.shape[0], m:m + crop.shape[1]] = crop
    cv2.rectangle(out, (m - 1, m - 1), (m + crop.shape[1], m + crop.shape[0]), (255, 255, 255), 2)
    return out
