"""Face perception: 478 3D landmarks, 52 expression blendshapes and head pose.

Wraps MediaPipe Face Landmarker. Works on single photos (IMAGE mode) or on
video frames (VIDEO mode, which tracks the face between frames).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

from .. import paths


@dataclass
class FaceResult:
    landmarks: np.ndarray          # (478, 3) x,y in pixels, z in pixels (relative depth)
    blendshapes: dict[str, float]  # 52 ARKit-style coefficients, 0..1
    transform: np.ndarray          # (4, 4) face -> camera matrix (head pose)
    image_size: tuple[int, int]    # (width, height)

    @property
    def head_pose_deg(self) -> tuple[float, float, float]:
        """(yaw, pitch, roll) in degrees from the transformation matrix."""
        r = self.transform[:3, :3]
        sy = np.hypot(r[0, 0], r[1, 0])
        pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
        yaw = np.degrees(np.arctan2(-r[2, 0], sy))
        roll = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
        return float(yaw), float(pitch), float(roll)

    @property
    def interocular(self) -> float:
        """Distance between eye centres in pixels: the face's natural scale unit."""
        return float(np.linalg.norm(self.landmarks[468, :2] - self.landmarks[473, :2]))


@dataclass
class FaceTracker:
    video: bool = False
    num_faces: int = 1
    min_confidence: float = 0.5
    _lm: vision.FaceLandmarker = field(init=False, repr=False)
    _loose: "FaceTracker | None" = field(default=None, init=False, repr=False)

    def __post_init__(self):
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=paths.require(paths.FACE_LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO if self.video else vision.RunningMode.IMAGE,
            num_faces=self.num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=self.min_confidence,
            min_face_presence_confidence=self.min_confidence,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def __call__(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> list[FaceResult]:
        h, w = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.video:
            res = self._lm.detect_for_video(image, int(timestamp_ms or 0))
        else:
            res = self._lm.detect(image)
        faces = []
        for i, lms in enumerate(res.face_landmarks):
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)
            bs = {c.category_name: float(c.score) for c in res.face_blendshapes[i]}
            tf = np.array(res.facial_transformation_matrixes[i], dtype=np.float32)
            faces.append(FaceResult(pts, bs, tf, (w, h)))
        return faces

    def find(self, rgb: np.ndarray) -> list[FaceResult]:
        """Photos: search harder when the plain pass finds nothing. Tries, in order, a pass on
        a downscaled copy (very large photos), a lower-confidence pass, then overlapping 2x2
        and 3x3 tiles (faces that are small in the frame; the detector expects large faces).
        Faces come back in full-image pixel coordinates, largest first."""
        faces = self(rgb)
        if faces or self.video:
            return faces
        if float(rgb[::8, ::8].std()) < 4:     # flat colour (e.g. a background layer): nothing to find
            return []
        h, w = rgb.shape[:2]
        if max(h, w) > 1600:
            s = 1600 / max(h, w)
            small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            faces = [_moved(f, 1 / s, 0, 0, (w, h)) for f in self(small)]
            if faces:
                return faces
        if self._loose is None:
            self._loose = FaceTracker(num_faces=self.num_faces, min_confidence=0.2)
        faces = self._loose(rgb)
        if faces:
            return faces
        side = max(h, w) / 2                   # tiles from half the image down to ~256 px,
        while side >= min(256, min(h, w)):     # overlapping by half: the first size with a face wins
            t = int(min(side, h, w))
            found = []
            for y0 in sorted(set(np.r_[np.arange(0, h - t, t // 2), h - t].astype(int))):
                for x0 in sorted(set(np.r_[np.arange(0, w - t, t // 2), w - t].astype(int))):
                    tile = rgb[y0:y0 + t, x0:x0 + t]
                    s = min(1.0, 640 / t)
                    if s < 1:
                        tile = cv2.resize(tile, (round(t * s), round(t * s)), interpolation=cv2.INTER_AREA)
                    found += [_moved(f, 1 / s, x0, y0, (w, h)) for f in self._loose(np.ascontiguousarray(tile))]
            if found:
                return _dedupe(sorted(found, key=lambda f: -f.interocular))
            side *= 0.6
        return []

    def close(self):
        self._lm.close()
        if self._loose is not None:
            self._loose.close()


def _dedupe(faces: list[FaceResult]) -> list[FaceResult]:
    """Overlapping tiles see the same face more than once: keep one per face."""
    out = []
    for f in faces:
        if all(np.linalg.norm(f.landmarks[1, :2] - g.landmarks[1, :2]) > g.interocular for g in out):
            out.append(f)
    return out


def _moved(f: FaceResult, k: float, x0: float, y0: float, size: tuple[int, int]) -> FaceResult:
    """A face found in a scaled / cropped copy, mapped back to full-image pixels."""
    pts = f.landmarks * k
    pts[:, 0] += x0
    pts[:, 1] += y0
    return FaceResult(pts.astype(np.float32), f.blendshapes, f.transform, size)
