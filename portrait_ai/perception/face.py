"""Face perception: 478 3D landmarks, 52 expression blendshapes and head pose.

Wraps MediaPipe Face Landmarker. Works on single photos (IMAGE mode) or on
video frames (VIDEO mode, which tracks the face between frames).
"""
from __future__ import annotations

from dataclasses import dataclass, field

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
    _lm: vision.FaceLandmarker = field(init=False, repr=False)

    def __post_init__(self):
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=paths.require(paths.FACE_LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO if self.video else vision.RunningMode.IMAGE,
            num_faces=self.num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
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

    def close(self):
        self._lm.close()
