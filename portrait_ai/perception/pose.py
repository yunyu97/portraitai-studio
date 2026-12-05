"""Body pose: 33 skeleton keypoints (MediaPipe Pose Landmarker)."""
from __future__ import annotations

from dataclasses import dataclass, field

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

from .. import paths

# Keypoint names in MediaPipe order.
POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]

# Bones to draw: (a, b) index pairs.
POSE_BONES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (15, 19), (16, 20),
]


@dataclass
class PoseResult:
    keypoints: np.ndarray   # (33, 3) x,y pixels, z relative depth
    visibility: np.ndarray  # (33,) 0..1
    world: np.ndarray       # (33, 3) metres, hip-centred


@dataclass
class PoseTracker:
    video: bool = False
    _lm: vision.PoseLandmarker = field(init=False, repr=False)

    def __post_init__(self):
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=paths.require(paths.POSE_LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO if self.video else vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self._lm = vision.PoseLandmarker.create_from_options(opts)

    def __call__(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> PoseResult | None:
        h, w = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = (self._lm.detect_for_video(image, int(timestamp_ms or 0)) if self.video
               else self._lm.detect(image))
        if not res.pose_landmarks:
            return None
        lms = res.pose_landmarks[0]
        kp = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)
        vis = np.array([getattr(p, "visibility", 1.0) or 0.0 for p in lms], dtype=np.float32)
        world = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]], dtype=np.float32)
        return PoseResult(kp, vis, world)

    def close(self):
        self._lm.close()
