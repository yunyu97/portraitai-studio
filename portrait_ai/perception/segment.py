"""Person segmentation into background / hair / body skin / face skin / clothes / other.

Uses MediaPipe's selfie multiclass model. These masks are what later editing
steps use so that, for example, skin retouching only touches skin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

from .. import paths

CLASSES = ["background", "hair", "body_skin", "face_skin", "clothes", "other"]
CLASS_COLORS = np.array([  # RGB, for overlays
    [0, 0, 0], [140, 70, 20], [255, 190, 150], [255, 140, 120], [60, 110, 220], [180, 180, 60],
], dtype=np.uint8)


@dataclass
class Segmentation:
    labels: np.ndarray            # (H, W) uint8 class index
    confidence: dict[str, np.ndarray]  # class name -> (H, W) float32 0..1

    def mask(self, *names: str) -> np.ndarray:
        """Soft mask (H, W) float32 for the union of the named classes."""
        return np.clip(sum(self.confidence[n] for n in names), 0.0, 1.0)

    @property
    def person(self) -> np.ndarray:
        return 1.0 - self.confidence["background"]


@dataclass
class Segmenter:
    video: bool = False
    _seg: vision.ImageSegmenter = field(init=False, repr=False)

    def __post_init__(self):
        opts = vision.ImageSegmenterOptions(
            base_options=mpt.BaseOptions(model_asset_path=paths.require(paths.SELFIE_MULTICLASS)),
            running_mode=vision.RunningMode.VIDEO if self.video else vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=True,
        )
        self._seg = vision.ImageSegmenter.create_from_options(opts)

    def __call__(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> Segmentation:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = (self._seg.segment_for_video(image, int(timestamp_ms or 0)) if self.video
               else self._seg.segment(image))
        labels = res.category_mask.numpy_view().squeeze().astype(np.uint8)
        conf = {name: m.numpy_view().squeeze().astype(np.float32)
                for name, m in zip(CLASSES, res.confidence_masks)}
        return Segmentation(labels, conf)

    def close(self):
        self._seg.close()
