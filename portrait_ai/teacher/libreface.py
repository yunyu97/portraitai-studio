"""LibreFace AU models used as a TEACHER to label training data.

LibreFace (Chang et al., WACV 2024; github.com/ihp-lab/LibreFace) provides two
ResNet-18 heads:
  * AU intensity 0..5 for 12 DISFA AUs (trained on FACS-coded DISFA video)
  * AU presence probability for 12 BP4D AUs

Its pip package pins old libraries, so this file re-implements its face
alignment (FFHQ-style crop from eye and mouth landmarks) on top of our own
MediaPipe landmarks and loads the published weights directly.

LICENCE: LibreFace weights are under the USC Research License
(educational, research and non-profit use only). The decoder we train from
its labels inherits that restriction. See docs/DATA.md.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

from .. import paths

WEIGHTS = paths.MODELS / "libreface"
INTENSITY_AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]      # DISFA
DETECTION_AUS = [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24]     # BP4D

# MediaPipe FACEMESH contours used by LibreFace's alignment
_LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
_RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
         78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class _ResNet18(nn.Module):
    def __init__(self, n=12):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(r.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
            nn.Linear(128, n), nn.Sigmoid())

    def forward(self, x):
        return self.classifier(self.encoder(x).flatten(1))


def align_face(rgb: np.ndarray, landmarks: np.ndarray, size: int = 512) -> np.ndarray:
    """FFHQ-style aligned crop, matching LibreFace's image_align()."""
    lm = landmarks[:, :2].astype(np.float64)
    eye_l, eye_r = lm[_RIGHT_EYE].mean(0), lm[_LEFT_EYE].mean(0)    # image-left, image-right
    lips = lm[_LIPS]
    mouth = (lips[lips[:, 0].argmin()] + lips[lips[:, 0].argmax()]) / 2
    eye_avg, eye_to_eye = (eye_l + eye_r) / 2, eye_r - eye_l
    eye_to_mouth = mouth - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    src = np.float32([c - x - y, c - x + y, c + x + y])           # TL, BL, BR
    dst = np.float32([[0, 0], [0, size], [size, size]])
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _preprocess(aligned512: list[np.ndarray]) -> torch.Tensor:
    # torchvision Resize(256) + CenterCrop(224) + ImageNet normalisation
    out = []
    for im in aligned512:
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)[16:240, 16:240]
        out.append((im.astype(np.float32) / 255 - _MEAN) / _STD)
    return torch.from_numpy(np.stack(out).transpose(0, 3, 1, 2).copy())


class LibreFaceTeacher:
    def __init__(self, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.intensity = self._load(WEIGHTS / "au_intensity_disfa_resnet18.pt")
        self.detection = self._load(WEIGHTS / "au_detection_bp4d_resnet18.pt")

    @staticmethod
    def _load(path: Path) -> nn.Module:
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: python scripts/download_models.py --teacher")
        m = _ResNet18()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        return m.eval()

    @torch.no_grad()
    def __call__(self, aligned: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """aligned 512x512 RGB crops -> (intensity (N,12) in 0..5, detection prob (N,12))."""
        x = _preprocess(aligned)
        return (self.intensity(x).numpy() * 5.0).clip(0, 5), self.detection(x).numpy()
