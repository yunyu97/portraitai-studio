"""Locations of model files and project folders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

FACE_LANDMARKER = MODELS / "face_landmarker.task"
POSE_LANDMARKER = MODELS / "pose_landmarker_lite.task"
SELFIE_MULTICLASS = MODELS / "selfie_multiclass_256x256.tflite"

MODEL_URLS = {
    FACE_LANDMARKER: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    POSE_LANDMARKER: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    SELFIE_MULTICLASS: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}


def require(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(
            f"Model file missing: {path}\nRun:  python scripts/download_models.py"
        )
    return str(path)
