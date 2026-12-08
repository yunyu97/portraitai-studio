"""PortraitAI: a local, anatomy-aware engine for portrait photo/video editing."""
import os

# Quiet MediaPipe / TFLite native logging.
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

__version__ = "1.1.1"
