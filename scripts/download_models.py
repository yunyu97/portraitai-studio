"""Download pretrained models.

  python scripts/download_models.py            MediaPipe perception models (Apache-2.0)
  python scripts/download_models.py --teacher  also the LibreFace AU teacher weights (training only;
                                               USC Research License, non-commercial; needs gdown)
"""
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from portrait_ai.paths import MODEL_URLS, MODELS  # noqa: E402

TEACHER = {  # Google Drive IDs from LibreFace's official package (libreface 0.1.1)
    "au_intensity_disfa_resnet18.pt": "14qEnWRew2snhdMdOVyqKFJ5rq5VZrfAX",
    "au_detection_bp4d_resnet18.pt": "17v_vxQ09upLG3Yh0Zlx12rpblP7uoA8x",
}

MODELS.mkdir(exist_ok=True)
for path, url in MODEL_URLS.items():
    if path.exists():
        print(f"ok        {path.name}")
        continue
    print(f"download  {path.name} ...", end="", flush=True)
    for attempt in range(6):                     # retry: CI machines sometimes have brief DNS/network hiccups
        try:
            urllib.request.urlretrieve(url, path)
            break
        except OSError as e:
            if attempt == 5:
                raise
            print(f" retry ({e})", end="", flush=True)
            time.sleep(10 * (attempt + 1))
    print(f" {path.stat().st_size / 1e6:.1f} MB")

if "--teacher" in sys.argv:
    import gdown
    d = MODELS / "libreface"
    d.mkdir(exist_ok=True)
    for name, drive_id in TEACHER.items():
        if (d / name).exists():
            print(f"ok        libreface/{name}")
            continue
        print(f"download  libreface/{name}")
        gdown.download(id=drive_id, output=str(d / name), quiet=True)
