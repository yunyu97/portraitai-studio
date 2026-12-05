"""Unpack RAVDESS actor zips (keeping only the audio+video copy of each clip).

RAVDESS (Livingstone & Russo 2018, PLoS ONE; zenodo.org/records/1188976),
CC BY-NC-SA 4.0. Filenames encode the labels:
  modality-channel-emotion-intensity-statement-repetition-actor.mp4
  emotion: 01 neutral 02 calm 03 happy 04 sad 05 angry 06 fearful 07 disgust 08 surprised
  intensity: 01 normal 02 strong

Usage:  python scripts/prepare_ravdess.py
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIPS = ROOT / "data" / "ravdess" / "zips"
OUT = ROOT / "data" / "ravdess" / "videos"

EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}


def parse_name(name: str) -> dict:
    p = [int(x) for x in Path(name).stem.split("-")]
    return {"modality": p[0], "emotion": EMOTIONS[p[2]], "intensity": "strong" if p[3] == 2 else "normal",
            "statement": p[4], "repetition": p[5], "actor": p[6]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for z in sorted(ZIPS.glob("Video_Speech_Actor_*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                n = 0
                for info in zf.infolist():
                    name = Path(info.filename).name
                    # only plain mp4s with RAVDESS names, audio+video modality (01)
                    if not name.endswith(".mp4") or name.count("-") != 6 or not name.startswith("01-"):
                        continue
                    dest = OUT / name
                    if not dest.exists():
                        dest.write_bytes(zf.read(info))
                    n += 1
            print(f"{z.name}: {n} clips")
        except zipfile.BadZipFile:
            print(f"{z.name}: incomplete (still downloading?) - skipped", file=sys.stderr)


if __name__ == "__main__":
    main()
