"""Fetch N before/after pairs of professionally retouched faces (FFHQR) at 512 px.

  retouched: streamed from FFHQR part 1 (cs.ubc.ca), stops after N images; never stored full size
  original : the matching FFHQ images, range-read from the zip shards on Hugging Face
             (pravsels/FFHQ_1024) without downloading whole shards

FFHQR (Shafaei, Little & Schmidt, WACV 2021): CC BY-NC-SA 4.0. FFHQ (Karras et al.): images
under CC BY / BY-NC / public domain, non-commercial use. Kept only for local training.

Usage:  python scripts/fetch_ffhqr.py [N=3000]   -> data/ffhqr/{original,retouched}/NNNNN.png
"""
import json
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "ffhqr"
FFHQR_TAR = "https://www.cs.ubc.ca/research/AutoRetouch/ffhqr.part1.tar"
SHARDS = [f"https://huggingface.co/datasets/pravsels/FFHQ_1024/resolve/main/shard_{i}_of_7.zip" for i in range(1, 8)]
SIZE = 512


def save_png(data: bytes, path: Path):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"bad image for {path.name}")
    if img.shape[0] != SIZE:
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    tmp = path.with_suffix(".tmp.png")
    cv2.imwrite(str(tmp), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    tmp.replace(path)


def _download_range(url: str, path: Path, start: int, end: int, chunk: int = 32 << 20, workers: int = 16):
    """Download bytes [start, end) of url into path with parallel range requests (resumable)."""
    starts = list(range(start, end, chunk))
    parts_dir = path.with_suffix(".parts")
    parts_dir.mkdir(exist_ok=True)
    done = [0]
    t0 = time.time()

    def get(s):
        e = min(s + chunk, end) - 1
        p = parts_dir / f"{s:012d}"
        if p.exists() and p.stat().st_size == e - s + 1:
            return
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) == e - s + 1:
                    p.write_bytes(data)
                    break
            except Exception as ex:                  # DNS blips / dropped connections: back off and retry
                if attempt == 7:
                    raise RuntimeError(f"range {s}-{e} failed: {ex}")
                time.sleep(min(60, 2 ** attempt))
        done[0] += 1
        if done[0] % 8 == 0:
            mb = done[0] * chunk / 1e6
            print(f"retouched: downloaded {mb:.0f} MB of {(end - start) / 1e6:.0f} MB ({mb / (time.time() - t0):.1f} MB/s)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, starts))
    with open(path, "wb") as f:
        for s in starts:
            f.write((parts_dir / f"{s:012d}").read_bytes())
    for p in parts_dir.iterdir():
        p.unlink()
    parts_dir.rmdir()


def stream_retouched(n: int):
    """The UBC server limits each connection (~170 KB/s), so the needed head of the tar is fetched
    with parallel range requests into a TEMPORARY file, the 512 px copies are extracted, and the
    temporary full-size file is deleted."""
    out = OUT / "retouched"
    out.mkdir(parents=True, exist_ok=True)
    need = {f"{i:05d}" for i in range(n) if not (out / f"{i:05d}.png").exists()}
    if not need:
        print("retouched: all present", flush=True)
        return
    per_image = 13157775360 / 10000            # part 1 size / images
    end = int((max(int(s) for s in need) + 1) * per_image * 1.04) + (64 << 20)
    tmp = OUT / "_ffhqr_part1_head.tar"
    _download_range(FFHQR_TAR, tmp, 0, end)
    got = 0
    try:
        with tarfile.open(tmp, mode="r:") as tar:
            try:
                for m in tar:
                    if not m.isfile() or not m.name.endswith(".png"):
                        continue
                    stem = Path(m.name).stem
                    if stem in need:
                        save_png(tar.extractfile(m).read(), out / f"{stem}.png")
                        need.discard(stem)
                        got += 1
                    if not need:
                        break
            except (tarfile.ReadError, EOFError, OSError):
                pass                             # truncated last member at the end of the head
    finally:
        tmp.unlink(missing_ok=True)              # never keep full-size images
    print(f"retouched: done, {got} new, {len(need)} still missing", flush=True)


def fetch_originals(n: int, workers: int = 6):
    out = OUT / "original"
    out.mkdir(parents=True, exist_ok=True)
    idx_path = OUT / "ffhq_shard_index.json"
    if idx_path.exists():
        index = json.loads(idx_path.read_text())
    else:
        index = {}
        for s, url in enumerate(SHARDS):
            with RemoteZip(url) as z:
                for name in z.namelist():
                    index[Path(name).stem] = [s, name]
            print(f"originals: indexed shard {s + 1}/7 ({len(index)} names)", flush=True)
        idx_path.write_text(json.dumps(index))
    todo = [f"{i:05d}" for i in range(n) if not (out / f"{i:05d}.png").exists()]
    missing = [t for t in todo if t not in index]
    if missing:
        print(f"originals: {len(missing)} ids not in any shard, e.g. {missing[:5]}", flush=True)
    todo = [t for t in todo if t in index]
    local = threading.local()
    done = [0]
    t0 = time.time()

    def get(stem):
        s, name = index[stem]
        zips = getattr(local, "zips", None)
        if zips is None:
            zips = local.zips = {}
        if s not in zips:
            zips[s] = RemoteZip(SHARDS[s])
        for attempt in range(3):
            try:
                save_png(zips[s].read(name), out / f"{stem}.png")
                break
            except Exception as e:  # network hiccup: reopen and retry
                if attempt == 2:
                    print(f"originals: failed {stem}: {e}", flush=True)
                zips[s] = RemoteZip(SHARDS[s])
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"originals: {done[0]}/{len(todo)} ({done[0] / (time.time() - t0):.1f}/s)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, todo))
    print("originals: done", flush=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    a = threading.Thread(target=stream_retouched, args=(n,))
    b = threading.Thread(target=fetch_originals, args=(n,))
    a.start(); b.start(); a.join(); b.join()
    r = len(list((OUT / "retouched").glob("[0-9]*.png")))
    o = len(list((OUT / "original").glob("[0-9]*.png")))
    print(f"pairs on disk: retouched {r}, original {o}")


if __name__ == "__main__":
    main()
