"""Phase 4: learn professional face retouching from FFHQR before/after pairs.

A small U-Net predicts the retoucher's CHANGE (retouched - original) on
face-aligned 512 px images. Most pixels are untouched by retouchers, so the
L1 loss is weighted toward pixels the professional actually changed;
otherwise 'do nothing' would already score well.

Evaluated on held-out faces against two baselines:
  * identity (no retouch)
  * the Phase-3 heuristic retouch (frequency separation), at its best strength
Writes models/retouch_unet.onnx and docs/PHASE4_RESULTS.md.

Usage:  python scripts/train_retouch.py [--minutes 150] [--test 300]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "ffhqr"
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)


# ---------------------------------------------------------------- data
def build_memmaps():
    """Pack the PNG pairs into two uint8 memmaps (N, 512, 512, 3) for fast random crops."""
    ids = sorted(p.stem for p in (DATA / "retouched").glob("[0-9]*.png")
                 if (DATA / "original" / p.name).exists())
    meta = DATA / "pairs.json"
    if meta.exists() and json.loads(meta.read_text())["ids"] == ids:
        n = len(ids)
    else:
        n = len(ids)
        for kind in ("original", "retouched"):
            mm = np.lib.format.open_memmap(DATA / f"{kind}.npy", "w+", np.uint8, (n, 512, 512, 3))
            for i, s in enumerate(ids):
                mm[i] = cv2.cvtColor(cv2.imread(str(DATA / kind / f"{s}.png")), cv2.COLOR_BGR2RGB)
            mm.flush(); del mm
        meta.write_text(json.dumps({"ids": ids}))
    X = np.load(DATA / "original.npy", mmap_mode="r")
    Y = np.load(DATA / "retouched.npy", mmap_mode="r")
    return ids, X, Y


def batch(X, Y, idx, crop, bs, rng):
    xs, ys = [], []
    for _ in range(bs):
        i = rng.choice(idx)
        # crops centred on the face region (FFHQ is aligned: face ~ rows 130-450, cols 110-400)
        y0 = rng.integers(100, 470 - crop) if crop < 370 else 0
        x0 = rng.integers(90, 420 - crop) if crop < 330 else 0
        x, y = X[i, y0:y0 + crop, x0:x0 + crop], Y[i, y0:y0 + crop, x0:x0 + crop]
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs.append(x); ys.append(y)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).permute(0, 3, 1, 2).float() / 255.0
    return t(xs), t(ys)


# ---------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.1, True))


class RetouchUNet(nn.Module):
    """4-level U-Net predicting a residual (~0.6 M parameters).

    Works at HALF resolution internally (pixel-unshuffle in, pixel-shuffle out): retouch
    changes (blemishes, uneven tone) span several pixels, and the full-resolution first
    stage was 3/4 of the CPU cost. The output residual is still full resolution."""
    def __init__(self, w=(32, 48, 64, 96)):
        super().__init__()
        self.down, self.up_px = nn.PixelUnshuffle(2), nn.PixelShuffle(2)
        self.e1, self.e2, self.e3, self.e4 = block(12, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])
        self.d3, self.d2, self.d1 = block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])
        self.out = nn.Conv2d(w[0], 12, 1)

    def forward(self, x):
        h, w_ = x.shape[-2:]
        pad_h, pad_w = (-h) % 16, (-w_) % 16        # sizes divisible by 16 for the 4 levels
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x
        r = self._residual(xp)[..., :h, :w_]
        return x + 0.25 * torch.tanh(r)

    def _residual(self, x):
        e1 = self.e1(self.down(x))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d3 = self.d3(up(e4, e3))
        d2 = self.d2(up(d3, e2))
        d1 = self.d1(up(d2, e1))
        return self.up_px(self.out(d1))                # full-resolution residual (bounded by tanh in forward)


def weighted_l1(pred, x, y):
    change = (y - x).abs().mean(1, keepdim=True)
    w = 1.0 + 20.0 * (change > 2 / 255).float()        # emphasise pixels the retoucher changed
    return (w * (pred - y).abs()).mean() / w.mean()


# ---------------------------------------------------------------- evaluation
def psnr(a, b, mask=None):
    d = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    if mask is not None:
        d = d[mask]
    return float(10 * np.log10(255 ** 2 / max(d.mean(), 1e-6)))


def heuristic_retouch(rgb, strength):
    """Phase-3 retouch on an FFHQ-aligned face (no expression protection, so it is comparable)."""
    from portrait_ai.edits.masks import FaceMasks
    from portrait_ai.edits.retouch import retouch
    from portrait_ai.perception import FaceTracker
    faces = heuristic_retouch.tracker(rgb)
    if not faces:
        return rgb
    out, _ = retouch(rgb, FaceMasks(rgb.shape, faces[0], None), None, strength, blemishes=True)
    return out


def skin_only(x, pred):
    """What the app applies: the learned change inside the feathered skin mask only."""
    from portrait_ai.edits.masks import FaceMasks
    faces = heuristic_retouch.tracker(x)
    if not faces:
        return x
    m = cv2.GaussianBlur(FaceMasks(x.shape, faces[0], None).skin().astype(np.float32), (0, 0), 3)[..., None]
    return (x + m * (pred.astype(np.float32) - x)).round().clip(0, 255).astype(np.uint8)


def evaluate(model, X, Y, idx, heuristic=True):
    from portrait_ai.perception import FaceTracker
    heuristic_retouch.tracker = FaceTracker()
    rows = {"identity": [], "learned": [], "learned, skin only": [], **({f"heuristic {s}": [] for s in (0.3, 0.6, 0.9)} if heuristic else {})}
    edit_rows = {k: [] for k in rows}
    model.eval()
    with torch.no_grad():
        for i in idx:
            x, y = np.asarray(X[i]), np.asarray(Y[i])
            change = np.abs(y.astype(int) - x.astype(int)).mean(2) > 2       # where the pro edited
            t = torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255
            pred = (model(t)[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).round().astype(np.uint8)
            outs = {"identity": x, "learned": pred, "learned, skin only": skin_only(x, pred)}
            if heuristic:
                for s in (0.3, 0.6, 0.9):
                    outs[f"heuristic {s}"] = heuristic_retouch(x, s)
            for k, o in outs.items():
                rows[k].append(psnr(o, y))
                if change.any():
                    edit_rows[k].append(psnr(o, y, change))
    return {k: (float(np.mean(rows[k])), float(np.mean(edit_rows[k]))) for k in rows}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--finish", action="store_true", help="skip training: load models/retouch_unet.pt, evaluate, export")
    ap.add_argument("--trained-steps", type=int, default=0, help="with --finish: steps the saved model was trained for (for the report)")
    args = ap.parse_args()
    ids, X, Y = build_memmaps()
    n = len(ids)
    test_idx = np.arange(n - args.test, n)
    train_idx = np.arange(0, n - args.test)
    print(f"{n} pairs: {len(train_idx)} train, {len(test_idx)} test", flush=True)

    model = RetouchUNet()
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    t_end = time.time() + (0 if args.finish else args.minutes * 60)
    if args.finish:
        model.load_state_dict(torch.load(ROOT / "models" / "retouch_unet.pt"))
    step, losses, t0 = 0, [], time.time()
    total_est = None
    while time.time() < t_end:
        frac = 1 - (t_end - time.time()) / (args.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * min(frac, 1)))   # cosine over the time budget
        model.train()
        x, y = batch(X, Y, train_idx, args.crop, args.bs, rng)
        loss = weighted_l1(model(x), x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item()); step += 1
        if step % 200 == 0:
            el = time.time() - t0
            print(f"step {step}  loss {np.mean(losses[-200:]):.4f}  {step / el:.2f} it/s  "
                  f"{(t_end - time.time()) / 60:.0f} min left", flush=True)
        if step % 2000 == 0:
            torch.save(model.state_dict(), ROOT / "models" / "retouch_unet.pt")
    if not args.finish:
        torch.save(model.state_dict(), ROOT / "models" / "retouch_unet.pt")

    step = args.trained_steps or step
    print("evaluating on held-out faces...", flush=True)
    res = evaluate(model, X, Y, test_idx)
    for k, (a, e) in res.items():
        print(f"  {k:<16} PSNR all {a:.2f} dB   PSNR on retoucher-edited pixels {e:.2f} dB", flush=True)

    model.eval()
    dummy = torch.rand(1, 3, 512, 512)
    torch.onnx.export(model, dummy, ROOT / "models" / "retouch_unet.onnx", input_names=["image"],
                      output_names=["retouched"], dynamic_axes={"image": {2: "h", 3: "w"}, "retouched": {2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)     # TorchScript exporter: no onnxscript needed

    # sample sheet: original | professional | learned | heuristic 0.6
    from portrait_ai.perception import FaceTracker
    heuristic_retouch.tracker = FaceTracker()
    tiles = []
    with torch.no_grad():
        for i in test_idx[:6]:
            x, y = np.asarray(X[i]), np.asarray(Y[i])
            t = torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255
            p = (model(t)[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            h = heuristic_retouch(x, 0.6)
            tiles.append(np.hstack([a[140:420, 120:400] for a in (x, y, p, h)]))
    cv2.imwrite(str(ROOT / "output" / "retouch_learned_sheet.jpg"), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    lines = ["# Phase 4 results: retouching learned from professionals (FFHQR)", "",
             f"Training: {len(train_idx)} FFHQR before/after pairs (512 px, face-aligned), {step} steps of "
             f"{args.bs}x{args.crop}px crops in {args.minutes:.0f} min on CPU; U-Net "
             f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters predicting the retoucher's change.",
             f"Test: {len(test_idx)} held-out faces. Higher PSNR = closer to the professional result.", "",
             "| Method | PSNR, whole image | PSNR, pixels the professional edited |", "|---|---|---|"]
    lines += [f"| {k} | {a:.2f} dB | {e:.2f} dB |" for k, (a, e) in res.items()]
    (ROOT / "docs" / "PHASE4_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "output" / "phase4_metrics.json").write_text(json.dumps(res, indent=1))
    print("wrote models/retouch_unet.onnx, docs/PHASE4_RESULTS.md, output/retouch_learned_sheet.jpg")


if __name__ == "__main__":
    main()
