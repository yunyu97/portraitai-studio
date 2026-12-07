"""Layered photo document: the editing model behind the app (no UI code here).

A Document is a stack of Layers composited bottom-to-top. Each layer has pixels
(RGBA uint8, canvas size), visibility, opacity, a blend mode, an optional mask and simple
non-destructive adjustments.

Photo layers keep their own image (`source`, any size) plus a position and scale on the
canvas, so several photos can sit in one document, each moved, resized, cropped and
edited on its own; `pixels` is rendered from them. Layers without a source are
canvas-bound pixels (e.g. an AI edit of the merged image). AI edits are added as NEW layers above the source,
so they can be hidden, faded with opacity, masked or deleted, and the original
is never overwritten.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

BLEND_MODES = ["normal", "multiply", "screen", "overlay", "soft light", "darken", "lighten"]


@dataclass
class Adjustments:
    brightness: float = 0.0     # -1..1
    contrast: float = 0.0       # -1..1
    saturation: float = 0.0     # -1..1
    temperature: float = 0.0    # -1 (cool) .. 1 (warm)
    sharpen: float = 0.0        # 0..1
    blur: float = 0.0           # 0..1

    def is_identity(self) -> bool:
        return all(abs(v) < 1e-6 for v in self.__dict__.values())


@dataclass
class Layer:
    name: str
    pixels: np.ndarray                      # (H, W, 4) uint8 RGBA
    visible: bool = True
    opacity: float = 1.0
    blend: str = "normal"
    mask: np.ndarray | None = None          # (H, W) float32 0..1, None = fully on
    adjust: Adjustments = field(default_factory=Adjustments)
    meta: dict = field(default_factory=dict)  # e.g. the AI recipe + verification report
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    source: np.ndarray | None = None        # photo layers: (h, w, 4) RGBA at the photo's own size
    tx: float = 0.0                         # photo layers: top-left position on the canvas (px)
    ty: float = 0.0
    scale: float = 1.0                      # photo layers: canvas px per source px
    _scaled: tuple | None = field(default=None, repr=False, compare=False)   # resize cache

    @classmethod
    def from_rgb(cls, name: str, rgb: np.ndarray, **kw) -> "Layer":
        """A canvas-bound layer (pixels must match the canvas size)."""
        return cls(name, _rgba(rgb), **kw)

    @classmethod
    def photo(cls, name: str, img: np.ndarray, **kw) -> "Layer":
        """A photo layer: keeps the image at its own size; position/scale place it on the canvas."""
        return cls(name, np.zeros((1, 1, 4), np.uint8), source=_rgba(img), **kw)

    @property
    def is_photo(self) -> bool:
        return self.source is not None

    def bounds(self) -> tuple[float, float, float, float]:
        """(x, y, w, h) of the layer on the canvas."""
        if self.source is None:
            h, w = self.pixels.shape[:2]
            return 0.0, 0.0, float(w), float(h)
        sh, sw = self.source.shape[:2]
        return self.tx, self.ty, sw * self.scale, sh * self.scale

    def render(self, width: int, height: int):
        """Draw the source at its position/scale into canvas-size pixels (transparent elsewhere)."""
        if self.source is None:
            return
        sh, sw = self.source.shape[:2]
        nw, nh = max(1, round(sw * self.scale)), max(1, round(sh * self.scale))
        c = self._scaled
        if c is None or c[0] is not self.source or c[1:3] != (nw, nh):
            img = self.source if (nw, nh) == (sw, sh) else cv2.resize(
                self.source, (nw, nh), interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_CUBIC)
            self._scaled = c = (self.source, nw, nh, img)
        img = c[3]
        out = np.zeros((height, width, 4), np.uint8)
        x0, y0 = int(round(self.tx)), int(round(self.ty))
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(width, x0 + nw), min(height, y0 + nh)
        if cx1 > cx0 and cy1 > cy0:
            out[cy0:cy1, cx0:cx1] = img[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        self.pixels = out

    @property
    def rgb(self) -> np.ndarray:
        return self.pixels[..., :3]


def _rgba(img: np.ndarray) -> np.ndarray:
    if img.shape[2] == 4:
        return np.ascontiguousarray(img)
    return np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], 2)


def apply_adjustments(rgb: np.ndarray, a: Adjustments) -> np.ndarray:
    if a.is_identity():
        return rgb
    img = rgb.astype(np.float32) / 255.0
    if a.temperature:
        img[..., 0] *= 1 + 0.12 * a.temperature
        img[..., 2] *= 1 - 0.12 * a.temperature
    if a.brightness:
        img = img + 0.25 * a.brightness
    if a.contrast:
        img = (img - 0.5) * (1 + a.contrast) + 0.5
    if a.saturation:
        grey = img.mean(2, keepdims=True)
        img = grey + (img - grey) * (1 + a.saturation)
    img = np.clip(img, 0, 1)
    if a.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), 0.1 + 8 * a.blur)
    if a.sharpen > 0:
        b = cv2.GaussianBlur(img, (0, 0), 1.5)
        img = np.clip(img + 1.5 * a.sharpen * (img - b), 0, 1)
    return (img * 255 + 0.5).astype(np.uint8)


def blend(base: np.ndarray, top: np.ndarray, mode: str) -> np.ndarray:
    """Blend RGB float arrays in 0..1."""
    if mode == "normal":
        return top
    if mode == "multiply":
        return base * top
    if mode == "screen":
        return 1 - (1 - base) * (1 - top)
    if mode == "overlay":
        return np.where(base < 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    if mode == "soft light":
        return (1 - 2 * top) * base ** 2 + 2 * top * base
    if mode == "darken":
        return np.minimum(base, top)
    if mode == "lighten":
        return np.maximum(base, top)
    raise ValueError(f"unknown blend mode {mode}")


class Document:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.layers: list[Layer] = []           # bottom first
        self._undo: list[tuple[int, int, list[Layer]]] = []
        self._adj_cache: dict = {}

    @classmethod
    def from_image(cls, path: str | Path) -> "Document":
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        d = cls(rgb.shape[1], rgb.shape[0])
        d.add(Layer.photo(Path(path).stem, rgb))
        return d

    # ---- editing ----------------------------------------------------------------
    def snapshot(self):
        """Save state for undo (layers are copied shallowly; pixels are replaced, not mutated)."""
        import copy
        self._undo.append((self.width, self.height, [copy.copy(l) for l in self.layers]))
        self._undo = self._undo[-30:]

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.width, self.height, self.layers = self._undo.pop()
        return True

    def add(self, layer: Layer, index: int | None = None) -> Layer:
        if layer.is_photo:
            layer.render(self.width, self.height)
        elif layer.pixels.shape[:2] != (self.height, self.width):
            layer.pixels = cv2.resize(layer.pixels, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self.layers.insert(len(self.layers) if index is None else index, layer)
        return layer

    def layer(self, layer_id: str) -> Layer:
        return self.layers[self.index_of(layer_id)]

    def children(self, layer_id: str) -> list[Layer]:
        """Layers made from this one (AI edits), recursively: they follow its moves and crops."""
        out, todo = [], [layer_id]
        while todo:
            pid = todo.pop()
            for l in self.layers:
                if l.meta.get("parent") == pid and l not in out:
                    out.append(l)
                    todo.append(l.id)
        return out

    def set_transform(self, layer_id: str, tx: float | None = None, ty: float | None = None,
                      scale: float | None = None, with_children: bool = True):
        """Move / resize a photo layer; layers made from it keep their relative placement."""
        l = self.layer(layer_id)
        if not l.is_photo:
            return
        tx = l.tx if tx is None else tx
        ty = l.ty if ty is None else ty
        scale = l.scale if scale is None else float(np.clip(scale, 0.01, 20))
        k = scale / l.scale
        for c in (self.children(layer_id) if with_children else []):
            if c.is_photo:
                c.tx, c.ty, c.scale = tx + (c.tx - l.tx) * k, ty + (c.ty - l.ty) * k, c.scale * k
                c.render(self.width, self.height)
        l.tx, l.ty, l.scale = tx, ty, scale
        l.render(self.width, self.height)

    def scale_about_center(self, layer_id: str, scale: float):
        l = self.layer(layer_id)
        if not l.is_photo:
            return
        x, y, w, h = l.bounds()
        sh, sw = l.source.shape[:2]
        self.set_transform(layer_id, x + w / 2 - sw * scale / 2, y + h / 2 - sh * scale / 2, scale)

    def fit(self, layer_id: str, mode: str = "fit"):
        """Place a photo layer centred on the canvas: 'fit' shows all of it, 'fill' covers the canvas."""
        l = self.layer(layer_id)
        if not l.is_photo:
            return
        sh, sw = l.source.shape[:2]
        f = min if mode == "fit" else max
        s = f(self.width / sw, self.height / sh)
        self.set_transform(layer_id, (self.width - sw * s) / 2, (self.height - sh * s) / 2, s)

    def crop(self, x: int, y: int, w: int, h: int):
        """Crop the whole document (every layer) to the canvas rectangle (x, y, w, h)."""
        x, y = int(np.clip(x, 0, self.width - 1)), int(np.clip(y, 0, self.height - 1))
        w, h = int(np.clip(w, 1, self.width - x)), int(np.clip(h, 1, self.height - y))
        for l in self.layers:
            if l.is_photo:
                l.tx, l.ty = l.tx - x, l.ty - y
                l.render(w, h)
            else:
                l.pixels = l.pixels[y:y + h, x:x + w].copy()
            if l.mask is not None:
                l.mask = l.mask[y:y + h, x:x + w].copy()
        self.width, self.height = w, h

    def crop_layer(self, layer_id: str, x: float, y: float, w: float, h: float):
        """Crop one layer (and the AI layers made from it) to a canvas rectangle; the canvas keeps its size."""
        for l in [self.layer(layer_id)] + self.children(layer_id):
            if l.is_photo:
                s, (sh, sw) = l.scale, l.source.shape[:2]
                sx0, sx1 = (int(np.clip(v, 0, sw)) for v in (np.floor((x - l.tx) / s), np.ceil((x + w - l.tx) / s)))
                sy0, sy1 = (int(np.clip(v, 0, sh)) for v in (np.floor((y - l.ty) / s), np.ceil((y + h - l.ty) / s)))
                if sx1 <= sx0 or sy1 <= sy0:
                    raise ValueError("The crop rectangle does not overlap the selected layer.")
                l.source = l.source[sy0:sy1, sx0:sx1].copy()
                l.tx, l.ty = l.tx + sx0 * s, l.ty + sy0 * s
                l.render(self.width, self.height)
            else:
                keep = np.zeros(l.pixels.shape[:2], np.uint8)
                x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
                keep[y0:max(y0, int(round(y + h))), x0:max(x0, int(round(x + w)))] = 1
                px = l.pixels.copy()
                px[..., 3] *= keep
                l.pixels = px

    def index_of(self, layer_id: str) -> int:
        return next(i for i, l in enumerate(self.layers) if l.id == layer_id)

    def remove(self, layer_id: str):
        self.layers.pop(self.index_of(layer_id))

    def move(self, layer_id: str, delta: int):
        i = self.index_of(layer_id)
        j = int(np.clip(i + delta, 0, len(self.layers) - 1))
        self.layers.insert(j, self.layers.pop(i))

    def duplicate(self, layer_id: str) -> Layer:
        import copy
        src = self.layers[self.index_of(layer_id)]
        dup = copy.deepcopy(src)
        dup.id = uuid.uuid4().hex[:8]
        dup.name = src.name + " copy"
        return self.add(dup, self.index_of(layer_id) + 1)

    def flatten_below(self, layer_id: str, include: bool = True) -> np.ndarray:
        """Composite of the layers below (and optionally including) this one: what an AI edit sees."""
        i = self.index_of(layer_id)
        return self.composite(self.layers[:i + 1] if include else self.layers[:i])

    # ---- rendering ----------------------------------------------------------------
    def composite(self, layers: list[Layer] | None = None) -> np.ndarray:
        layers = self.layers if layers is None else layers
        out = np.zeros((self.height, self.width, 3), np.float32)
        for l in layers:
            if not l.visible or l.opacity <= 0:
                continue
            rgb = self._adjusted(l).astype(np.float32) / 255
            alpha = (l.pixels[..., 3].astype(np.float32) / 255) * l.opacity
            if l.mask is not None:
                alpha = alpha * l.mask
            mixed = blend(out, rgb, l.blend)
            out = out * (1 - alpha[..., None]) + mixed * alpha[..., None]
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)

    def _adjusted(self, l: Layer) -> np.ndarray:
        """Adjusted pixels, cached while the layer's pixels and settings are unchanged (fast dragging)."""
        if l.adjust.is_identity():
            return l.rgb
        key = (l.id, tuple(l.adjust.__dict__.values()))
        c = self._adj_cache.get(key)
        if c is None or c[0] is not l.pixels:
            if len(self._adj_cache) > 64:
                self._adj_cache.clear()
            c = self._adj_cache[key] = (l.pixels, apply_adjustments(l.rgb, l.adjust))
        return c[1]

    def export(self, path: str | Path, quality: int = 95):
        rgb = self.composite()
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])

    # ---- save / load (.pai = folder with PNG layers + JSON) -------------------------
    def save(self, folder: str | Path):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"width": self.width, "height": self.height, "layers": []}
        for l in self.layers:
            cv2.imwrite(str(folder / f"{l.id}.png"), cv2.cvtColor(l.pixels, cv2.COLOR_RGBA2BGRA))
            if l.mask is not None:
                cv2.imwrite(str(folder / f"{l.id}_mask.png"), (l.mask * 255).astype(np.uint8))
            if l.is_photo:
                cv2.imwrite(str(folder / f"{l.id}_src.png"), cv2.cvtColor(l.source, cv2.COLOR_RGBA2BGRA))
            meta["layers"].append({"id": l.id, "name": l.name, "visible": l.visible, "opacity": l.opacity,
                                   "blend": l.blend, "mask": l.mask is not None, "adjust": l.adjust.__dict__,
                                   "meta": l.meta, "photo": l.is_photo, "tx": l.tx, "ty": l.ty, "scale": l.scale})
        (folder / "document.json").write_text(json.dumps(meta, indent=1, default=str))

    @classmethod
    def load(cls, folder: str | Path) -> "Document":
        folder = Path(folder)
        meta = json.loads((folder / "document.json").read_text())
        d = cls(meta["width"], meta["height"])
        for m in meta["layers"]:
            px = cv2.cvtColor(cv2.imread(str(folder / f"{m['id']}.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
            mask = None
            if m["mask"]:
                mask = cv2.imread(str(folder / f"{m['id']}_mask.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
            src = None
            if m.get("photo"):
                src = cv2.cvtColor(cv2.imread(str(folder / f"{m['id']}_src.png"), cv2.IMREAD_UNCHANGED),
                                   cv2.COLOR_BGRA2RGBA)
            l = Layer(m["name"], px, m["visible"], m["opacity"], m["blend"], mask, Adjustments(**m["adjust"]),
                      m["meta"], m["id"], source=src, tx=m.get("tx", 0.0), ty=m.get("ty", 0.0),
                      scale=m.get("scale", 1.0))
            l.render(d.width, d.height)
            d.layers.append(l)
        return d
