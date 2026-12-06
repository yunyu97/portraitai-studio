"""Layered photo document: the editing model behind the app (no UI code here).

A Document is a stack of Layers composited bottom-to-top. Each layer has pixels
(RGBA uint8), visibility, opacity, a blend mode, an optional mask and simple
non-destructive adjustments. AI edits are added as NEW layers above the source,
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

    @classmethod
    def from_rgb(cls, name: str, rgb: np.ndarray, **kw) -> "Layer":
        a = np.full(rgb.shape[:2] + (1,), 255, np.uint8)
        return cls(name, np.concatenate([rgb, a], 2), **kw)

    @property
    def rgb(self) -> np.ndarray:
        return self.pixels[..., :3]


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
        self._undo: list[list[Layer]] = []

    @classmethod
    def from_image(cls, path: str | Path) -> "Document":
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        d = cls(rgb.shape[1], rgb.shape[0])
        d.add(Layer.from_rgb(Path(path).stem, rgb))
        return d

    # ---- editing ----------------------------------------------------------------
    def snapshot(self):
        """Save state for undo (layers are copied shallowly; pixels are replaced, not mutated)."""
        import copy
        self._undo.append([copy.copy(l) for l in self.layers])
        self._undo = self._undo[-30:]

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.layers = self._undo.pop()
        return True

    def add(self, layer: Layer, index: int | None = None) -> Layer:
        if layer.pixels.shape[:2] != (self.height, self.width):
            layer.pixels = cv2.resize(layer.pixels, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self.layers.insert(len(self.layers) if index is None else index, layer)
        return layer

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
            rgb = apply_adjustments(l.rgb, l.adjust).astype(np.float32) / 255
            alpha = (l.pixels[..., 3].astype(np.float32) / 255) * l.opacity
            if l.mask is not None:
                alpha = alpha * l.mask
            mixed = blend(out, rgb, l.blend)
            out = out * (1 - alpha[..., None]) + mixed * alpha[..., None]
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)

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
            meta["layers"].append({"id": l.id, "name": l.name, "visible": l.visible, "opacity": l.opacity,
                                   "blend": l.blend, "mask": l.mask is not None, "adjust": l.adjust.__dict__,
                                   "meta": l.meta})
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
            d.layers.append(Layer(m["name"], px, m["visible"], m["opacity"], m["blend"], mask,
                                  Adjustments(**m["adjust"]), m["meta"], m["id"]))
        return d
