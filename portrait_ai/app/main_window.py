"""PortraitAI Studio: a layered photo editor and simple video editor with the AI built in.

Run:  python -m portrait_ai.app
"""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout,
    QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QStatusBar, QTabWidget, QVBoxLayout, QWidget,
)

from .document import BLEND_MODES, Adjustments, Document, Layer
from .player import Player, Segment
from .timeline import Clip, Timeline, probe


REPO_URL = "https://github.com/yunyu97/portraitai-studio"


def stems_available() -> bool:
    """Stem separation needs PyTorch + Demucs, which the downloadable builds leave out (size)."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "demucs"))


ABOUT_TEXT = f"""<h3>PortraitAI Studio {{version}}</h3>
<p>Local, anatomy-aware photo and video editing. Everything runs on your computer;
nothing is uploaded.</p>
<p><b>Free for personal, non-commercial use only.</b> The learned models were trained on
datasets licensed for non-commercial use: RAVDESS (Livingstone &amp; Russo 2018, CC BY-NC-SA 4.0),
LibreFace action-unit labels (USC Research License), and FFHQ / FFHQR
(NVIDIA, CC BY-NC-SA 4.0; Shafaei et al. 2021).</p>
<p>Face and segmentation models: Google MediaPipe (Apache-2.0). Video and audio: FFmpeg
(LGPL/GPL), Qt / PySide6 (LGPL), librosa (ISC), ONNX Runtime (MIT).</p>
<p>Source code and build instructions: <a href="{REPO_URL}">{REPO_URL}</a></p>
<p>The PortraitAI Studio name and logo © 2026 yunyu97. All rights reserved.</p>"""


def to_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# ------------------------------------------------------------------ background work
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(str)


_LIVE_JOBS: set = set()   # Python must keep a reference, or PySide may collect the runnable early


class Job(QRunnable):
    """Run fn(progress) in a worker thread; results come back on the UI thread."""
    def __init__(self, fn):
        super().__init__()
        self.setAutoDelete(False)
        self.fn, self.signals = fn, _Signals()
        _LIVE_JOBS.add(self)
        self.signals.done.connect(lambda _: _LIVE_JOBS.discard(self))
        self.signals.failed.connect(lambda _: _LIVE_JOBS.discard(self))

    @Slot()
    def run(self):
        try:
            self.signals.done.emit(self.fn(self.signals.progress.emit))
        except Exception:
            self.signals.failed.emit(traceback.format_exc())


def slider(lo=-100, hi=100, val=0) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    return s


# ------------------------------------------------------------------ canvas
class Canvas(QGraphicsView):
    """Image view. Tools: 'pan' (drag scrolls, wheel zooms), 'move' and 'crop' (drags are
    reported in image pixel coordinates through pressed / dragged / released)."""
    pressed = Signal(float, float)
    dragged = Signal(float, float)
    released = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.item = QGraphicsPixmapItem()
        self.scene_.addItem(self.item)
        self.outline = self._rect_item(QColor(0, 200, 255), None)
        self.crop_rect = self._rect_item(QColor(255, 210, 0), QColor(255, 210, 0, 45))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(Qt.darkGray)
        self._down = False
        self.set_mode("pan")

    def _rect_item(self, color, fill):
        it = QGraphicsRectItem()
        pen = QPen(color, 2, Qt.DashLine)
        pen.setCosmetic(True)                       # same width at any zoom
        it.setPen(pen)
        if fill is not None:
            it.setBrush(fill)
        it.setZValue(10)
        it.hide()
        self.scene_.addItem(it)
        return it

    def set_mode(self, mode: str):
        self.mode = mode
        self.setDragMode(QGraphicsView.ScrollHandDrag if mode == "pan" else QGraphicsView.NoDrag)
        if mode == "pan":
            self.viewport().unsetCursor()
        else:
            self.viewport().setCursor(Qt.SizeAllCursor if mode == "move" else Qt.CrossCursor)

    def show_rect(self, item, rect):
        if rect is None:
            item.hide()
        else:
            item.setRect(QRectF(*rect))
            item.show()

    def show_rgb(self, rgb: np.ndarray, fit: bool = False):
        self.item.setPixmap(QPixmap.fromImage(to_qimage(rgb)))
        self.scene_.setSceneRect(self.item.boundingRect())
        if fit:
            self.fit()

    def fit(self):
        self.fitInView(self.item, Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)

    def _xy(self, e):
        p = self.mapToScene(e.position().toPoint())
        return p.x(), p.y()

    def mousePressEvent(self, e):
        if self.mode != "pan" and e.button() == Qt.LeftButton:
            self._down = True
            self.pressed.emit(*self._xy(e))
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._down:
            self.dragged.emit(*self._xy(e))
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._down:
            self._down = False
            self.released.emit(*self._xy(e))
            return
        super().mouseReleaseEvent(e)


# ------------------------------------------------------------------ photo tab
AI_SLIDERS = [  # key, label, lo, hi (in 1/100)
    ("retouch", "Skin retouch", 0, 100), ("pro_retouch", "Pro retouch (learned)", 0, 100),
    ("smile", "Smile (AU12)", -100, 100), ("brows", "Brows up (AU1+2)", -100, 100),
    ("frown", "Frown (AU4)", 0, 100), ("eyes_open", "Eyes wider (AU5)", 0, 100),
    ("slim", "Slim jaw", 0, 100), ("eyes", "Eye clarity", 0, 100), ("teeth", "Teeth whitening", 0, 100),
    ("bg_blur", "Background blur", 0, 100),
]
ASPECTS = {"Free": None, "Same as canvas": "canvas", "Same as selected photo": "layer", "1:1 square": 1.0,
           "4:5 portrait": 0.8, "5:4": 1.25, "2:3 portrait": 2 / 3, "3:2": 1.5, "9:16 story": 9 / 16, "16:9": 16 / 9}
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)"


def read_rgb(path: str) -> np.ndarray:
    data = np.fromfile(path, np.uint8)                 # works with non-ASCII Windows paths
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def layer_icon(l: Layer, size: int = 44) -> QIcon:
    px = l.source if l.is_photo else l.pixels
    h, w = px.shape[:2]
    s = size / max(h, w)
    small = np.ascontiguousarray(cv2.resize(px, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))
    img = QImage(small.data, small.shape[1], small.shape[0], 4 * small.shape[1], QImage.Format_RGBA8888).copy()
    return QIcon(QPixmap.fromImage(img))


class PhotoTab(QWidget):
    status = Signal(str)

    def __init__(self, pool: QThreadPool):
        super().__init__()
        self.pool = pool
        self.doc: Document | None = None
        self._editors: dict[str, object] = {}
        self._updating = False
        self._crop = None            # (x, y, w, h) on the canvas
        self._drag = None
        self._redraw_pending = False

        # ---- canvas + tools
        self.canvas = Canvas()
        self.canvas.pressed.connect(self._press)
        self.canvas.dragged.connect(self._drag_to)
        self.canvas.released.connect(self._release)
        tools = QHBoxLayout()
        self.tool_btns = {}
        group = QButtonGroup(self)
        for key, text, tip in (("pan", "Pan / zoom", "Drag to scroll, mouse wheel to zoom"),
                               ("move", "Move layer", "Drag the selected photo layer on the canvas"),
                               ("crop", "Crop", "Drag a rectangle, then press Apply crop")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            self.tool_btns[key] = b
            tools.addWidget(b)
        self.tool_btns["pan"].setChecked(True)
        fit_btn = QPushButton("Fit view")
        fit_btn.clicked.connect(self.canvas.fit)
        tools.addStretch()
        tools.addWidget(fit_btn)
        self.compare = QPushButton("Hold to compare with original")
        self.compare.pressed.connect(lambda: self._show_original(True))
        self.compare.released.connect(lambda: self._show_original(False))
        self.changes = QPushButton("Hold to show what the selected AI layer changed")
        self.changes.pressed.connect(lambda: self._show_changes(True))
        self.changes.released.connect(lambda: self._show_changes(False))
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addLayout(tools)
        lv.addWidget(self.canvas)
        hb = QHBoxLayout()
        hb.addWidget(self.compare)
        hb.addWidget(self.changes)
        lv.addLayout(hb)

        # ---- layers
        self.layers = QListWidget()
        self.layers.setIconSize(QSize(44, 44))
        self.layers.setMaximumHeight(190)
        self.layers.currentRowChanged.connect(self._select_layer)
        self.layers.itemChanged.connect(self._layer_checked)
        lbtn = QHBoxLayout()
        for text, fn in (("Add photos", self.add_image_layer), ("Duplicate", self._dup), ("Delete", self._delete),
                         ("Up", lambda: self._move(1)), ("Down", lambda: self._move(-1))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            lbtn.addWidget(b)
        self.opacity = slider(0, 100, 100)
        self.opacity.valueChanged.connect(self._layer_props)
        self.blend = QComboBox()
        self.blend.addItems(BLEND_MODES)
        self.blend.currentTextChanged.connect(self._layer_props)
        lay_box = QGroupBox("Layers (top of list = top layer)")
        lf = QVBoxLayout(lay_box)
        lf.addWidget(self.layers)
        lf.addLayout(lbtn)
        f = QFormLayout()
        f.addRow("Opacity", self.opacity)
        f.addRow("Blend", self.blend)
        lf.addLayout(f)

        # ---- position / size of the selected photo layer
        self.tr_box = QGroupBox("Position and size of the selected photo")
        tf = QFormLayout(self.tr_box)
        self.tx_spin, self.ty_spin = QSpinBox(), QSpinBox()
        for sp in (self.tx_spin, self.ty_spin):
            sp.setRange(-100000, 100000)
            sp.setSuffix(" px")
            sp.valueChanged.connect(self._spin_pos)
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(1, 2000)
        self.scale_spin.setDecimals(1)
        self.scale_spin.setSuffix(" %")
        self.scale_spin.valueChanged.connect(self._spin_scale)
        pos = QHBoxLayout()
        pos.addWidget(QLabel("X")); pos.addWidget(self.tx_spin); pos.addWidget(QLabel("Y")); pos.addWidget(self.ty_spin)
        tf.addRow("Position", pos)
        tf.addRow("Size", self.scale_spin)
        tb = QHBoxLayout()
        for text, fn in (("Fit canvas", lambda: self._fit("fit")), ("Fill canvas", lambda: self._fit("fill")),
                         ("100 %", lambda: self._scale_to(1.0))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            tb.addWidget(b)
        tf.addRow(tb)

        # ---- crop
        crop_box = QGroupBox("Crop")
        cv_ = QVBoxLayout(crop_box)
        self.crop_aspect = QComboBox()
        self.crop_aspect.addItems(list(ASPECTS))
        self.crop_aspect.currentTextChanged.connect(self._aspect_changed)
        self.crop_layer_only = QCheckBox("Crop only the selected layer (canvas keeps its size)")
        self.crop_info = QLabel("Choose the Crop tool, then drag a rectangle on the image. Drag inside it to move it.")
        self.crop_info.setWordWrap(True)
        cf = QFormLayout()
        cf.addRow("Aspect ratio", self.crop_aspect)
        cv_.addLayout(cf)
        cv_.addWidget(self.crop_layer_only)
        cv_.addWidget(self.crop_info)
        cb = QHBoxLayout()
        self.crop_apply = QPushButton("Apply crop")
        self.crop_apply.clicked.connect(self.apply_crop)
        self.crop_apply.setEnabled(False)
        sel_all = QPushButton("Select all")
        sel_all.clicked.connect(self._crop_all)
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self._set_crop(None))
        for b in (self.crop_apply, sel_all, clear):
            cb.addWidget(b)
        cv_.addLayout(cb)

        # ---- adjustments of the selected layer
        self.adj = {}
        adj_box = QGroupBox("Adjust selected layer")
        af = QFormLayout(adj_box)
        for k in Adjustments().__dict__:
            lo = 0 if k in ("sharpen", "blur") else -100
            s = slider(lo, 100, 0)
            s.sliderReleased.connect(self._adjust_changed)
            self.adj[k] = s
            af.addRow(k.capitalize(), s)

        # ---- AI panel
        ai_box = QGroupBox("AI (applied as a new layer)")
        av = QVBoxLayout(ai_box)
        aform = QFormLayout()
        self.ai_target = QComboBox()
        self.ai_target.addItems(["Selected layer only", "Everything visible up to the selected layer"])
        self.ai_target.setToolTip("Selected layer only: each photo is edited on its own, whatever is above or below it.")
        aform.addRow("AI edits", self.ai_target)
        self.ai_faces = QComboBox()
        self.ai_faces.addItems(["All faces in the photo", "Largest face only"])
        aform.addRow("Faces", self.ai_faces)
        self.ai = {}
        for key, label, lo, hi in AI_SLIDERS:
            s = slider(lo, hi, 0)
            self.ai[key] = s
            aform.addRow(label, s)
        self.genuine = QCheckBox("Genuine smile (add cheek raise, AU6)"); self.genuine.setChecked(True)
        self.keep_lines = QCheckBox("Keep expression lines when retouching"); self.keep_lines.setChecked(True)
        self.keep_moles = QCheckBox("Keep moles and freckles"); self.keep_moles.setChecked(True)
        self.intensify = QComboBox()
        self.intensify.addItems(["(none)", "happiness", "sadness", "surprise", "fear", "anger", "disgust"])
        self.intensify_amt = slider(0, 100, 40)
        aform.addRow("Intensify emotion", self.intensify)
        aform.addRow("  amount", self.intensify_amt)
        av.addLayout(aform)
        for w in (self.genuine, self.keep_lines, self.keep_moles):
            av.addWidget(w)
        row = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze face"); self.analyze_btn.clicked.connect(self.analyze)
        self.apply_btn = QPushButton("Apply AI edit"); self.apply_btn.clicked.connect(self.apply_ai)
        row.addWidget(self.analyze_btn); row.addWidget(self.apply_btn)
        av.addLayout(row)
        self.report = QPlainTextEdit(); self.report.setReadOnly(True); self.report.setMinimumHeight(170)
        av.addWidget(self.report)

        side = QWidget()
        sv = QVBoxLayout(side)
        for w in (lay_box, self.tr_box, crop_box, adj_box, ai_box):
            sv.addWidget(w)
        scroll = QScrollArea(); scroll.setWidget(side); scroll.setWidgetResizable(True); scroll.setMinimumWidth(470)
        split = QSplitter(); split.addWidget(left); split.addWidget(scroll)
        split.setStretchFactor(0, 3); split.setSizes([900, 480])
        QVBoxLayout(self).addWidget(split)
        self.tr_box.setEnabled(False)

    # ---- document ----
    def open_image(self, path: str):
        rgb = read_rgb(path)
        self.doc = Document(rgb.shape[1], rgb.shape[0])
        self.doc.add(Layer.photo(Path(path).stem, rgb))
        self._editors.clear()
        self._set_crop(None)
        self.refresh(fit=True)
        self.status.emit(f"Opened {path}")

    def new_canvas(self, width: int, height: int, color=(255, 255, 255)):
        self.doc = Document(width, height)
        self.doc.add(Layer.from_rgb("Background", np.full((height, width, 3), color, np.uint8)))
        self._set_crop(None)
        self.refresh(fit=True)
        self.status.emit(f"New {width}x{height} canvas: use Add photos to place pictures on it")

    def refresh(self, fit=False, select: str | None = None):
        if not self.doc:
            return
        keep = select or (self.current().id if self.current() else None)
        self._updating = True
        self.layers.clear()
        for l in reversed(self.doc.layers):                       # top layer first in the list
            it = QListWidgetItem(layer_icon(l), l.name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if l.visible else Qt.Unchecked)
            it.setData(Qt.UserRole, l.id)
            self.layers.addItem(it)
        row = next((r for r in range(self.layers.count()) if self.layers.item(r).data(Qt.UserRole) == keep), 0)
        self.layers.setCurrentRow(row)
        self._updating = False
        self._select_layer(row)
        self.canvas.show_rgb(self.doc.composite(), fit=fit)

    def current(self) -> Layer | None:
        it = self.layers.currentItem()
        if not it or not self.doc:
            return None
        try:
            return self.doc.layer(it.data(Qt.UserRole))
        except StopIteration:
            return None

    def _redraw(self):
        self._redraw_pending = False
        if self.doc:
            self.canvas.show_rgb(self.doc.composite())
            self._update_outline()

    def _schedule_redraw(self):
        if not self._redraw_pending:                 # at most ~30 redraws a second while dragging
            self._redraw_pending = True
            QTimer.singleShot(30, self._redraw)

    def _show_original(self, on: bool):
        if self.doc:
            self.canvas.show_rgb(self.doc.layers[0].rgb if on else self.doc.composite())

    def _show_changes(self, on: bool):
        """Highlight in magenta every pixel the selected layer changes (subtle edits are easy to miss)."""
        if not self.doc:
            return
        now = self.doc.composite()
        if not on:
            self.canvas.show_rgb(now)
            return
        l = self.current()
        others = [x for x in self.doc.layers if l is None or x.id != l.id]
        before = self.doc.composite(others) if others else self.doc.layers[0].rgb
        diff = np.abs(now.astype(int) - before.astype(int)).max(2)
        out = (now * 0.35 + 90).astype(np.uint8)
        strength = np.clip(diff / 12.0, 0, 1)[..., None]
        out = (out * (1 - strength) + np.array([255, 0, 200]) * strength).astype(np.uint8)
        self.canvas.show_rgb(out)
        n = int((diff > 2).sum())
        self.status.emit(f"{n:,} pixels changed by the selected layer ({100 * n / diff.size:.2f}% of the image)"
                         if n else "The selected layer changes nothing visible")

    def _select_layer(self, _row):
        l = self.current()
        if l is None:
            return
        self._updating = True
        self.opacity.setValue(int(l.opacity * 100)); self.blend.setCurrentText(l.blend)
        for k, s in self.adj.items():
            s.setValue(int(getattr(l.adjust, k) * 100))
        self._sync_transform(l)
        self._updating = False
        if l.meta.get("report"):
            self.report.setPlainText(l.meta["report"])
        self._update_outline()

    def _sync_transform(self, l: Layer):
        self.tr_box.setEnabled(l.is_photo)
        old, self._updating = self._updating, True
        self.tx_spin.setValue(int(round(l.tx))); self.ty_spin.setValue(int(round(l.ty)))
        self.scale_spin.setValue(l.scale * 100)
        self._updating = old

    def _update_outline(self):
        l = self.current()
        show = l is not None and l.is_photo and self.canvas.mode in ("move", "crop") and len(self.doc.layers) > 1
        self.canvas.show_rect(self.canvas.outline, l.bounds() if show else None)

    def _layer_checked(self, item):
        if self._updating or not self.doc:
            return
        self.doc.layer(item.data(Qt.UserRole)).visible = item.checkState() == Qt.Checked
        self.canvas.show_rgb(self.doc.composite())

    def _layer_props(self, *_):
        l = self.current()
        if self._updating or l is None:
            return
        l.opacity, l.blend = self.opacity.value() / 100, self.blend.currentText()
        self.canvas.show_rgb(self.doc.composite())

    def _adjust_changed(self):
        l = self.current()
        if l is None:
            return
        self.doc.snapshot()
        l.adjust = Adjustments(**{k: s.value() / 100 for k, s in self.adj.items()})
        self.canvas.show_rgb(self.doc.composite())

    def add_image_layer(self, paths=None):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, "Add photos as layers", "", IMAGE_FILTER)
        paths = list(paths or [])
        if not paths:
            return
        if not self.doc:
            self.open_image(paths.pop(0))
        if not paths:
            return
        self.doc.snapshot()
        new = None
        for p in paths:
            new = self.doc.add(Layer.photo(Path(p).stem, read_rgb(p)))
            self.doc.fit(new.id, "fit")
        self.refresh(select=new.id)
        self.status.emit(f"Added {len(paths)} photo layer(s). Use Move layer or the Position and size box to place them.")

    def _dup(self):
        if self.current():
            self.doc.snapshot()
            d = self.doc.duplicate(self.current().id)
            self.refresh(select=d.id)

    def _delete(self):
        if self.current() and len(self.doc.layers) > 1:
            self.doc.snapshot(); self.doc.remove(self.current().id); self.refresh()

    def _move(self, d):
        if self.current():
            lid = self.current().id
            self.doc.snapshot(); self.doc.move(lid, d); self.refresh(select=lid)

    def undo(self):
        if self.doc and self.doc.undo():
            self._set_crop(None)
            self.refresh(fit=True)

    # ---- tools: move and crop ----
    def set_tool(self, key: str):
        self.tool_btns[key].setChecked(True)
        self.canvas.set_mode(key)
        if key != "crop":
            self._set_crop(None)
        self._update_outline()
        self.status.emit({"pan": "Pan / zoom: drag to scroll, mouse wheel to zoom",
                          "move": "Move layer: drag the selected photo",
                          "crop": "Crop: drag a rectangle, then press Apply crop"}[key])

    def _press(self, x, y):
        if not self.doc:
            return
        if self.canvas.mode == "crop":
            r = self._crop
            inside = r and r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3]
            self._drag = ("crop-move", x, y, r) if inside else ("crop-new", x, y, None)
        elif self.canvas.mode == "move":
            l = self.current()
            if l is None or not l.is_photo:
                self.status.emit("Select a photo layer in the list to move it")
                self._drag = None
                return
            self.doc.snapshot()
            self._drag = ("move", x, y, (l.tx, l.ty))

    def _drag_to(self, x, y):
        if not self._drag or not self.doc:
            return
        kind, x0, y0, start = self._drag
        if kind == "crop-new":
            self._set_crop(self._aspect_rect(x0, y0, x, y))
        elif kind == "crop-move":
            W, H = self.doc.width, self.doc.height
            nx = float(np.clip(start[0] + x - x0, 0, W - start[2]))
            ny = float(np.clip(start[1] + y - y0, 0, H - start[3]))
            self._set_crop((nx, ny, start[2], start[3]))
        elif kind == "move":
            l = self.current()
            self.doc.set_transform(l.id, start[0] + x - x0, start[1] + y - y0)
            self._sync_transform(l)
            self._schedule_redraw()

    def _release(self, x, y):
        if self._drag:
            self._drag_to(x, y)
            if self._drag[0] == "move":
                self._redraw()
            elif self._crop and (self._crop[2] < 2 or self._crop[3] < 2):
                self._set_crop(None)
        self._drag = None

    def _ratio(self):
        v = ASPECTS[self.crop_aspect.currentText()]
        if v == "canvas":
            return self.doc.width / self.doc.height
        if v == "layer":
            l = self.current()
            x, y, w, h = l.bounds() if l is not None else (0, 0, self.doc.width, self.doc.height)
            return w / h
        return v

    def _aspect_rect(self, x0, y0, x1, y1):
        W, H = self.doc.width, self.doc.height
        x0, y0 = float(np.clip(x0, 0, W)), float(np.clip(y0, 0, H))
        x1, y1 = float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H))
        dx, dy = x1 - x0, y1 - y0
        ratio = self._ratio()
        if ratio:
            w, h = abs(dx), abs(dy)
            if w > h * ratio:
                w = h * ratio
            else:
                h = w / ratio
            dx, dy = (w if dx >= 0 else -w), (h if dy >= 0 else -h)
        return (min(x0, x0 + dx), min(y0, y0 + dy), abs(dx), abs(dy))

    def _aspect_changed(self, *_):
        if not self._crop or not self.doc:
            return
        x, y, w, h = self._crop
        ratio = self._ratio()
        if ratio:                                           # largest rectangle of the new shape inside the old one
            nw, nh = (h * ratio, h) if w > h * ratio else (w, w / ratio)
            self._set_crop((x + (w - nw) / 2, y + (h - nh) / 2, nw, nh))

    def _crop_all(self):
        if not self.doc:
            return
        self.set_tool("crop")
        W, H = self.doc.width, self.doc.height
        ratio = self._ratio()
        if not ratio:
            self._set_crop((0.0, 0.0, float(W), float(H)))
        else:
            w, h = (H * ratio, H) if W > H * ratio else (W, W / ratio)
            self._set_crop(((W - w) / 2, (H - h) / 2, w, h))

    def _set_crop(self, rect):
        self._crop = rect
        self.canvas.show_rect(self.canvas.crop_rect, rect)
        self.crop_apply.setEnabled(rect is not None)
        if rect is None:
            self.crop_info.setText("Choose the Crop tool, then drag a rectangle on the image. Drag inside it to move it.")
        else:
            x, y, w, h = (int(round(v)) for v in rect)
            self.crop_info.setText(f"Selection: {w} x {h} px at ({x}, {y})")

    def apply_crop(self):
        if not self.doc or not self._crop:
            return
        x, y, w, h = (int(round(v)) for v in self._crop)
        if w < 2 or h < 2:
            return
        l = self.current()
        only_layer = self.crop_layer_only.isChecked() and l is not None
        self.doc.snapshot()
        try:
            if only_layer:
                self.doc.crop_layer(l.id, x, y, w, h)
            else:
                self.doc.crop(x, y, w, h)
        except ValueError as e:
            self.doc.undo()
            QMessageBox.warning(self, "Crop", str(e))
            return
        self._set_crop(None)
        self.refresh(fit=not only_layer)
        self.status.emit(f"Cropped {'layer ' + l.name if only_layer else 'image'} to {w} x {h} px")

    # ---- position / size ----
    def _spin_pos(self, *_):
        l = self.current()
        if self._updating or l is None or not l.is_photo:
            return
        self.doc.snapshot()
        self.doc.set_transform(l.id, self.tx_spin.value(), self.ty_spin.value())
        self._redraw()

    def _spin_scale(self, *_):
        l = self.current()
        if self._updating or l is None or not l.is_photo:
            return
        self._scale_to(self.scale_spin.value() / 100)

    def _scale_to(self, s):
        l = self.current()
        if l is None or not l.is_photo:
            return
        self.doc.snapshot()
        self.doc.scale_about_center(l.id, s)
        self._sync_transform(l)
        self._redraw()

    def _fit(self, mode):
        l = self.current()
        if l is None or not l.is_photo:
            return
        self.doc.snapshot()
        self.doc.fit(l.id, mode)
        self._sync_transform(l)
        self._redraw()

    # ---- AI ----
    def recipe(self):
        from ..edits.editor import EditRecipe
        v = {k: s.value() / 100 for k, s in self.ai.items()}
        expr = {}
        if v["brows"]:
            expr.update(AU1=v["brows"], AU2=v["brows"])
        if v["frown"]:
            expr["AU4"] = v["frown"]
        if v["eyes_open"]:
            expr["AU5"] = v["eyes_open"]
        intens = self.intensify.currentText()
        return EditRecipe(retouch=v["retouch"], pro_retouch=v["pro_retouch"], remove_dark_spots=not self.keep_moles.isChecked(),
                          keep_expression=0.85 if self.keep_lines.isChecked() else 0.0, smile=v["smile"],
                          genuine=self.genuine.isChecked(), expression=expr,
                          intensify=None if intens == "(none)" else intens, intensify_amount=self.intensify_amt.value() / 100,
                          slim=v["slim"], eyes=v["eyes"], teeth=v["teeth"], bg_blur=v["bg_blur"])

    def _ai_input(self, l: Layer):
        """What the AI edits: the selected photo at its own resolution, the selected layer's pixels,
        or the merged image up to the selected layer."""
        if self.ai_target.currentIndex() == 0:
            if l.is_photo:
                return l.source[..., :3].copy(), "photo"
            return l.rgb.copy(), "layer"
        return self.doc.flatten_below(l.id), "merged"

    def _editor_for(self, rgb, layer: Layer | None = None, kind: str = "merged"):
        from ..edits.editor import GroupEditor
        max_faces = 12 if self.ai_faces.currentIndex() == 0 else 1
        key = str(hash(rgb[::16, ::16].tobytes())) + str(rgb.shape) + str(max_faces)
        if key not in self._editors:
            try:
                self._editors = {key: GroupEditor(rgb, max_faces)}   # keep one cached analysis
            except ValueError as e:
                if "No face" not in str(e) or layer is None:
                    raise
                where = (f"the merged image up to layer '{layer.name}'" if kind == "merged"
                         else f"layer '{layer.name}'")
                hint = ("Select the layer that shows the face in the Layers list, or set "
                        "'AI edits' to 'Everything visible up to the selected layer'."
                        if kind != "merged" else "Make sure the face is visible and not tiny in the frame.")
                raise ValueError(f"No face found in {where}. {hint}") from None
        return self._editors[key]

    def analyze(self):
        l = self.current()
        if l is None:
            return
        rgb, kind = self._ai_input(l)

        def work(progress):
            from .. import anatomy
            ed = self._editor_for(rgb, l, kind)
            emo = anatomy.emotions(anatomy.action_units(ed.face.blendshapes))
            lines = [f"LAYER: {l.name}   FACES FOUND: {ed.n_faces}"]
            if ed.n_faces > 1:
                for n, (_, pe) in enumerate(ed.parts, 1):
                    e = anatomy.emotions(anatomy.action_units(pe.face.blendshapes))
                    top = sorted(e.items(), key=lambda kv: -kv[1])[:2]
                    g_ = anatomy.smile_genuineness(pe.aus)
                    lines.append(f"  face {n}: " + ", ".join(f"{k} {v:.2f}" for k, v in top)
                                 + (f", smile genuineness {g_:.0%}" if g_ is not None else ""))
                lines.append("LARGEST FACE IN DETAIL:")
            lines.append("EMOTION: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(emo.items(), key=lambda kv: -kv[1])[:4]))
            g = anatomy.smile_genuineness(ed.aus)
            if g is not None:
                lines.append(f"Smile genuineness (AU6/AU12): {g:.0%}")
            lines.append("ACTIVE MUSCLES:")
            for code, (r, lft) in sorted(ed.aus.items(), key=lambda kv: -max(kv[1]))[:8]:
                if max(r, lft) < 0.05:
                    break
                au = anatomy.ACTION_UNITS[code]
                ms = ", ".join(anatomy.MUSCLES[m].latin for m in au.muscles) or "relaxation"
                lines.append(f"  {code} {au.name}: R {r:.2f} / L {lft:.2f}  ({ms})")
            return "\n".join(lines)
        self._run(work, lambda text: self.report.setPlainText(text), "Analyzing face...")

    def apply_ai(self):
        l = self.current()
        if l is None:
            return
        rgb, kind = self._ai_input(l)
        recipe = self.recipe()

        def work(progress):
            ed = self._editor_for(rgb, l, kind)
            return ed.edit(recipe)

        def done(res):
            self.doc.snapshot()
            parts = [k for k, s in self.ai.items() if s.value()] + ([self.intensify.currentText()] if self.intensify.currentIndex() else [])
            name = "AI: " + (", ".join(parts) or "no change") + ("" if kind == "merged" else f" ({l.name})")
            meta = {"recipe": res.report["recipe"], "report": format_report(res.report)}
            if kind == "photo":            # same photo, same place: follows the original when moved or cropped
                img = np.concatenate([res.image, l.source[..., 3:]], 2)
                new = Layer.photo(name, img, meta={**meta, "parent": l.id}, tx=l.tx, ty=l.ty, scale=l.scale)
            elif kind == "layer":
                new = Layer(name, np.concatenate([res.image, l.pixels[..., 3:]], 2), meta={**meta, "parent": l.id})
            else:
                new = Layer.from_rgb(name, res.image, meta=meta)
            self.doc.add(new, self.doc.index_of(l.id) + 1)
            self.refresh(select=new.id)
            self.report.setPlainText(new.meta["report"])
        self._run(work, done, "Applying AI edit...")

    def _run(self, fn, on_done, msg):
        self.apply_btn.setEnabled(False); self.analyze_btn.setEnabled(False)
        self.status.emit(msg)
        job = Job(fn)

        def finish(r):
            self.apply_btn.setEnabled(True); self.analyze_btn.setEnabled(True)
            self.status.emit("Done")
            on_done(r)

        def fail(tb):
            self.apply_btn.setEnabled(True); self.analyze_btn.setEnabled(True)
            self.status.emit("Failed")
            last = tb.strip().splitlines()[-1] if tb else "error"
            QMessageBox.warning(self, "AI edit failed", last.split(": ", 1)[-1] if last.startswith("ValueError") else last)
        job.signals.done.connect(finish); job.signals.failed.connect(fail)
        self.pool.start(job)


def format_report(rep: dict) -> str:
    """Verification text. For group photos: a line per face, then the largest face in detail."""
    lines = []
    if rep.get("n_faces"):
        n = rep["n_faces"]
        lines.append(f"Faces edited: {n}.  Pixels changed: {rep.get('changed_pixels', 0):,} "
                     "(hold 'show what the selected AI layer changed' to see them)")
        if n > 1:
            for i, fr in enumerate(rep.get("per_face", []), 1):
                req = fr.get("verify", {}).get("requested", {})
                bits = [f"{c} {'OK' if d['ok'] else 'not visible'}" for c, d in req.items()]
                asked = rep.get("au_asked", {})
                capped = [c for c, a in fr.get("au_requested", {}).items()
                          if abs(asked.get(c, 0)) > 0.02 and abs(a) < 0.5 * abs(asked[c])]
                lines.append(f"  face {i}: " + (", ".join(bits) if bits else "retouch / colour only")
                             + (f"  (limited: {', '.join(capped)} already near its natural maximum)" if capped else ""))
            lines.append("Largest face in detail:")
    v = rep.get("verify", {})
    for code, d in v.get("requested", {}).items():
        sd = f"{d['anatomy_sd']:+.2f} SD" if d.get("anatomy_sd") is not None else "n/a"
        lines.append(f"{code}: asked {d['asked']:+.2f}, anatomy moved {sd}, tracker "
                     f"{d['before']:.2f}->{d['after']:.2f}  {'OK' if d['ok'] else 'NOT VISIBLE'}")
    if v.get("drift"):
        lines.append("Other muscles that changed: " + ", ".join(f"{k} {x:+.2f}" for k, x in v["drift"].items()))
    if "retouch" in rep:
        r = rep["retouch"]
        lines.append(f"Retouch: {r.get('blemishes', 0)} spots removed, skin texture kept {r['texture_kept']:.0%}")
    if "pro_retouch" in rep:
        lines.append(f"Pro retouch (learned): {rep['pro_retouch']}")
    if "outside_face_max_change" in v:
        lines.append(f"Pixels outside the faces changed by at most {v['outside_face_max_change']}")
    asked, given = rep.get("au_asked", {}), rep.get("au_requested", {})
    limited = [c for c, a in asked.items() if abs(a) > 0.02 and abs(given.get(c, 0)) < 0.5 * abs(a)]
    if limited:
        lines.append(f"Note: {', '.join(limited)} limited: the muscle is already near its natural range limit "
                     "on this face (edits never go past what real muscles can do).")
    return "\n".join(lines) or "No muscle edits requested."


# ------------------------------------------------------------------ video tab
class VideoTab(QWidget):
    status = Signal(str)

    def __init__(self, pool: QThreadPool, photo: PhotoTab):
        super().__init__()
        self.pool, self.photo = pool, photo
        self.tl = Timeline()
        self.last_render: str | None = None
        self._render_had_ai = False
        self.player = Player()
        self.play_mode = QComboBox()
        self.play_mode.addItems(["Selected clip (In to Out)", "Whole timeline, with music", "Rendered video"])
        self.play_mode.model().item(2).setEnabled(False)
        self.play_mode.currentIndexChanged.connect(lambda _: self._load_player())
        set_in = QPushButton("Set In here"); set_in.clicked.connect(lambda: self._mark("in"))
        set_out = QPushButton("Set Out here"); set_out.clicked.connect(lambda: self._mark("out"))
        for b, tip in ((set_in, "Trim the clip so it starts at the playhead"),
                       (set_out, "Trim the clip so it ends at the playhead")):
            b.setToolTip(tip)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Play")); prow.addWidget(self.play_mode, 1); prow.addWidget(set_in); prow.addWidget(set_out)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        lv.addLayout(prow); lv.addWidget(self.player, 1)
        sc = QShortcut(QKeySequence(Qt.Key_Space), self, context=Qt.WidgetWithChildrenShortcut)
        sc.activated.connect(self.player.toggle)

        self.clips = QListWidget(); self.clips.currentRowChanged.connect(self._select_clip)
        cb = QHBoxLayout()
        for text, fn in (("Add clips", self.add_clips), ("Remove", self._remove), ("Up", lambda: self._move(-1)),
                         ("Down", lambda: self._move(1))):
            b = QPushButton(text); b.clicked.connect(fn); cb.addWidget(b)
        self.in_s, self.out_s = QDoubleSpinBox(), QDoubleSpinBox()
        for s in (self.in_s, self.out_s):
            s.setDecimals(2); s.setSingleStep(0.1); s.setMaximum(36000); s.editingFinished.connect(self._trim_changed)
        self.use_ai = QPushButton("Use the Photo tab's AI settings for this clip"); self.use_ai.clicked.connect(self._set_recipe)
        self.clear_ai = QPushButton("No AI on this clip"); self.clear_ai.clicked.connect(self._clear_recipe)
        clip_box = QGroupBox("Clips (in order)")
        cv = QVBoxLayout(clip_box); cv.addWidget(self.clips); cv.addLayout(cb)
        cf = QFormLayout(); cf.addRow("In (s)", self.in_s); cf.addRow("Out (s)", self.out_s); cv.addLayout(cf)
        cv.addWidget(self.use_ai); cv.addWidget(self.clear_ai)

        music_box = QGroupBox("Music")
        mv = QVBoxLayout(music_box)
        self.music_label = QLabel("No music")
        mb = QHBoxLayout()
        for text, fn in (("Choose music", self.choose_music), ("Analyze", self.analyze_music),
                         ("Snap cuts to beats", self.snap), ("Separate stems", self.stems)):
            b = QPushButton(text); b.clicked.connect(fn); mb.addWidget(b)
        self.music_level, self.duck = slider(-30, 0, -8), slider(-30, 0, -12)
        self.music_level.valueChanged.connect(lambda v: self.player.set_music_gain(10 ** (v / 20)))
        self.mix_mode = QComboBox()
        self.mix_mode.addItems(["Background music (dips under speech)", "Beat-matched with the clips' own sound"])
        self.mix_mode.setToolTip("Beat-matched: for clips with their own music (e.g. a guitar). The song is lined up "
                                 "with the clips' beat, and nothing is lowered.")
        self.tempo_mode = QComboBox()
        self.tempo_mode.addItems(["Stretch the song to the clips' tempo", "Keep the song's tempo, line up the beats"])
        self.match_btn = QPushButton("Match beats")
        self.match_btn.setToolTip("Line the song up with the clips' beat now, so the timeline preview plays it aligned")
        self.match_btn.clicked.connect(self.match_beats)
        self.mix_mode.currentIndexChanged.connect(self._mix_mode_changed)
        self.tempo_mode.currentIndexChanged.connect(self._mix_mode_changed)
        self._matched: tuple | None = None          # (clip signature, aligned song wav) for the preview
        mf = QFormLayout(); mf.addRow("Music level (dB)", self.music_level); mf.addRow("Duck under speech (dB)", self.duck)
        mf.addRow("Mix", self.mix_mode)
        trow = QHBoxLayout(); trow.addWidget(self.tempo_mode, 1); trow.addWidget(self.match_btn)
        mf.addRow("Tempo", trow)
        self.nudge = QDoubleSpinBox()
        self.nudge.setRange(-8, 8); self.nudge.setSingleStep(0.25); self.nudge.setDecimals(2); self.nudge.setSuffix(" beats")
        self.nudge.setToolTip("Move the song later (+) or earlier (-) by whole or fractional beats. "
                              "If the song's beat falls between the clips' beats, try +0.5.")
        self.nudge.valueChanged.connect(self._nudged)
        half = QPushButton("+½ beat"); half.clicked.connect(lambda: self.nudge.setValue(self.nudge.value() + 0.5))
        nrow = QHBoxLayout(); nrow.addWidget(self.nudge, 1); nrow.addWidget(half)
        self._nudge_widgets = (self.nudge, half)
        mf.addRow("Nudge song", nrow)
        mv.addWidget(self.music_label); mv.addLayout(mb); mv.addLayout(mf)
        self._mix_mode_changed()

        self.render_btn = QPushButton("Render video"); self.render_btn.clicked.connect(self.render)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        side = QWidget(); sv = QVBoxLayout(side)
        for w in (clip_box, music_box, self.render_btn, self.log):
            sv.addWidget(w)
        scroll = QScrollArea(); scroll.setWidget(side); scroll.setWidgetResizable(True); scroll.setMinimumWidth(470)
        split = QSplitter(); split.addWidget(left); split.addWidget(scroll); split.setStretchFactor(0, 3); split.setSizes([900, 480])
        QVBoxLayout(self).addWidget(split)

    def add_clips(self, paths=None):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, "Add video clips", "", "Video (*.mp4 *.mov *.avi *.mkv *.m4v *.webm)")
        for p in paths:
            self.tl.clips.append(Clip(p, 0.0, round(probe(p)["duration"], 2)))
        self._refresh()
        self._load_player()

    def _refresh(self):
        row = self.clips.currentRow()
        self.clips.clear()
        for c in self.tl.clips:
            ai = " [AI]" if c.recipe else ""
            self.clips.addItem(f"{Path(c.path).name}  {c.in_s:.2f}-{(c.out_s or 0):.2f}s{ai}")
        if self.tl.clips:
            self.clips.setCurrentRow(min(max(row, 0), len(self.tl.clips) - 1))

    def _clip(self):
        r = self.clips.currentRow()
        return self.tl.clips[r] if 0 <= r < len(self.tl.clips) else None

    def _select_clip(self, _):
        c = self._clip()
        if c:
            self.in_s.blockSignals(True); self.out_s.blockSignals(True)
            self.in_s.setValue(c.in_s); self.out_s.setValue(c.out_s or 0)
            self.in_s.blockSignals(False); self.out_s.blockSignals(False)
            if self.play_mode.currentIndex() == 0:
                self._load_player()

    def _trim_changed(self):
        c = self._clip()
        if c and (abs(c.in_s - self.in_s.value()) > 1e-6 or abs((c.out_s or 0) - self.out_s.value()) > 1e-6):
            c.in_s, c.out_s = self.in_s.value(), max(self.out_s.value(), self.in_s.value() + 0.1)
            self._refresh()
            self._load_player()

    # ---- playback ----
    def _clip_signature(self):
        return (self.tl.music, self.tl.stretch_music, tuple((c.path, round(c.in_s, 3), round(c.duration, 3))
                                                            for c in self.tl.clips), round(self.tl.music_nudge_beats, 3))

    def _load_player(self):
        """Give the player what the Play menu asks for: the selected clip, the whole timeline or the render."""
        mode = self.play_mode.currentIndex()
        if mode == 2 and self.last_render:
            what = "mixed sound" + (" and AI edits" if self._render_had_ai else "")
            self.player.set_segments([Segment(self.last_render, 0.0, probe(self.last_render)["duration"])],
                                     label=f"Rendered: {Path(self.last_render).name} ({what})")
        elif mode == 1:
            segs = [Segment(c.path, c.in_s, c.in_s + c.duration) for c in self.tl.clips]
            music, note = self.tl.music, ""
            if self.tl.music and self.tl.music_mode == "beat_mix":
                if self._matched and self._matched[0] == self._clip_signature():
                    music, note = self._matched[1], ", song beat-matched to the clips"
                else:
                    note = ", song not yet beat-matched (press Match beats)"
            elif self.tl.music:
                note = ", with music (it dips under speech in the render)"
            if any(c.recipe for c in self.tl.clips):
                note += "; AI edits appear in the render"
            self.player.set_segments(segs, music=music, music_gain=10 ** (self.music_level.value() / 20),
                                     label="Timeline preview: clips in order" + note)
        else:
            c = self._clip()
            segs = [Segment(c.path, c.in_s, c.in_s + c.duration)] if c else []
            self.player.set_segments(segs, label=f"{Path(c.path).name}: {c.in_s:.2f}-{c.in_s + c.duration:.2f} s"
                                     + ("  [AI edit applied when rendering]" if c and c.recipe else "") if c else "")

    def _mark(self, which: str):
        """Set the clip's In or Out point to the playhead."""
        mode = self.play_mode.currentIndex()
        if mode == 2 or not self.player.segments:
            self.status.emit("Set In/Out works while playing a clip or the timeline")
            return
        i, t = self.player.source_position()
        row = self.clips.currentRow() if mode == 0 else i
        if not 0 <= row < len(self.tl.clips):
            return
        c = self.tl.clips[row]
        end = c.in_s + c.duration
        if which == "in":
            c.in_s = round(min(t, end - 0.1), 2)
        else:
            c.out_s = round(max(t, c.in_s + 0.1), 2)
        self.clips.setCurrentRow(row)
        self._refresh()
        self._select_clip(row)
        self._load_player()
        self.status.emit(f"{Path(c.path).name}: {which.capitalize()} set to {t:.2f} s")

    def _move(self, d):
        r = self.clips.currentRow()
        j = r + d
        if 0 <= r < len(self.tl.clips) and 0 <= j < len(self.tl.clips):
            self.tl.clips.insert(j, self.tl.clips.pop(r)); self._refresh(); self.clips.setCurrentRow(j)
            self._load_player()

    def _remove(self):
        r = self.clips.currentRow()
        if 0 <= r < len(self.tl.clips):
            self.tl.clips.pop(r); self._refresh(); self._load_player()

    def _set_recipe(self):
        c = self._clip()
        if c:
            r = self.photo.recipe().__dict__.copy()
            r.pop("bg_blur", None) if r.get("bg_blur", 0) == 0 else None
            c.recipe = r; self._refresh()

    def _clear_recipe(self):
        c = self._clip()
        if c:
            c.recipe = {}; self._refresh()

    def choose_music(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose music", "", "Audio (*.mp3 *.wav *.flac *.m4a *.ogg)")
        if p:
            self.tl.music = p; self.music_label.setText(Path(p).name)
            if self.play_mode.currentIndex() == 1:
                self._load_player()

    def _mix_mode_changed(self, *_):
        beat = self.mix_mode.currentIndex() == 1
        # in beat-matched mode the song is first brought to the clips' loudness, and the level is relative
        # to that: start at 0 dB (equally loud) instead of the background-music default of -8 dB
        if beat and self.music_level.value() == -8:
            self.music_level.setValue(0)
        elif not beat and self.music_level.value() == 0 and self.tl.music_mode == "beat_mix":
            self.music_level.setValue(-8)
        self.music_level.setToolTip("Beat-matched: relative to the clips' own sound (0 dB = equally loud)."
                                    if beat else "Background music level.")
        self.tl.music_mode = "beat_mix" if beat else "background"
        self.tl.music_level_db = self.music_level.value()
        self.tl.stretch_music = self.tempo_mode.currentIndex() == 0
        self.duck.setEnabled(not beat)
        self.tempo_mode.setEnabled(beat)
        self.match_btn.setEnabled(beat)
        for w_ in getattr(self, "_nudge_widgets", ()):
            w_.setEnabled(beat)
        self.tl.music_nudge_beats = self.nudge.value() if hasattr(self, "nudge") else 0.0
        if self.play_mode.currentIndex() == 1:
            self._load_player()

    def _nudged(self, v):
        self.tl.music_nudge_beats = float(v)
        if self._matched and self._matched[0][:3] == self._clip_signature()[:3] and getattr(self.tl, "_match_cache", None):
            shift = self.tl.renudge(self._matched[1])
            self._matched = (self._clip_signature(), self._matched[1])
            self.log.appendPlainText(f"Song nudged {v:+.2f} beats (starts {shift:+.2f} s into the song).")
            if self.play_mode.currentIndex() == 1:
                t = self.player.now()
                self._load_player()
                self.player.seek(t)

    def match_beats(self):
        if not self.tl.music or not self.tl.clips:
            self.log.appendPlainText("Beat matching needs clips and a song.")
            return
        import tempfile
        sig = self._clip_signature()
        wav = Path(tempfile.mkdtemp(prefix="portrait_match_")) / "matched_song.wav"

        def work(progress):
            return self.tl.match_music(44100, wav)

        def done(r):
            self._matched = (sig, str(wav))
            how = (f"stretched x{r['rate']:.3f}" if r["rate"] != 1.0 else "original tempo")
            start = (f"starts {r['shift_s']:.2f} s into the song" if r["shift_s"] >= 0
                     else f"starts {-r['shift_s']:.2f} s after the video")
            lines = [f"Beat match: clips {r['tempo_base']} BPM, song {r['tempo_song']} BPM ({how}); song {start}"
                     + (f" (nudged {r['nudge_beats']:+.2f} beats)" if r['nudge_beats'] else "") + ". "
                     f"Keys: clips {r['keys'][0]}, song {r['keys'][1]}"
                     + (" (compatible)." if r["keys_compatible"] else ".")]
            lines += [f"  Note: {w}" for w in r["warnings"]]
            self.log.appendPlainText("\n".join(lines))
            if self.play_mode.currentIndex() == 1:
                self._load_player()
            else:
                self.play_mode.setCurrentIndex(1)
        self._run(work, done, "Matching the song to the clips' beat...")

    def analyze_music(self):
        if not self.tl.music:
            return

        def work(progress):
            from .. import audio
            y, sr = audio.load(self.tl.music, 22050)
            a = audio.analyze_music(y, sr)
            return (f"{Path(self.tl.music).name}: {a['tempo_bpm']} BPM, {len(a['beats_s'])} beats, key {a['key']} "
                    f"(candidates {a['key_candidates']}), {a['loudness_lufs']} LUFS, {a['duration_s']} s")
        self._run(work, self.log.appendPlainText, "Analyzing music...")

    def snap(self):
        if not self.tl.music or len(self.tl.clips) < 2:
            self.log.appendPlainText("Snapping needs music and at least two clips.")
            return
        self._run(lambda p: self.tl.snap_cuts_to_beats(),
                  lambda cuts: (self._refresh(), self._load_player(),
                                self.log.appendPlainText(f"Cuts moved onto beats at {np.round(cuts, 2).tolist()} s")),
                  "Snapping cuts to beats...")

    def stems(self):
        if not stems_available():
            QMessageBox.information(
                self, "Separate stems",
                "Stem separation (vocals / drums / bass / other) is not included in this download: it needs "
                "PyTorch, which would double the app's size.\n\nTo get it, build the full version from source "
                f"(see BUILD.md at {REPO_URL}).")
            return
        if not self.tl.music:
            return
        out_dir = Path(self.tl.music).with_suffix("").parent / (Path(self.tl.music).stem + "_stems")

        def work(progress):
            from .. import audio
            y, sr = audio.load(self.tl.music, 44100, mono=False)
            stems = audio.separate_stems(y, sr)
            out_dir.mkdir(exist_ok=True)
            for k, v in stems.items():
                audio.save(out_dir / f"{k}.wav", v, sr)
            return f"Stems written to {out_dir}: {', '.join(stems)}"
        self._run(work, self.log.appendPlainText, "Separating stems (takes a few minutes on CPU)...")

    def render(self, out=None):
        if not self.tl.clips:
            return
        if not out:
            out, _ = QFileDialog.getSaveFileName(self, "Render video to", "edited.mp4", "MP4 (*.mp4)")
            if not out:
                return
        self.tl.music_level_db, self.tl.duck_db = self.music_level.value(), self.duck.value()
        self._mix_mode_changed()
        self.player.pause()
        had_ai = any(c.recipe for c in self.tl.clips)

        def done(info):
            self.log.appendPlainText(f"Rendered: {json.dumps(info)}")
            self.last_render = str(out)
            self._render_had_ai = had_ai
            self.play_mode.model().item(2).setEnabled(True)
            if self.play_mode.currentIndex() == 2:
                self._load_player()
            else:
                self.play_mode.setCurrentIndex(2)        # show the result, ready to play
        self._run(lambda progress: self.tl.render(out, progress=progress), done, "Rendering...")

    def _run(self, fn, on_done, msg):
        self.render_btn.setEnabled(False)
        self.status.emit(msg); self.log.appendPlainText(msg)
        job = Job(fn)
        job.signals.progress.connect(self.log.appendPlainText)
        job.signals.done.connect(lambda r: (self.render_btn.setEnabled(True), self.status.emit("Done"), on_done(r)))
        job.signals.failed.connect(lambda tb: (self.render_btn.setEnabled(True), self.status.emit("Failed"),
                                               self.log.appendPlainText(tb)))
        self.pool.start(job)


# ------------------------------------------------------------------ window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PortraitAI Studio")
        self.resize(1400, 880)
        self.pool = QThreadPool.globalInstance()
        self.photo = PhotoTab(self.pool)
        self.video = VideoTab(self.pool, self.photo)
        tabs = QTabWidget(); tabs.addTab(self.photo, "Photo"); tabs.addTab(self.video, "Video")
        self.setCentralWidget(tabs)
        self.setStatusBar(QStatusBar())
        for t in (self.photo, self.video):
            t.status.connect(self.statusBar().showMessage)
        m = self.menuBar().addMenu("&File")
        for text, key, fn in (("Open image...", QKeySequence.Open, self._open), ("New canvas...", QKeySequence.New, self._new),
                              ("Add photos as layers...", "Ctrl+Shift+O", self.photo.add_image_layer),
                              ("Open project...", None, self._open_project),
                              ("Save project...", QKeySequence.Save, self._save_project), ("Export image...", "Ctrl+E", self._export),
                              ("Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(fn); m.addAction(a)
        hm = self.menuBar().addMenu("&Help")
        about = QAction("About PortraitAI Studio", self)
        about.triggered.connect(self._about)
        hm.addAction(about)
        e = self.menuBar().addMenu("&Edit")
        u = QAction("Undo", self); u.setShortcut(QKeySequence.Undo); u.triggered.connect(self.photo.undo); e.addAction(u)
        for text, key, tool in (("Pan / zoom tool", "H", "pan"), ("Move layer tool", "V", "move"), ("Crop tool", "C", "crop")):
            a = QAction(text, self); a.setShortcut(key)
            a.triggered.connect(lambda _=False, t=tool: self.photo.set_tool(t)); e.addAction(a)
        a = QAction("Apply crop", self); a.triggered.connect(self.photo.apply_crop); e.addAction(a)
        self.statusBar().showMessage("Open an image (File > Open), start a blank canvas (File > New) or add clips in the Video tab")

    def _open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open image", "", IMAGE_FILTER)
        if p:
            self.photo.open_image(p)

    def _about(self):
        from .. import __version__
        box = QMessageBox(self)
        box.setWindowTitle("About PortraitAI Studio")
        box.setTextFormat(Qt.RichText)
        box.setText(ABOUT_TEXT.replace("{version}", __version__))
        box.exec()

    def _new(self):
        text, ok = QInputDialog.getText(self, "New canvas", "Size in pixels (width x height):", text="1920x1080")
        if ok and text:
            try:
                w, h = (int(v) for v in text.lower().replace(" ", "").split("x"))
                assert 16 <= w <= 20000 and 16 <= h <= 20000
            except Exception:
                QMessageBox.warning(self, "New canvas", "Type a size like 1920x1080.")
                return
            self.photo.new_canvas(w, h)

    def _save_project(self):
        if self.photo.doc:
            p = QFileDialog.getExistingDirectory(self, "Save project into folder")
            if p:
                self.photo.doc.save(Path(p) / "project.pai")

    def _open_project(self):
        p = QFileDialog.getExistingDirectory(self, "Open project folder (*.pai)")
        if p:
            self.photo.doc = Document.load(p); self.photo.refresh(fit=True)

    def _export(self):
        if self.photo.doc:
            p, _ = QFileDialog.getSaveFileName(self, "Export image", "edited.jpg", "JPEG (*.jpg);;PNG (*.png)")
            if p:
                self.photo.doc.export(p)


def main():
    import sys
    if "--selftest" in sys.argv:                     # used by the release workflow (see selftest.py)
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        args = sys.argv[sys.argv.index("--selftest") + 1:]
        image = args[0] if args and not args[0].startswith("--") else None
        report = args[args.index("--report") + 1] if "--report" in args else None
        from .selftest import run
        return run(image, report)
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("PortraitAI Studio")
    from .. import paths
    icon = paths.ROOT / "packaging" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    w = MainWindow()
    w.show()
    return app.exec()
