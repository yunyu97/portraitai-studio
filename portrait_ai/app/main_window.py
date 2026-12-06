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
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QAction, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsPixmapItem,
    QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSlider, QSplitter, QStatusBar,
    QTabWidget, QVBoxLayout, QWidget,
)

from .document import BLEND_MODES, Adjustments, Document, Layer
from .timeline import Clip, Timeline, probe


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
    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.item = QGraphicsPixmapItem()
        self.scene_.addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(Qt.darkGray)

    def show_rgb(self, rgb: np.ndarray, fit: bool = False):
        self.item.setPixmap(QPixmap.fromImage(to_qimage(rgb)))
        self.scene_.setSceneRect(self.item.boundingRect())
        if fit:
            self.fitInView(self.item, Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)


# ------------------------------------------------------------------ photo tab
AI_SLIDERS = [  # key, label, lo, hi (in 1/100)
    ("retouch", "Skin retouch", 0, 100), ("pro_retouch", "Pro retouch (learned)", 0, 100),
    ("smile", "Smile (AU12)", -100, 100), ("brows", "Brows up (AU1+2)", -100, 100),
    ("frown", "Frown (AU4)", 0, 100), ("eyes_open", "Eyes wider (AU5)", 0, 100),
    ("slim", "Slim jaw", 0, 100), ("eyes", "Eye clarity", 0, 100), ("teeth", "Teeth whitening", 0, 100),
    ("bg_blur", "Background blur", 0, 100),
]


class PhotoTab(QWidget):
    status = Signal(str)

    def __init__(self, pool: QThreadPool):
        super().__init__()
        self.pool = pool
        self.doc: Document | None = None
        self._editors: dict[str, object] = {}
        self._updating = False

        self.canvas = Canvas()
        self.compare = QPushButton("Hold to compare with original")
        self.compare.pressed.connect(lambda: self._show_original(True))
        self.compare.released.connect(lambda: self._show_original(False))
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.canvas); lv.addWidget(self.compare)

        # layers
        self.layers = QListWidget()
        self.layers.currentRowChanged.connect(self._select_layer)
        self.layers.itemChanged.connect(self._layer_checked)
        lbtn = QHBoxLayout()
        for text, fn in (("Add image", self.add_image_layer), ("Duplicate", self._dup), ("Delete", self._delete),
                         ("Up", lambda: self._move(1)), ("Down", lambda: self._move(-1))):
            b = QPushButton(text); b.clicked.connect(fn); lbtn.addWidget(b)
        self.opacity = slider(0, 100, 100)
        self.opacity.valueChanged.connect(self._layer_props)
        self.blend = QComboBox(); self.blend.addItems(BLEND_MODES)
        self.blend.currentTextChanged.connect(self._layer_props)
        lay_box = QGroupBox("Layers (top of list = top layer)")
        lf = QVBoxLayout(lay_box); lf.addWidget(self.layers); lf.addLayout(lbtn)
        f = QFormLayout(); f.addRow("Opacity", self.opacity); f.addRow("Blend", self.blend); lf.addLayout(f)

        # adjustments of the selected layer
        self.adj = {}
        adj_box = QGroupBox("Adjust selected layer")
        af = QFormLayout(adj_box)
        for k in Adjustments().__dict__:
            lo = 0 if k in ("sharpen", "blur") else -100
            s = slider(lo, 100, 0); s.sliderReleased.connect(self._adjust_changed)
            self.adj[k] = s; af.addRow(k.capitalize(), s)

        # AI panel
        ai_box = QGroupBox("AI (applied as a new layer)")
        av = QVBoxLayout(ai_box)
        aform = QFormLayout()
        self.ai = {}
        for key, label, lo, hi in AI_SLIDERS:
            s = slider(lo, hi, 0); self.ai[key] = s; aform.addRow(label, s)
        self.genuine = QCheckBox("Genuine smile (add cheek raise, AU6)"); self.genuine.setChecked(True)
        self.keep_lines = QCheckBox("Keep expression lines when retouching"); self.keep_lines.setChecked(True)
        self.keep_moles = QCheckBox("Keep moles and freckles"); self.keep_moles.setChecked(True)
        self.intensify = QComboBox(); self.intensify.addItems(["(none)", "happiness", "sadness", "surprise", "fear", "anger", "disgust"])
        self.intensify_amt = slider(0, 100, 40)
        aform.addRow("Intensify emotion", self.intensify); aform.addRow("  amount", self.intensify_amt)
        av.addLayout(aform)
        for w in (self.genuine, self.keep_lines, self.keep_moles):
            av.addWidget(w)
        row = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze face"); self.analyze_btn.clicked.connect(self.analyze)
        self.apply_btn = QPushButton("Apply AI edit"); self.apply_btn.clicked.connect(self.apply_ai)
        row.addWidget(self.analyze_btn); row.addWidget(self.apply_btn); av.addLayout(row)
        self.report = QPlainTextEdit(); self.report.setReadOnly(True); self.report.setMinimumHeight(170)
        av.addWidget(self.report)

        side = QWidget(); sv = QVBoxLayout(side)
        for w in (lay_box, adj_box, ai_box):
            sv.addWidget(w)
        scroll = QScrollArea(); scroll.setWidget(side); scroll.setWidgetResizable(True); scroll.setMinimumWidth(470)
        split = QSplitter(); split.addWidget(left); split.addWidget(scroll); split.setStretchFactor(0, 3); split.setSizes([900, 480])
        QVBoxLayout(self).addWidget(split)

    # ---- document ----
    def open_image(self, path: str):
        self.doc = Document.from_image(path)
        self._editors.clear()
        self.refresh(fit=True)
        self.status.emit(f"Opened {path}")

    def refresh(self, fit=False):
        if not self.doc:
            return
        self._updating = True
        row = self.layers.currentRow()
        self.layers.clear()
        for l in reversed(self.doc.layers):                       # top layer first in the list
            it = QListWidgetItem(l.name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if l.visible else Qt.Unchecked)
            it.setData(Qt.UserRole, l.id)
            self.layers.addItem(it)
        self.layers.setCurrentRow(min(max(row, 0), self.layers.count() - 1))
        self._updating = False
        self._select_layer(self.layers.currentRow())
        self.canvas.show_rgb(self.doc.composite(), fit=fit)

    def current(self) -> Layer | None:
        it = self.layers.currentItem()
        if not it or not self.doc:
            return None
        return self.doc.layers[self.doc.index_of(it.data(Qt.UserRole))]

    def _show_original(self, on: bool):
        if self.doc:
            self.canvas.show_rgb(self.doc.layers[0].rgb if on else self.doc.composite())

    def _select_layer(self, _row):
        l = self.current()
        if l is None:
            return
        self._updating = True
        self.opacity.setValue(int(l.opacity * 100)); self.blend.setCurrentText(l.blend)
        for k, s in self.adj.items():
            s.setValue(int(getattr(l.adjust, k) * 100))
        self._updating = False
        if l.meta.get("report"):
            self.report.setPlainText(l.meta["report"])

    def _layer_checked(self, item):
        if self._updating or not self.doc:
            return
        l = self.doc.layers[self.doc.index_of(item.data(Qt.UserRole))]
        l.visible = item.checkState() == Qt.Checked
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

    def add_image_layer(self):
        if not self.doc:
            return
        p, _ = QFileDialog.getOpenFileName(self, "Add image layer", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if p:
            self.doc.snapshot()
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            self.doc.add(Layer.from_rgb(Path(p).stem, rgb))
            self.refresh()

    def _dup(self):
        if self.current():
            self.doc.snapshot(); self.doc.duplicate(self.current().id); self.refresh()

    def _delete(self):
        if self.current() and len(self.doc.layers) > 1:
            self.doc.snapshot(); self.doc.remove(self.current().id); self.refresh()

    def _move(self, d):
        if self.current():
            lid = self.current().id
            self.doc.snapshot(); self.doc.move(lid, d); self.refresh()
            for r in range(self.layers.count()):
                if self.layers.item(r).data(Qt.UserRole) == lid:
                    self.layers.setCurrentRow(r)

    def undo(self):
        if self.doc and self.doc.undo():
            self.refresh()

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

    def _editor_for(self, rgb):
        from ..edits.editor import PortraitEditor
        key = str(hash(rgb[::16, ::16].tobytes()))
        if key not in self._editors:
            self._editors = {key: PortraitEditor(rgb)}   # keep one cached analysis
        return self._editors[key]

    def analyze(self):
        l = self.current()
        if l is None:
            return
        rgb = self.doc.flatten_below(l.id)

        def work(progress):
            from .. import anatomy
            ed = self._editor_for(rgb)
            emo = anatomy.emotions(anatomy.action_units(ed.face.blendshapes))
            lines = ["EMOTION: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(emo.items(), key=lambda kv: -kv[1])[:4])]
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
        rgb = self.doc.flatten_below(l.id)
        recipe = self.recipe()

        def work(progress):
            ed = self._editor_for(rgb)
            return ed.edit(recipe)

        def done(res):
            self.doc.snapshot()
            parts = [k for k, s in self.ai.items() if s.value()] + ([self.intensify.currentText()] if self.intensify.currentIndex() else [])
            name = "AI: " + (", ".join(parts) or "no change")
            new = Layer.from_rgb(name, res.image, meta={"recipe": res.report["recipe"], "report": format_report(res.report)})
            self.doc.add(new, self.doc.index_of(l.id) + 1)
            self.refresh()
            self.layers.setCurrentRow(self.layers.count() - 1 - self.doc.index_of(new.id))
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
            QMessageBox.warning(self, "AI edit failed", tb.splitlines()[-1] if tb else "error")
        job.signals.done.connect(finish); job.signals.failed.connect(fail)
        self.pool.start(job)


def format_report(rep: dict) -> str:
    v = rep.get("verify", {})
    lines = []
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
        lines.append(f"Pixels outside the face changed by at most {v['outside_face_max_change']}")
    return "\n".join(lines) or "No muscle edits requested."


# ------------------------------------------------------------------ video tab
class VideoTab(QWidget):
    status = Signal(str)

    def __init__(self, pool: QThreadPool, photo: PhotoTab):
        super().__init__()
        self.pool, self.photo = pool, photo
        self.tl = Timeline()
        self.preview = Canvas()
        self.scrub = slider(0, 1000, 0); self.scrub.valueChanged.connect(self._show_frame)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.preview); lv.addWidget(self.scrub)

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
        mf = QFormLayout(); mf.addRow("Music level (dB)", self.music_level); mf.addRow("Duck under speech (dB)", self.duck)
        mv.addWidget(self.music_label); mv.addLayout(mb); mv.addLayout(mf)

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
            self.in_s.setValue(c.in_s); self.out_s.setValue(c.out_s or 0); self._show_frame()

    def _trim_changed(self):
        c = self._clip()
        if c:
            c.in_s, c.out_s = self.in_s.value(), max(self.out_s.value(), self.in_s.value() + 0.1)
            self._refresh()

    def _show_frame(self, *_):
        c = self._clip()
        if not c:
            return
        t = c.in_s + (self.scrub.value() / 1000) * c.duration
        cap = cv2.VideoCapture(c.path); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read(); cap.release()
        if ok:
            self.preview.show_rgb(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), fit=True)

    def _move(self, d):
        r = self.clips.currentRow()
        j = r + d
        if 0 <= r < len(self.tl.clips) and 0 <= j < len(self.tl.clips):
            self.tl.clips.insert(j, self.tl.clips.pop(r)); self._refresh(); self.clips.setCurrentRow(j)

    def _remove(self):
        r = self.clips.currentRow()
        if 0 <= r < len(self.tl.clips):
            self.tl.clips.pop(r); self._refresh()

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
                  lambda cuts: (self._refresh(), self.log.appendPlainText(f"Cuts moved onto beats at {np.round(cuts, 2).tolist()} s")),
                  "Snapping cuts to beats...")

    def stems(self):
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
        self._run(lambda progress: self.tl.render(out, progress=progress),
                  lambda info: self.log.appendPlainText(f"Rendered: {json.dumps(info)}"), "Rendering...")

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
        for text, key, fn in (("Open image...", QKeySequence.Open, self._open), ("Open project...", None, self._open_project),
                              ("Save project...", QKeySequence.Save, self._save_project), ("Export image...", "Ctrl+E", self._export),
                              ("Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(fn); m.addAction(a)
        e = self.menuBar().addMenu("&Edit")
        u = QAction("Undo", self); u.setShortcut(QKeySequence.Undo); u.triggered.connect(self.photo.undo); e.addAction(u)
        self.statusBar().showMessage("Open an image (File > Open) or add clips in the Video tab")

    def _open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if p:
            self.photo.open_image(p)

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
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.show()
    return app.exec()
