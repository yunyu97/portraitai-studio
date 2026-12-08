"""Tests for Phases 4-7: learned retouch, video, audio, layered document, timeline, app.

Run:  python tests/test_phase4_7.py
Tests needing data/models that are not present are skipped.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SKIP = "skip"
CLIP = ROOT / "data" / "ravdess" / "videos" / "01-01-01-01-01-01-08.mp4"
IMG = ROOT / "test_media" / "faces" / "neutral_a08.png"
if not IMG.exists():                       # the repository ships a CC0 portrait instead of the RAVDESS frames
    IMG = ROOT / "test_media" / "sample_portrait.jpg"
SECOND = ROOT / "test_media" / "faces" / "happy_a03.png"
if not SECOND.exists():
    SECOND = IMG


# ---------------------------------------------------------------- audio
def _click_track(bpm=120.0, seconds=8.0, sr=22050):
    y = np.zeros(int(seconds * sr), np.float32)
    beat = 60 / bpm
    for k in range(int(seconds / beat)):
        i = int(k * beat * sr)
        n = int(0.08 * sr)
        t = np.arange(n) / sr
        y[i:i + n] += np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.02)                  # kick on the beat
        j = int((k + 0.5) * beat * sr)
        y[j:j + n // 4] += 0.6 * np.random.default_rng(k).standard_normal(len(y[j:j + n // 4]))  # off-beat hat
    return y, sr


def test_beats_land_on_the_beat_not_the_offbeat():
    from portrait_ai import audio
    y, sr = _click_track()
    tempo, beats = audio.track_beats(y, sr)
    assert abs(tempo - 120) / 120 < 0.04, tempo
    true = np.arange(0, 8, 0.5)
    on = np.mean([np.min(np.abs(true - b)) < 0.07 for b in beats])
    assert on > 0.8, on


def test_snap_to_beats():
    from portrait_ai import audio
    assert audio.snap_to_beats([1.1, 2.9, 5.0], [1.0, 2.0, 3.0, 4.0], 0.25) == [1.0, 3.0, 5.0]


def test_normalize_hits_target_and_ceiling():
    from portrait_ai import audio
    y, sr = _click_track(seconds=6)
    out = audio.normalize(y * 0.05, sr, -16.0, -1.0)
    assert abs(audio.loudness_lufs(out, sr) + 16.0) < 1.0
    assert np.abs(out).max() <= 10 ** (-1 / 20) + 1e-4


def test_duck_lowers_music_only_while_voice_is_active():
    from portrait_ai import audio
    sr = 22050
    music = np.full(sr * 4, 0.5, np.float32)
    voice = np.zeros(sr * 4, np.float32)
    voice[sr:2 * sr] = 0.3 * np.random.default_rng(0).standard_normal(sr)     # speech in second 1-2
    d = audio.duck(music, voice, sr, -12.0)
    assert d[int(1.7 * sr)] < 0.5 * 10 ** (-9 / 20)                          # ducked by > 9 dB mid-speech
    assert d[int(3.8 * sr)] > 0.45                                            # recovered after release


# ---------------------------------------------------------------- document / layers
def test_document_blend_opacity_undo_and_roundtrip():
    from portrait_ai.app.document import Document, Layer
    d = Document(4, 4)
    base = d.add(Layer.from_rgb("base", np.full((4, 4, 3), 100, np.uint8)))
    white = d.add(Layer.from_rgb("white", np.full((4, 4, 3), 255, np.uint8), blend="multiply"))
    assert np.array_equal(d.composite(), np.full((4, 4, 3), 100, np.uint8))  # multiply by white = identity
    d.snapshot()
    white.blend, white.opacity = "normal", 0.5
    assert abs(int(d.composite()[0, 0, 0]) - 178) <= 1                       # 100*0.5 + 255*0.5
    white.mask = np.zeros((4, 4), np.float32)
    assert d.composite()[0, 0, 0] == 100                                      # masked out
    assert d.undo() and len(d.layers) == 2
    with tempfile.TemporaryDirectory() as tmp:
        d.save(Path(tmp) / "p.pai")
        d2 = Document.load(Path(tmp) / "p.pai")
        assert np.array_equal(d2.composite(), d.composite())
    d.move(base.id, +1)
    assert d.layers[-1].id == base.id


# ---------------------------------------------------------------- video
def test_flicker_metric():
    from portrait_ai.video import flicker
    still = [np.full((20, 20, 3), 100, np.uint8)] * 5
    noisy = [np.full((20, 20, 3), 100 + (i % 2) * 10, np.uint8) for i in range(5)]
    m = [np.ones((20, 20), np.float32)] * 5
    assert flicker(still, m) == 0 and flicker(noisy, m) == 10


def test_edit_video_keeps_audio_and_adds_no_flicker():
    if not CLIP.exists():
        return SKIP
    from portrait_ai.edits.editor import EditRecipe
    from portrait_ai.video import edit_video
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "o.mp4"
        st = edit_video(CLIP, out, EditRecipe(retouch=0.5, smile=0.3), max_seconds=1.0, progress=None)
        assert out.exists() and st["audio_copied"]
        assert st["flicker_ratio"] < 1.15, st


# ---------------------------------------------------------------- timeline
def test_timeline_render_and_beat_snap():
    if not CLIP.exists():
        return SKIP
    from portrait_ai import audio
    from portrait_ai.app.timeline import Clip, Timeline, probe
    with tempfile.TemporaryDirectory() as tmp:
        y, sr = _click_track(seconds=8)
        music = Path(tmp) / "m.wav"
        audio.save(music, y, sr)
        tl = Timeline(width=640, height=360, clips=[Clip(str(CLIP), 0.2, 1.1), Clip(str(CLIP), 1.5, 2.4)], music=str(music))
        cuts = tl.snap_cuts_to_beats()
        assert min(abs(cuts[0] - b) for b in np.arange(0, 8, 0.5)) < 0.08
        info = tl.render(Path(tmp) / "t.mp4", progress=lambda m: None)
        p = probe(Path(tmp) / "t.mp4")
        assert (p["width"], p["height"]) == (640, 360) and abs(p["duration"] - sum(c.duration for c in tl.clips)) < 0.3


# ---------------------------------------------------------------- learned retouch
def test_pro_retouch_changes_only_the_face():
    from portrait_ai.edits import pro_retouch
    if not pro_retouch.available() or not IMG.exists():
        return SKIP
    from portrait_ai.edits.masks import FaceMasks
    from portrait_ai.perception import FaceTracker
    rgb = cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2RGB)
    face = FaceTracker()(rgb)[0]
    m = FaceMasks(rgb.shape, face, None)
    out, info = pro_retouch.pro_retouch(rgb, m, None, 1.0)
    assert info["applied"]
    outside = m.skin() == 0
    assert np.array_equal(out[outside], rgb[outside])


# ---------------------------------------------------------------- app
def test_app_applies_ai_edit_as_new_layer():
    if not IMG.exists():
        return SKIP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from portrait_ai.app.main_window import MainWindow
    w = MainWindow()
    w.photo.open_image(str(IMG))
    w.photo.ai["smile"].setValue(40)
    w.photo.apply_ai()
    t = time.time()
    while time.time() - t < 120 and len(w.photo.doc.layers) == 1:
        app.processEvents(); time.sleep(0.05)
    assert [l.name for l in w.photo.doc.layers][-1].startswith("AI: smile")
    assert "AU12" in w.photo.doc.layers[-1].meta["report"]


def test_photo_layers_keep_aspect_move_and_follow():
    from portrait_ai.app.document import Document, Layer
    d = Document(200, 100)
    d.add(Layer.from_rgb("bg", np.full((100, 200, 3), 255, np.uint8)))
    ph = d.add(Layer.photo("p", np.full((50, 50, 3), 10, np.uint8)))
    d.fit(ph.id, "fit")                                          # square photo on a wide canvas: not stretched
    assert ph.bounds() == (50.0, 0.0, 100.0, 100.0)
    assert d.composite()[50, 20, 0] == 255 and d.composite()[50, 100, 0] == 10
    ai = d.add(Layer.photo("AI", np.full((50, 50, 3), 200, np.uint8), meta={"parent": ph.id}, tx=ph.tx, ty=ph.ty, scale=ph.scale))
    d.snapshot()
    d.set_transform(ph.id, 0, 0, 1.0)                            # move + shrink: the AI layer follows
    assert ai.bounds() == ph.bounds() == (0, 0, 50, 50)
    assert d.composite()[25, 25, 0] == 200 and d.composite()[75, 150, 0] == 255
    assert d.undo() and d.layer(ph.id).bounds() == (50.0, 0.0, 100.0, 100.0)


def test_crop_document_and_single_layer():
    from portrait_ai.app.document import Document, Layer
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, 100:] = 255
    d = Document(200, 100)
    base = d.add(Layer.photo("p", img))
    canvas = d.add(Layer.from_rgb("c", np.full((100, 200, 3), 50, np.uint8), opacity=0.0))
    d.snapshot()
    d.crop(90, 10, 20, 50)                                       # whole document
    assert (d.width, d.height) == (20, 50) and canvas.pixels.shape[:2] == (50, 20)
    out = d.composite()
    assert out[0, 0, 0] == 0 and out[0, 19, 0] == 255
    assert d.undo() and (d.width, d.height) == (200, 100)
    d.crop_layer(d.layers[0].id, 150, 0, 50, 100)                # one layer: canvas keeps its size
    l = d.layers[0]
    assert (d.width, d.height) == (200, 100) and l.source.shape[:2] == (100, 50) and l.bounds()[0] == 150
    assert l.pixels[50, 10, 3] == 0 and l.pixels[50, 160, 3] == 255
    with tempfile.TemporaryDirectory() as tmp:                   # photo layers survive save / load
        d.save(Path(tmp) / "p.pai")
        d2 = Document.load(Path(tmp) / "p.pai")
        assert d2.layers[0].is_photo and np.array_equal(d2.composite(), d.composite())


def test_app_edits_each_photo_layer_separately_and_crops():
    if not IMG.exists():
        return SKIP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from portrait_ai.app.main_window import MainWindow
    second = SECOND
    w = MainWindow()
    t = w.photo
    t.new_canvas(1600, 600)
    t.add_image_layer([str(IMG), str(second)])
    doc = t.doc
    a, b = doc.layers[1], doc.layers[2]
    doc.set_transform(a.id, 0, 0, 0.6); doc.set_transform(b.id, 800, 0, 0.6)    # side by side
    t.refresh(select=b.id)
    before = doc.composite()
    t.ai_target.setCurrentIndex(0)                                # selected layer only
    t.ai["smile"].setValue(50)
    t.apply_ai()
    t0 = time.time()
    while time.time() - t0 < 120 and len(doc.layers) == 3:
        app.processEvents(); time.sleep(0.05)
    new = doc.layers[-1]
    assert new.name.startswith("AI: smile") and new.meta["parent"] == b.id and new.is_photo
    diff = np.abs(doc.composite().astype(int) - before.astype(int)).max(2)
    assert diff[:, :800].max() == 0 and diff[:, 800:].max() > 0  # only the second photo changed
    doc.set_transform(b.id, 820, 10)                              # its AI layer moves with it
    assert new.bounds()[:2] == (820, 10)
    t.set_tool("crop")
    t._press(800, 0); t._release(1400, 400)                        # drag a crop rectangle on the canvas
    t.apply_crop()
    assert (doc.width, doc.height) == (600, 400)


def test_video_player_plays_trim_and_timeline():
    a, b = ROOT / "output" / "video_test.mp4", ROOT / "test_media" / "synthetic_pan.mp4"
    if not (a.exists() and b.exists()):
        return SKIP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from portrait_ai.app.main_window import MainWindow

    def wait(sec, cond=lambda: False):
        t = time.time()
        while time.time() - t < sec and not cond():
            app.processEvents(); time.sleep(0.01)
    w = MainWindow()
    v = w.video
    v.add_clips([str(a), str(b)])
    v.tl.clips[0].in_s, v.tl.clips[0].out_s = 1.0, 2.0
    v._select_clip(0); v._load_player()
    frames = [0]
    v.player.video.videoSink().videoFrameChanged.connect(lambda f: frames.__setitem__(0, frames[0] + 1))
    wait(2)
    assert abs(v.player.player.position() - 1000) < 100            # paused on the In point
    v.player.play(); t0 = time.time()
    wait(5, lambda: v.player._ended)
    assert v.player._ended and 0.7 < time.time() - t0 < 2.5          # stopped at the Out point
    assert abs(v.player.player.position() - 2000) < 150 and frames[0] > 15
    v.play_mode.setCurrentIndex(1); wait(1.5)                         # whole timeline: 1 s + 4 s
    v.player.play(); t0 = time.time(); order = []
    while time.time() - t0 < 10 and not v.player._ended:
        app.processEvents(); time.sleep(0.01)
        if not order or order[-1] != v.player.idx:
            order.append(v.player.idx)
    assert order == [0, 1] and v.player._ended and 4 < time.time() - t0 < 7.5
    v.player.seek(0.5); wait(1)
    v._mark("out")                                                    # Set Out at the playhead
    assert abs(v.tl.clips[0].out_s - 1.5) < 0.1


def test_face_search_finds_small_faces_and_nothing_in_flat_layers():
    if not IMG.exists():
        return SKIP
    from portrait_ai.perception import FaceTracker
    rgb = cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, None, fx=0.3, fy=0.3)                   # face ~50 px wide in a 4000 px photo
    big = np.full((3000, 4000, 3), 110, np.uint8)
    big[1800:1800 + small.shape[0], 2600:2600 + small.shape[1]] = small
    tr = FaceTracker()
    assert tr(big) == []                                             # the plain pass misses it
    faces = tr.find(big)
    assert len(faces) == 1
    x, y = faces[0].landmarks[1, :2]
    assert 2600 < x < 2600 + small.shape[1] and 1800 < y < 1800 + small.shape[0]
    assert tr.find(np.full((800, 1200, 3), 255, np.uint8)) == []


def test_group_editor_edits_every_face_and_nothing_else():
    a, b = IMG, SECOND
    if not (a.exists() and b.exists()):
        return SKIP
    from portrait_ai.edits.editor import EditRecipe, GroupEditor
    group = np.full((1400, 3600, 3), 120, np.uint8)                  # two people, faces small in the frame
    for i, p in enumerate((a, b)):
        img = cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), None, fx=0.5, fy=0.5)
        y0, x0 = 500, 600 + i * 1600
        group[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    g = GroupEditor(group)
    assert g.n_faces == 2
    res = g.edit(EditRecipe(smile=0.4, retouch=0.3))
    assert res.report["n_faces"] == 2 and res.report["verify"]["outside_face_max_change"] == 0
    diff = np.abs(res.image.astype(int) - group.astype(int)).max(2)
    assert diff[:, :1800].max() > 0 and diff[:, 1800:].max() > 0     # both people changed
    assert all(f["verify"]["requested"]["AU12"]["ok"] for f in res.report["per_face"])


# ---------------------------------------------------------------- v1.1: beat-matched mixing
def _plucks(bpm, seconds, notes, start=0.0, sr=22050, seed=0):
    """Plucked notes on every beat (a stand-in for a guitar or a song)."""
    y = np.zeros(int(seconds * sr), np.float32)
    rng = np.random.default_rng(seed)
    k = 0
    while start + k * 60 / bpm < seconds - 0.5:
        i = int((start + k * 60 / bpm) * sr)
        t = np.arange(int(0.4 * sr)) / sr
        f = notes[k % len(notes)]
        y[i:i + len(t)] += (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t)) * np.exp(-t / 0.12)
        y[i:i + 300] += 0.6 * rng.standard_normal(300) * np.exp(-np.arange(300) / 60)
        k += 1
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


A_MINOR, C_MAJOR = [220.0, 261.63, 329.63, 196.0], [261.63, 329.63, 392.0, 349.23]


def _onsets_on_beats(y, beats, sr=22050):
    import librosa
    on = librosa.onset.onset_detect(y=y, sr=sr, units="time", hop_length=128)
    return float(np.mean([np.min(np.abs(on - b)) < 0.04 for b in beats])) if len(on) else 0.0


def test_beat_match_stretch_and_keep():
    from portrait_ai import audio
    guitar = _plucks(120, 16, A_MINOR)
    true_beats = np.arange(0, 15.5, 0.5)
    r = audio.beat_match(guitar, _plucks(112, 30, C_MAJOR, start=0.2, seed=2), 22050, stretch=True)
    assert abs(r["rate"] - 120 / 112) < 0.003, r["rate"]                    # tempo matched to 0.3%
    assert _onsets_on_beats(r["song"], true_beats) > 0.85                    # the song's notes land on the beats
    r = audio.beat_match(guitar, 0.1 * _plucks(120, 30, C_MAJOR, start=0.37, seed=1), 22050, stretch=False)
    assert r["rate"] == 1.0 and r["aligned"] > 0.95
    assert abs(audio.loudness_lufs(r["song"], 22050) - audio.loudness_lufs(guitar, 22050)) < 1.5   # quiet song brought up
    assert _onsets_on_beats(r["song"], true_beats) > 0.9
    r = audio.beat_match(guitar, _plucks(112, 30, C_MAJOR, seed=2), 22050, stretch=False)
    assert any("drift" in w for w in r["warnings"])                          # different tempo kept: warned
    song = _plucks(120, 30, C_MAJOR, start=0.37, seed=1)
    r0 = audio.beat_match(guitar, song, 22050, stretch=False)
    r1 = audio.beat_match(guitar, song, 22050, stretch=False, nudge_beats=0.5)   # half a beat later
    assert abs((r0["shift_s"] - r1["shift_s"]) - 0.5 * r0["beat_s"]) < 0.002


def test_keys_compatible():
    from portrait_ai import audio
    assert audio.keys_compatible("A minor", "C major")[0]                    # relative keys
    assert audio.keys_compatible("C major", "G major")[0]                    # neighbours on the circle of fifths
    assert not audio.keys_compatible("A minor", "F# major")[0]
    sr = 22050                                                               # drums have no key: no clash warning
    drums = np.zeros(sr * 10, np.float32)
    rng = np.random.default_rng(0)
    for k in range(20):
        i = int(k * 0.5 * sr)
        drums[i:i + 2000] += rng.standard_normal(2000).astype(np.float32) * np.exp(-np.arange(2000) / 300)
    info = audio._key_info(drums, _plucks(120, 10, [369.99, 466.16, 277.18, 311.13], sr=sr), sr)
    assert info["keys_compatible"] and "percussion" in info["keys"][0]


def test_timeline_beat_mix_render_has_no_ducking():
    from portrait_ai import audio
    from portrait_ai.app.timeline import Timeline, Clip, ffmpeg_exe, probe
    import subprocess
    sr = 44100
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        audio.save(tmp / "guitar.wav", _plucks(120, 8, A_MINOR, sr=sr), sr)
        clip = tmp / "guitar.mp4"
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=15",
                        "-i", str(tmp / "guitar.wav"), "-t", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", str(clip)], check=True)
        audio.save(tmp / "song.wav", _plucks(112, 20, C_MAJOR, start=0.2, sr=sr, seed=2), sr)
        tl = Timeline(width=320, height=240, fps=15, clips=[Clip(str(clip), 0.0, 4.0), Clip(str(clip), 4.0, 8.0)],
                      music=str(tmp / "song.wav"), music_level_db=0.0, music_mode="beat_mix", stretch_music=True)
        info = tl.render(tmp / "out.mp4", progress=lambda m: None)
        bm = info["beat_match"]
        assert abs(bm["rate"] - 120 / 112) < 0.005 and bm["aligned"] > 0.8, bm
        y, _ = audio.load(tmp / "out.mp4", sr)
        level = [float(np.sqrt(np.mean(y[i * sr:(i + 1) * sr] ** 2))) for i in range(1, 7)]
        assert max(level) / min(level) < 2.0, level                          # steady: the song is never ducked
        assert abs(probe(tmp / "out.mp4")["duration"] - 8.0) < 0.3
        t2 = Timeline.from_json(tl.to_json())                                 # new settings survive save/load
        assert t2.music_mode == "beat_mix" and t2.stretch_music


def test_app_mix_controls_and_honest_labels():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from portrait_ai.app.main_window import MainWindow
    w = MainWindow()
    v = w.video
    assert v.duck.isEnabled() and not v.tempo_mode.isEnabled()
    v.mix_mode.setCurrentIndex(1)
    assert v.tl.music_mode == "beat_mix" and not v.duck.isEnabled() and v.tempo_mode.isEnabled()
    assert v.music_level.value() == 0                                         # equally loud by default
    v.tempo_mode.setCurrentIndex(1)
    assert v.tl.stretch_music is False
    assert v.nudge.isEnabled()
    v.nudge.setValue(0.5)
    assert v.tl.music_nudge_beats == 0.5
    v.last_render, v._render_had_ai = str(ROOT / "test_media" / "sample_portrait.jpg"), False
    import portrait_ai.app.main_window as mw
    mw.probe = lambda p: {"duration": 1.0}
    v.play_mode.model().item(2).setEnabled(True)
    v.play_mode.setCurrentIndex(2)
    assert "AI" not in v.player.label.text()                                   # nothing AI-edited: not claimed
    v._render_had_ai = True
    v._load_player()
    assert "AI edits" in v.player.label.text()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            print("skip" if fn() == SKIP else "pass", name, f"({time.time() - t:.0f}s)", flush=True)
