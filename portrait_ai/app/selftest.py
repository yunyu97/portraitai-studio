"""Self-test of a built app:  PortraitAIStudio --selftest <photo with a face> [--report out.json]

Runs the real pipelines inside the packaged app (models, photo AI, video, audio, ffmpeg,
Qt window and video player) and writes a JSON report. Used by the release workflow to
check every platform's build, including Macs nobody opens during the build.
Exit code 0 = every required check passed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np


def run(image: str | None, report: str | None = None) -> int:
    results = []

    def check(name, fn, required=True):
        t = time.time()
        try:
            info = fn()
            results.append({"check": name, "ok": True, "info": info, "s": round(time.time() - t, 1)})
        except Exception:
            results.append({"check": name, "ok": False, "required": required,
                            "error": traceback.format_exc()[-1500:], "s": round(time.time() - t, 1)})

    def models():
        from .. import paths
        from ..edits import pro_retouch
        files = [paths.FACE_LANDMARKER, paths.POSE_LANDMARKER, paths.SELFIE_MULTICLASS,
                 paths.MODELS / "au_decoder_photo.npz", paths.MODELS / "au_decoder_video.npz"]
        missing = [p.name for p in files if not p.exists()]
        assert not missing, f"missing {missing}"
        assert pro_retouch.available(), "retouch_unet.onnx missing"
        return "all models present"

    def ffmpeg():
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=60).stdout
        return out.splitlines()[0]

    tmp = Path(tempfile.mkdtemp(prefix="portraitai_selftest_"))

    def photo():
        import cv2
        from ..edits.editor import EditRecipe, GroupEditor
        rgb = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
        g = GroupEditor(rgb)
        res = g.edit(EditRecipe(smile=0.4, retouch=0.4, pro_retouch=0.6, eyes=0.3))
        assert res.report["changed_pixels"] > 0, "edit changed nothing"
        assert res.report["verify"].get("outside_face_max_change", 0) == 0, "pixels outside faces changed"
        cv2.imwrite(str(tmp / "edited.jpg"), cv2.cvtColor(res.image, cv2.COLOR_RGB2BGR))
        return f"{g.n_faces} face(s), {res.report['changed_pixels']} px changed"

    def video():
        import imageio_ffmpeg
        from ..edits.editor import EditRecipe
        from ..video import edit_video
        src = tmp / "clip.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-loop", "1", "-i", image,
                        "-t", "1", "-r", "15", "-vf", "scale=640:-2", "-pix_fmt", "yuv420p", str(src)], check=True)
        st = edit_video(src, tmp / "clip_edited.mp4", EditRecipe(smile=0.3, retouch=0.3), progress=None)
        assert (tmp / "clip_edited.mp4").exists()
        return f"{st.get('frames')} frames"

    def audio():
        from .. import audio as A
        sr = 22050
        y = np.zeros(sr * 6, np.float32)
        for k in range(12):
            i = int(k * 0.5 * sr)
            t = np.arange(int(0.08 * sr)) / sr
            y[i:i + len(t)] += np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.02)
        tempo, beats = A.track_beats(y, sr)
        assert abs(tempo - 120) < 6, tempo
        out = A.normalize(y, sr, -16)
        return f"tempo {tempo:.1f} BPM, {len(beats)} beats, {A.loudness_lufs(out, sr):.1f} LUFS"

    def stems():
        from .. import audio as A
        sr = 44100
        t = np.arange(sr * 4) / sr
        voice = 0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)
        drums = np.zeros_like(t)
        for k in range(8):
            i = int(k * 0.5 * sr)
            drums[i:i + 2000] += np.random.default_rng(k).standard_normal(2000) * np.exp(-np.arange(2000) / 300)
        mix = np.stack([voice + 0.5 * drums] * 2).astype(np.float32)
        out = A.separate_stems(mix, sr)
        assert set(out) >= {"vocals", "drums", "bass", "other"}, list(out)
        return f"stems: {', '.join(out)} ({out['vocals'].shape[-1] / sr:.1f} s)"

    def window():
        from PySide6.QtWidgets import QApplication
        from .main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.photo.open_image(image)
        w.video.add_clips([str(tmp / "clip.mp4")])
        frames = [0]
        w.video.player.video.videoSink().videoFrameChanged.connect(lambda f: frames.__setitem__(0, frames[0] + 1))
        w.video.player.play()
        t = time.time()
        while time.time() - t < 4:
            app.processEvents()
            time.sleep(0.02)
        w.close()
        assert frames[0] > 0, "video player showed no frames"
        return f"window ok, player decoded {frames[0]} frames"

    check("models", models)
    check("ffmpeg", ffmpeg)
    if image:
        check("photo AI edit", photo)
        check("video AI edit", video)
    check("audio analysis", audio)
    from .main_window import stems_available
    if stems_available():                       # full build only (lite builds leave PyTorch out)
        check("stem separation", stems)
    if image:
        check("app window + video player", window, required=False)
    ok = all(r["ok"] or not r.get("required", True) for r in results)
    text = json.dumps({"ok": ok, "platform": sys.platform, "results": results}, indent=1)
    if report:
        Path(report).write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0 if ok else 1
