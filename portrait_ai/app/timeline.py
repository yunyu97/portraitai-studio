"""Video timeline: clips in order, each trimmed and optionally AI-edited, plus a music track.

Rendering (all local, via ffmpeg + the portrait_ai modules):
  1. each clip is trimmed and conformed to the project size / fps (letterboxed)
  2. clips with an AI recipe go through portrait_ai.video.edit_video (temporally consistent)
  3. clips are concatenated
  4. the audio is rebuilt: clip sound + music (ducked under speech) normalised to -16 LUFS

`snap_cuts_to_beats` moves clip ends so every cut lands on a beat of the music.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": fps, "duration": float(n / fps) if n > 0 else 0.0}
    cap.release()
    return info


@dataclass
class Clip:
    path: str
    in_s: float = 0.0
    out_s: float | None = None          # None = to the end
    recipe: dict = field(default_factory=dict)   # EditRecipe fields; empty = no AI edit

    @property
    def duration(self) -> float:
        end = self.out_s if self.out_s is not None else probe(self.path)["duration"]
        return max(0.0, end - self.in_s)


@dataclass
class Timeline:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    clips: list[Clip] = field(default_factory=list)
    music: str | None = None
    music_level_db: float = -8.0
    duck_db: float = -12.0
    # "background": music under the clips, lowered while someone speaks (ducking).
    # "beat_mix": the song is lined up with the beat of the clips' own sound (e.g. a guitar), no ducking.
    music_mode: str = "background"
    stretch_music: bool = True          # beat_mix: stretch the song to the clips' tempo (else keep its tempo)
    music_nudge_beats: float = 0.0      # beat_mix: move the song later (+) or earlier (-) by this many beats

    def clips_audio(self, sr: int = 44100) -> np.ndarray:
        """The clips' own sound, trimmed and laid end to end (mono; silence where a clip has none)."""
        ff = ffmpeg_exe()
        parts = []
        for c in self.clips:
            dur = c.duration
            raw = subprocess.run([ff, "-v", "error", "-ss", f"{c.in_s:.3f}", "-t", f"{dur:.3f}", "-i", c.path,
                                  "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
            y = np.frombuffer(raw, np.float32)
            n = int(round(dur * sr))
            parts.append(np.pad(y, (0, max(0, n - len(y))))[:n])
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def match_music(self, sr: int = 44100, out_wav: str | Path | None = None) -> dict:
        """Beat-match the song to the clips' sound. Writes the aligned song (WAV, starts with the video)
        to out_wav if given. Returns the analysis without the audio."""
        from .. import audio
        base = self.clips_audio(sr)
        song, _ = audio.load(self.music, sr)
        r = audio.beat_match(base, song, sr, stretch=self.stretch_music, nudge_beats=self.music_nudge_beats)
        self._match_cache = (r["stretched"], r["auto_shift_s"], r["beat_s"], len(base), sr)
        if out_wav:
            audio.save(out_wav, r["song"], sr)
        return {k: v for k, v in r.items() if k not in ("song", "stretched")}

    def renudge(self, out_wav: str | Path) -> float:
        """Re-place the last matched song with the current nudge, without re-analysing (instant)."""
        from .. import audio
        stretched, auto_shift, beat, n, sr = self._match_cache
        shift = auto_shift - self.music_nudge_beats * beat
        audio.save(out_wav, audio.place_song(stretched, shift, n, sr), sr)
        return shift

    def cut_times(self) -> list[float]:
        t, cuts = 0.0, []
        for c in self.clips[:-1]:
            t += c.duration
            cuts.append(t)
        return cuts

    def snap_cuts_to_beats(self, max_shift: float = 0.35) -> list[float]:
        """Trim/extend clip ends so each cut lands on the nearest music beat."""
        if not self.music or len(self.clips) < 2:
            return []
        from .. import audio
        if self.music_mode == "beat_mix":             # snap to the song's beats as it will be heard (aligned)
            y = self.match_and_load(22050)
            sr = 22050
        else:
            y, sr = audio.load(self.music, 22050)
        _, beats = audio.track_beats(y, sr)
        snapped = audio.snap_to_beats(self.cut_times(), list(beats), max_shift)
        start = 0.0
        for c, cut in zip(self.clips[:-1], snapped):
            src_len = probe(c.path)["duration"]
            c.out_s = float(np.clip(c.in_s + (cut - start), c.in_s + 0.2, src_len))
            start += c.duration
        return snapped

    def match_and_load(self, sr: int) -> np.ndarray:
        from .. import audio
        base = self.clips_audio(sr)
        song, _ = audio.load(self.music, sr)
        return audio.beat_match(base, song, sr, stretch=self.stretch_music, nudge_beats=self.music_nudge_beats)["song"]

    # ---- persistence ---------------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, s: str) -> "Timeline":
        d = json.loads(s)
        d["clips"] = [Clip(**c) for c in d["clips"]]
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known and not k.startswith("_")})

    # ---- render --------------------------------------------------------------------
    def render(self, out: str | Path, progress=print) -> dict:
        from ..edits.editor import EditRecipe
        from ..video import edit_video
        from .. import audio
        out = Path(out)
        ff = ffmpeg_exe()
        tmp = Path(tempfile.mkdtemp(prefix="portrait_timeline_"))
        parts = []
        W, H, fps = self.width, self.height, self.fps
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
              f"fps={fps},format=yuv420p")
        for k, c in enumerate(self.clips):
            progress(f"clip {k + 1}/{len(self.clips)}: {Path(c.path).name}")
            seg = tmp / f"seg{k}.mp4"
            cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{c.in_s:.3f}", "-i", c.path]
            if c.out_s is not None:
                cmd += ["-t", f"{c.out_s - c.in_s:.3f}"]
            # every part gets an audio track (silent if the source has none) so concat stays in sync
            cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-map", "0:v:0", "-map", "0:a:0?",
                    "-map", "1:a:0", "-shortest", "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", str(seg)]
            subprocess.run(cmd, check=True)
            if c.recipe:
                edited = tmp / f"seg{k}_ai.mp4"
                edit_video(seg, edited, EditRecipe(**c.recipe), progress=None)
                seg = edited
            parts.append(seg)
        listfile = tmp / "list.txt"
        listfile.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
        joined = tmp / "joined.mp4"
        subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listfile),
                        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-c:a", "aac", str(joined)], check=True)
        info = {"clips": len(parts), "duration_s": round(probe(joined)["duration"], 2)}
        # audio: clip sound + ducked music, normalised
        sr = 44100
        voice, _ = audio.load(joined, sr)
        if self.music and self.music_mode == "beat_mix":
            progress("beat-matching the song to the clips' sound")
            music, _ = audio.load(self.music, sr)
            r = audio.beat_match(voice, music, sr, stretch=self.stretch_music, nudge_beats=self.music_nudge_beats)
            mixed = audio.normalize(voice + r["song"] * 10 ** (self.music_level_db / 20), sr, -16.0)
            info["music"] = Path(self.music).name
            info["beat_match"] = {k: r[k] for k in ("tempo_song", "tempo_base", "rate", "shift_s", "nudge_beats",
                                                     "keys", "aligned")}
        elif self.music:
            progress("mixing music")
            music, _ = audio.load(self.music, sr)
            if len(music) < len(voice):
                music = np.tile(music, int(np.ceil(len(voice) / len(music))))
            mixed = audio.mix(voice, music[:len(voice)], sr, self.duck_db, self.music_level_db)
            info["music"] = Path(self.music).name
        else:
            mixed = audio.normalize(voice, sr, -16.0) if np.abs(voice).max() > 1e-4 else voice
        wav = tmp / "mix.wav"
        audio.save(wav, mixed, sr)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(joined), "-i", str(wav), "-map", "0:v:0",
                        "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)], check=True)
        shutil.rmtree(tmp, ignore_errors=True)
        info["output"] = str(out)
        return info
