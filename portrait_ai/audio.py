"""Phase 6: music and audio tools for portrait videos.

  analyze_music   tempo, beat times, onsets, loudness (LUFS), musical key
  separate_stems  vocals / drums / bass / other with Demucs (htdemucs, MIT licence)
  denoise_voice   spectral-gating noise reduction for speech
  normalize       loudness normalisation to a LUFS target with a peak ceiling
  duck            lower music under speech (sidechain-style), smooth attack/release
  snap_to_beats   move edit points to the nearest beat (for beat-synced cuts)
  mix             voice + music with ducking, normalised

Everything runs locally on CPU. Audio is float32 mono or (channels, samples).
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# ------------------------------------------------------------------ I/O
def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def load(path: str | Path, sr: int | None = 44100, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load audio from an audio OR video file (video audio is extracted with ffmpeg)."""
    import soundfile as sf
    path = Path(path)
    try:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.T
    except Exception:
        ff = _ffmpeg()
        if not ff:
            raise
        tmp = Path(tempfile.mkdtemp()) / "a.wav"
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "2", str(tmp)], check=True)
        y, file_sr = sf.read(str(tmp), dtype="float32", always_2d=True)
        y = y.T
        shutil.rmtree(tmp.parent, ignore_errors=True)
    if mono:
        y = y.mean(0)
    if sr and file_sr != sr:
        import librosa
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        file_sr = sr
    return y.astype(np.float32), file_sr


def save(path: str | Path, y: np.ndarray, sr: int):
    import soundfile as sf
    sf.write(str(path), y.T if y.ndim == 2 else y, sr)


# ------------------------------------------------------------------ analysis
def loudness_lufs(y: np.ndarray, sr: int) -> float:
    import pyloudnorm as pyln
    data = y.T if y.ndim == 2 else y
    return float(pyln.Meter(sr).integrated_loudness(data))


def estimate_keys(y: np.ndarray, sr: int, top: int = 3) -> list[tuple[str, float]]:
    """Candidate keys, best first: average chroma (harmonic part only) correlated with
    Krumhansl-Kessler profiles. Keys sharing most notes (relative major/minor, IV/V) are
    often close, so the top few are returned rather than a single answer."""
    import librosa
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=sr).mean(1)
    scores = []
    for i in range(12):
        for prof, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            scores.append((f"{KEYS[i]} {mode}", float(np.corrcoef(chroma, np.roll(prof, i))[0, 1])))
    return sorted(scores, key=lambda kv: -kv[1])[:top]


def estimate_key(y: np.ndarray, sr: int) -> tuple[str, float]:
    return estimate_keys(y, sr, 1)[0]


def track_beats(y: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """Tempo and beat times. Beat PHASE uses an onset envelope that weights the low band
    (kick, bass) twice: hi-hats on the off-beat otherwise pull the beats half a beat early."""
    import librosa
    hop = 512
    full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_mels=32, fmax=250)
    env = full / (full.max() + 1e-9) + 2 * low / (low.max() + 1e-9)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, units="time")
    beats = np.asarray(beats)
    if len(beats) >= 4:
        # librosa's global tempo is quantised (117.5 vs 120 at 22 kHz); the beats themselves are
        # placed accurately, so report the tempo implied by their median spacing
        return float(60.0 / np.median(np.diff(beats))), beats
    return float(np.atleast_1d(tempo)[0]), beats


def analyze_music(y: np.ndarray, sr: int) -> dict:
    import librosa
    mono = y.mean(0) if y.ndim == 2 else y
    tempo, beats = track_beats(mono, sr)
    onsets = librosa.onset.onset_detect(y=mono, sr=sr, units="time")
    keys = estimate_keys(mono, sr)
    return {"duration_s": round(len(mono) / sr, 2), "tempo_bpm": round(tempo, 1),
            "beats_s": [round(float(b), 3) for b in beats], "onsets_s": [round(float(o), 3) for o in onsets],
            "loudness_lufs": round(loudness_lufs(mono, sr), 1), "key": keys[0][0],
            "key_confidence": round(keys[0][1], 2), "key_candidates": [(k, round(v, 2)) for k, v in keys]}


def snap_to_beats(times: list[float], beats: list[float], max_shift: float = 0.25) -> list[float]:
    """Move each edit point to the nearest beat if within max_shift seconds."""
    b = np.asarray(beats)
    out = []
    for t in times:
        if len(b) == 0:
            out.append(t); continue
        j = int(np.argmin(np.abs(b - t)))
        out.append(float(b[j]) if abs(b[j] - t) <= max_shift else float(t))
    return out


# ------------------------------------------------------------------ processing
def normalize(y: np.ndarray, sr: int, target_lufs: float = -14.0, peak_db: float = -1.0) -> np.ndarray:
    """Loudness-normalise to target_lufs (-14 streaming music, -16 speech), then cap the peak."""
    out = y
    for _ in range(2):                 # second pass recovers loudness the limiter took away
        cur = loudness_lufs(out, sr)
        if not np.isfinite(cur):
            return y
        out = _limit(out * (10 ** ((target_lufs - cur) / 20)), peak_db)
    return out.astype(np.float32)


def _limit(out: np.ndarray, peak_db: float) -> np.ndarray:
    ceiling = 10 ** (peak_db / 20)
    peak = np.abs(out).max()
    if peak > ceiling:          # soft-knee limiter: tanh above 80% of the ceiling
        k = 0.8 * ceiling
        a = np.abs(out)
        over = a > k
        out = out.copy()
        out[over] = np.sign(out[over]) * (k + (ceiling - k) * np.tanh((a[over] - k) / (ceiling - k)))
    return out


def denoise_voice(y: np.ndarray, sr: int, strength: float = 0.9, stationary: bool = True) -> np.ndarray:
    """Spectral gating. stationary=True suits steady hiss/hum/fans (the usual case);
    stationary=False adapts to changing noise (traffic, crowds) but removes less."""
    import noisereduce as nr
    return nr.reduce_noise(y=y, sr=sr, prop_decrease=strength, stationary=stationary).astype(np.float32)


def _envelope(y: np.ndarray, sr: int, win_s: float = 0.05) -> np.ndarray:
    mono = y.mean(0) if y.ndim == 2 else y
    n = max(1, int(win_s * sr))
    return np.sqrt(np.convolve(mono ** 2, np.ones(n) / n, mode="same"))


def duck(music: np.ndarray, voice: np.ndarray, sr: int, amount_db: float = -12.0,
         attack_s: float = 0.08, release_s: float = 0.4) -> np.ndarray:
    """Lower the music by amount_db wherever the voice is active."""
    n = min(music.shape[-1], voice.shape[-1])
    env = _envelope(voice[..., :n], sr)
    thr = max(1e-4, np.percentile(env, 30) * 2)
    active = (env > thr).astype(np.float32)
    # one-pole attack/release smoothing of the gain, computed at 200 Hz then interpolated
    rate = 200
    step = max(1, sr // rate)
    g_floor = 10 ** (amount_db / 20)
    target = 1 - active[::step] * (1 - g_floor)
    a_att, a_rel = np.exp(-1 / (attack_s * rate)), np.exp(-1 / (release_s * rate))
    gk = np.empty(len(target), np.float32)
    g = 1.0
    for i, t in enumerate(target):
        a = a_att if t < g else a_rel
        g = a * g + (1 - a) * t
        gk[i] = g
    gain = np.interp(np.arange(n), np.arange(len(gk)) * step, gk).astype(np.float32)
    return (music[..., :n] * gain).astype(np.float32)


def mix(voice: np.ndarray, music: np.ndarray, sr: int, duck_db: float = -12.0, music_level_db: float = -8.0,
        target_lufs: float = -16.0) -> np.ndarray:
    """Voice over music: denoise-free mix with ducking, then loudness-normalised."""
    n = min(len(voice), music.shape[-1])
    m = music[..., :n] * (10 ** (music_level_db / 20))
    m = duck(m, voice[:n], sr, duck_db)
    if m.ndim == 2:
        m = m.mean(0)
    return normalize(voice[:n] + m, sr, target_lufs)


# ------------------------------------------------------------------ stems
def separate_stems(y: np.ndarray, sr: int, model: str = "htdemucs") -> dict[str, np.ndarray]:
    """Split a song into vocals / drums / bass / other (Demucs). First use downloads ~80 MB of weights."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    net = get_model(model)
    net.eval()
    if y.ndim == 1:
        y = np.stack([y, y])
    if sr != net.samplerate:
        import librosa
        y = np.stack([librosa.resample(c, orig_sr=sr, target_sr=net.samplerate) for c in y])
    wav = torch.from_numpy(y).float()
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(net, wav[None], device="cpu", split=True, overlap=0.25, progress=False)[0]
    out = out * (ref.std() + 1e-8) + ref.mean()
    stems = {name: out[i].numpy() for i, name in enumerate(net.sources)}
    if sr != net.samplerate:
        import librosa
        stems = {k: np.stack([librosa.resample(c, orig_sr=net.samplerate, target_sr=sr) for c in v]) for k, v in stems.items()}
    return stems
