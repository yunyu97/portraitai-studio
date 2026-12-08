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
        return 60.0 / beat_period(beats), beats
    return float(np.atleast_1d(tempo)[0]), beats


def beat_period(beats: np.ndarray) -> float:
    """Seconds per beat from a straight-line fit through all beat times. Each beat is quantised to the
    analysis hop (23 ms at 22 kHz), so the median spacing can be off by 2%; the fit averages that out
    and also bridges a missed or extra beat."""
    b = np.asarray(beats, float)
    p0 = float(np.median(np.diff(b)))
    k = np.round((b - b[0]) / p0)
    keep = np.abs(b - (b[0] + k * p0)) < 0.35 * p0
    if keep.sum() < 3:
        return p0
    return float(np.polyfit(k[keep], b[keep], 1)[0])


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


# ------------------------------------------------------------------ beat-matched mixing
_SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def _scale_notes(key: str) -> set[int]:
    tonic, mode = key.split()
    return {(KEYS.index(tonic) + s) % 12 for s in _SCALES[mode]}


def keys_compatible(key_a: str, key_b: str) -> tuple[bool, int]:
    """Two keys sound fine together when their scales share at least 6 of 7 notes
    (same key, relative major/minor, or one step round the circle of fifths)."""
    shared = len(_scale_notes(key_a) & _scale_notes(key_b))
    return shared >= 6, shared


def _pulse(y: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Onset envelope with the low band (kick, bass, a guitar's root notes) counted twice: the main beat is
    carried by the low end, while hi-hats and off-beat chords sit between beats."""
    import librosa
    full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_mels=32, fmax=250)
    return full / (full.max() + 1e-9) + 2 * low / (low.max() + 1e-9)


def beat_grid(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    """A steady beat grid fitted to the onsets: (period s, first-beat time s, confidence 0..1).

    The beat tracker's own beat times sit on a coarse tempo grid; for lining two recordings up we
    need the period to ~0.1%. Every onset votes with its strength for each candidate period near the
    tracker's estimate (phase-locking value); the best period and its phase define the grid."""
    import librosa
    hop = 128
    env = _pulse(y, sr, hop)
    env = np.maximum(env - np.median(env), 0)
    t = np.arange(len(env)) * hop / sr
    tempo0, beats0 = track_beats(y, sr)
    p0 = 60.0 / tempo0
    periods = p0 * np.linspace(0.94, 1.06, 481)
    ph = np.exp(2j * np.pi * t[None, :] / periods[:, None])
    plv = np.abs(ph @ env) / (env.sum() + 1e-9)
    i = int(np.argmax(plv))
    p = float(periods[i])
    phase = float(np.angle(ph[i] @ env))
    first = (phase / (2 * np.pi) * p) % p
    return p, first, float(plv[i])


def _grid(period: float, first: float, length_s: float) -> np.ndarray:
    return first + period * np.arange(int(max(0.0, length_s - first) / period) + 1)


def _alignment(base_beats: np.ndarray, song_beats: np.ndarray, shift: float, tol: float = 0.06) -> float:
    """Fraction of base beats that have a song beat within `tol` s, when song time = timeline time + shift."""
    if len(base_beats) == 0 or len(song_beats) == 0:
        return 0.0
    moved = song_beats - shift
    idx = np.clip(np.searchsorted(moved, base_beats), 1, len(moved) - 1)
    near = np.minimum(np.abs(moved[idx] - base_beats), np.abs(moved[idx - 1] - base_beats))
    return float(np.mean(near <= tol))


def _loudness_gain(ref: np.ndarray, y: np.ndarray, sr: int) -> float:
    """Gain that brings y to the loudness (LUFS) of ref; 1.0 if either is silent."""
    try:
        lr, ly = loudness_lufs(ref, sr), loudness_lufs(y, sr)
    except Exception:
        return 1.0
    if not (np.isfinite(lr) and np.isfinite(ly)):
        return 1.0
    return float(np.clip(10 ** ((lr - ly) / 20), 0.05, 20.0))


def place_song(song: np.ndarray, shift_s: float, n: int, sr: int) -> np.ndarray:
    """The song as heard under the video: skip shift_s seconds of it (negative = start later), length n."""
    s0 = int(round(shift_s * sr))
    y = song[s0:] if s0 >= 0 else np.concatenate([np.zeros(-s0, np.float32), song])
    return np.pad(y, (0, max(0, n - len(y))))[:n].astype(np.float32)


def beat_match(base: np.ndarray, song: np.ndarray, sr: int, stretch: bool = True,
               max_stretch: float = 0.25, quality_stretch: float = 0.08, nudge_beats: float = 0.0) -> dict:
    """Line a song up with the beat of another recording (e.g. a guitar in the video).

    stretch=True : time-stretch the song to the base recording's tempo, then align the beats.
    stretch=False: keep the song's own tempo; shift it so that as many beats as possible coincide.
    Returns {"song": aligned mono song, same length as base, "shift_s": seconds skipped at the song's
    start (negative = song starts later), "rate", "tempo_base", "tempo_song", "aligned" (fraction of the
    base's beats with a song beat within 60 ms), "keys", "keys_compatible", "warnings"}."""
    import librosa
    base = base.mean(0) if base.ndim == 2 else base
    song = song.mean(0) if song.ndim == 2 else song
    n = len(base)
    loud = np.abs(base).max() > 1e-3
    pb, fb, cb = beat_grid(base, sr) if loud else (0.5, 0.0, 0.0)
    ps, fs, cs = beat_grid(song, sr)
    tb, ts = 60.0 / pb, 60.0 / ps
    bb, bs = _grid(pb, fb, n / sr), _grid(ps, fs, len(song) / sr)
    out = {"tempo_base": round(tb, 1), "tempo_song": round(ts, 1), "rate": 1.0, "warnings": [],
           "beat_confidence": (round(cb, 2), round(cs, 2))}
    if not loud or cb < 0.15 or len(bb) < 4:
        out["warnings"].append("The clips' own sound has no clear beat, so the song simply starts with the video.")
        out.update(song=np.pad(song, (0, max(0, n - len(song))))[:n], shift_s=0.0, aligned=0.0)
        _add_keys(out, base, song, sr)
        return out

    if stretch:
        # pick the tempo relation closest to 1 (beat trackers sometimes report half or double tempo)
        rate = min((tb / ts * k for k in (0.5, 1.0, 2.0)), key=lambda r: abs(np.log(r)))
        if abs(rate - 1) > max_stretch:
            out["warnings"].append(
                f"Tempos too far apart to stretch cleanly ({ts:.0f} vs {tb:.0f} BPM): kept the song's tempo instead.")
        else:
            if abs(rate - 1) > quality_stretch:
                out["warnings"].append(f"The song is stretched by {100 * (rate - 1):+.0f}%; "
                                       "stretches beyond about 8% can sound a little smeared.")
            if abs(rate - 1) > 0.002:
                song = librosa.effects.time_stretch(song, rate=rate).astype(np.float32)
                bs = bs / rate
            out["rate"] = round(float(rate), 4)

    # shift: match the whole rhythm pattern (onset envelopes), not just beat positions; hi-hats between
    # beats line up at half-beat shifts too, so beat grids alone cannot tell on-beat from off-beat
    from scipy.signal import fftconvolve
    hop = 256
    song_len = len(song) / sr
    max_skip = max(0.0, min(song_len - 1.0, 30.0))
    eb, es = _pulse(base, sr, hop), _pulse(song, sr, hop)
    eb = (eb - eb.mean()) / (eb.std() + 1e-9)
    es = (es - es.mean()) / (es.std() + 1e-9)
    xc = fftconvolve(es, eb[::-1], mode="full")          # xc[k + len(eb) - 1] = sum_t eb[t] * es[t + k]
    lags = np.arange(-len(eb) + 1, len(es))
    lag_s = lags * hop / sr
    full = max(0.0, (len(es) - len(eb)) * hop / sr)        # shifts where the song covers the whole video
    ok = (lag_s >= -0.75) & (lag_s <= max(min(max_skip, full), 0.0))
    score = np.where(ok, xc / len(eb), -np.inf)
    score = score - 1e-3 * np.abs(lag_s)                   # tie-break: prefer starting near the song's start
    shift = float(lag_s[int(np.argmax(score))])
    # refine to ~5 ms around it
    best, best_v = shift, -np.inf
    for d in np.arange(shift - 0.02, shift + 0.0201, 0.0025):
        frac = d * sr / hop
        k0 = int(np.floor(frac)); w = frac - k0
        v = 0.0
        for k, wt in ((k0, 1 - w), (k0 + 1, w)):
            a = eb[max(0, -k):]; b = es[max(0, k):]; m = min(len(a), len(b))
            v += wt * (float(np.dot(a[:m], b[:m])) / max(m, 1) if m > 0 else 0.0)
        if v > best_v:
            best, best_v = float(d), v
    shift = best
    auto_shift = shift
    shift = shift - nudge_beats * pb                     # nudge > 0: the song comes later by that many beats
    # same perceived loudness as the clips' own sound, so a loud clip (street drums) cannot bury the song;
    # the music-level slider then works relative to this (0 dB = equally loud)
    gain = _loudness_gain(base, place_song(song, auto_shift, n, sr), sr)
    song = (song * gain).astype(np.float32)
    out["level_matched_db"] = round(20 * np.log10(gain), 1)
    out.update(song=place_song(song, shift, n, sr), stretched=song, shift_s=round(shift, 3),
               auto_shift_s=round(auto_shift, 3), beat_s=round(pb, 4), nudge_beats=nudge_beats,
               aligned=round(_alignment(bb, bs, shift), 3))
    out["warnings"].append("The tempo match is exact, but which beat counts as 'the' beat can differ between "
                           "instruments: listen to the preview, and if the song sits between the clips' beats, "
                           "nudge it by half a beat.")
    if not stretch and abs(tb / ts - 1) > 0.02 and min(abs(np.log(tb / ts * k)) for k in (0.5, 1, 2)) > 0.02:
        out["warnings"].append(f"Different tempos ({ts:.0f} vs {tb:.0f} BPM): beats line up at the start and drift "
                               "apart later. Choose 'Stretch' to keep them together.")
    _add_keys(out, base, song, sr)
    return out


def _add_keys(out: dict, base, song, sr):
    out.update(_key_info(base, song, sr))
    if out.get("key_warning"):
        out["warnings"].append(out["key_warning"])


def harmonic_share(y: np.ndarray, sr: int) -> float:
    """Share of the energy that is pitched (harmonic) rather than percussive: drums alone score about 0.55,
    songs and strummed instruments 0.75 or more. Below about 0.65 a musical key means little."""
    import librosa
    S = np.abs(librosa.stft(y[: sr * 30]))
    H, P = librosa.decompose.hpss(S)
    h, p = float((H ** 2).sum()), float((P ** 2).sum())
    return h / (h + p + 1e-12)


def _key_info(base: np.ndarray, song: np.ndarray, sr: int) -> dict:
    if harmonic_share(base, sr) < 0.65 or harmonic_share(song, sr) < 0.65:
        return {"keys": ("no clear key (mostly percussion)", estimate_key(song, sr)[0]), "keys_compatible": True}
    kb, ks = estimate_key(base, sr)[0], estimate_key(song, sr)[0]
    ok, shared = keys_compatible(kb, ks)
    info = {"keys": (kb, ks), "keys_compatible": ok}
    if not ok:
        info["key_warning"] = (f"Keys may clash: the clips sound like {kb}, the song like {ks} "
                               f"(their scales share {shared} of 7 notes).")
    return info
