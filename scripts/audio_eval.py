"""Check the audio tools against signals whose right answer is known.

  * beat tracking on a synthesized 120 BPM track (kick, snare, hats, bass, chords in A minor)
  * key estimation on the same track (A minor)
  * noise reduction: RAVDESS speech + noise, SNR before/after vs the clean speech
  * stems: that speech mixed with the synthetic music; how well Demucs recovers the voice (SI-SDR)
  * loudness normalisation and ducking

Usage:  python scripts/audio_eval.py  -> docs/PHASE6_RESULTS.md
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai import audio  # noqa: E402

SR = 44100
rng = np.random.default_rng(0)


def synth_track(bpm=120.0, seconds=20.0):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    y = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    def env(start, dur, decay):
        e = np.zeros(n, np.float32)
        i0, i1 = int(start * SR), min(n, int((start + dur) * SR))
        e[i0:i1] = np.exp(-np.arange(i1 - i0) / (decay * SR))
        return e
    for k in range(int(seconds / beat)):
        s = k * beat
        kick = env(s, 0.25, 0.06) * np.sin(2 * np.pi * (50 + 80 * np.exp(-(t - s).clip(0) / 0.03)) * (t - s).clip(0))
        y += 0.9 * kick
        if k % 2 == 1:
            y += 0.35 * env(s, 0.2, 0.05) * rng.standard_normal(n).astype(np.float32)        # snare
        y += 0.12 * env(s + beat / 2, 0.05, 0.01) * rng.standard_normal(n).astype(np.float32)  # hat
    # chords Am - F - C - G (one per bar) + bass roots
    prog = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    bar = 4 * beat
    for b in range(int(seconds / bar)):
        e = env(b * bar, bar, 1.5)
        for f in prog[b % 4]:
            y += 0.08 * e * np.sin(2 * np.pi * f * t)
        y += 0.2 * e * np.sin(2 * np.pi * prog[b % 4][0] / 2 * t)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-9)
    s = a * ref
    return float(10 * np.log10(np.sum(s ** 2) / (np.sum((est - s) ** 2) + 1e-9)))


def snr(est, ref):
    return float(10 * np.log10(np.sum(ref ** 2) / (np.sum((est - ref) ** 2) + 1e-9)))


def main():
    lines = ["# Phase 6 results: audio tools on signals with known answers", ""]
    music = synth_track()
    t = time.time()
    a = audio.analyze_music(music, SR)
    beats = np.array(a["beats_s"])
    true = np.arange(0, 20, 0.5)
    hit = np.mean([np.min(np.abs(true - b)) < 0.07 for b in beats]) if len(beats) else 0
    lines += ["## Music analysis (synthetic track: 120 BPM, A minor progression Am-F-C-G)", "",
              f"* tempo: **{a['tempo_bpm']} BPM** (true 120)",
              f"* beats: {len(beats)} found (true {len(true)}); {hit:.0%} within 70 ms of a true beat",
              f"* key candidates: {', '.join(f'{k} ({v})' for k, v in a['key_candidates'])} "
              f"(true: A minor / C major, same notes; the progression Am-F-C-G is genuinely ambiguous)",
              f"* loudness: {a['loudness_lufs']} LUFS; analysis took {time.time() - t:.1f} s", ""]

    voice, _ = audio.load(ROOT / "data" / "ravdess" / "videos" / "01-01-03-02-01-01-08.mp4", SR)
    voice = voice / (np.abs(voice).max() + 1e-9) * 0.7
    noise = 0.05 * rng.standard_normal(len(voice)).astype(np.float32)
    noisy = voice + noise
    t = time.time()
    clean = audio.denoise_voice(noisy, SR)
    lines += ["## Speech noise reduction (RAVDESS speech + white noise)", "",
              f"* SNR before: **{snr(noisy, voice):.1f} dB**, after: **{snr(clean, voice):.1f} dB** "
              f"({time.time() - t:.1f} s for {len(voice) / SR:.1f} s of audio)", ""]

    norm = audio.normalize(music, SR, -14.0)
    lines += ["## Loudness normalisation", "",
              f"* music normalised to {audio.loudness_lufs(norm, SR):.1f} LUFS (target -14), "
              f"peak {20 * np.log10(np.abs(norm).max()):.1f} dBFS (ceiling -1)", ""]

    m = music[:len(voice)] * 0.5
    ducked = audio.duck(m, voice, SR, -12)
    env = audio._envelope(voice, SR)
    act = env > np.percentile(env, 30) * 2
    red = 20 * np.log10((np.abs(ducked[act]).mean() + 1e-9) / (np.abs(m[act]).mean() + 1e-9))
    red_idle = 20 * np.log10((np.abs(ducked[~act]).mean() + 1e-9) / (np.abs(m[~act]).mean() + 1e-9))
    lines += ["## Ducking", "",
              f"* music lowered by {red:.1f} dB while the voice speaks, {red_idle:.1f} dB in pauses (target -12 / 0)", ""]

    t = time.time()
    try:
        song = voice + 0.6 * music[:len(voice)]
        stems = audio.separate_stems(song, SR)
        v_est = stems["vocals"].mean(0)[:len(voice)]
        lines += ["## Stem separation (Demucs htdemucs on speech + synthetic music)", "",
                  f"* voice SI-SDR in the mix: **{si_sdr(song, voice):.1f} dB** -> vocals stem: **{si_sdr(v_est, voice):.1f} dB** "
                  f"({time.time() - t:.0f} s on CPU for {len(voice) / SR:.1f} s)", ""]
    except Exception as e:
        lines += ["## Stem separation", "", f"* failed: {e}", ""]

    out = "\n".join(lines)
    (ROOT / "docs" / "PHASE6_RESULTS.md").write_text(out, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
