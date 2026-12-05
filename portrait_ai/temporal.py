"""Temporal tools for video: jitter filtering and muscle-movement event detection."""
from __future__ import annotations

import math

import numpy as np


class OneEuro:
    """One Euro filter (Casiez et al., CHI 2012): smooths jitter while keeping fast motion.

    Works on numpy arrays of any shape. Low speed -> strong smoothing,
    high speed -> little smoothing, so a quick blink is not blurred away.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x

    def reset(self):
        self.x = self.dx = None


def movement_events(t: np.ndarray, v: np.ndarray, on: float = 0.2, off: float = 0.1,
                    min_dur: float = 0.12) -> list[dict]:
    """Split one AU's intensity curve into muscle actions: onset -> apex -> offset.

    FACS describes every action as onset (muscle contracting), apex (held
    peak) and offset (relaxing). Thresholds are measured ABOVE the person's
    resting baseline (5th percentile of the clip), since faces differ at rest
    (e.g. naturally hooded eyes read as a slight 'blink'). Hysteresis avoids
    flicker. A held expression that never relaxes is not an event.
    """
    base = float(np.percentile(v, 5)) if len(v) else 0.0
    v = np.asarray(v) - base
    events, active, start = [], False, 0
    for i, x in enumerate(v):
        if not active and x >= on:
            active, start = True, i
        elif active and x < off:
            active = False
            events.append((start, i))
    if active:
        events.append((start, len(v) - 1))
    out = []
    for s, e in events:
        # extend back/forward to where the muscle began moving / finished relaxing
        while s > 0 and v[s - 1] < v[s] and v[s - 1] > 0.03:
            s -= 1
        while e < len(v) - 1 and v[e + 1] < v[e] and v[e + 1] > 0.03:
            e += 1
        if t[e] - t[s] < min_dur:
            continue
        seg = v[s:e + 1]
        peak = float(seg.max())
        apex_idx = np.where(seg >= 0.9 * peak)[0]
        a0, a1 = s + apex_idx[0], s + apex_idx[-1]
        out.append({
            "start": float(t[s]), "apex_start": float(t[a0]), "apex_end": float(t[a1]),
            "end": float(t[e]), "peak_above_rest": round(peak, 3),
            "onset_s": round(float(t[a0] - t[s]), 3),
            "apex_s": round(float(t[a1] - t[a0]), 3),
            "offset_s": round(float(t[e] - t[a1]), 3),
        })
    return out
