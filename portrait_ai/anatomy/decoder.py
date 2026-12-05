"""Learned AU decoder: blendshapes + anatomical geometry -> FACS AU intensities.

Trained by scripts/train_decoder.py (teacher: LibreFace on RAVDESS; see
docs/PHASE2_RESULTS.md). Pure numpy at runtime, so the app needs no PyTorch.

It outputs 12 bilateral AUs on the FACS 0..5 scale. They are combined with
the rule layer in facs.py: learned values replace the rule values for those
AUs, and the left/right split comes from the blendshapes' own asymmetry.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import paths
from ..perception.face import FaceResult
from . import geometry
from .facs import action_units

FACS_GRADES = "-ABCDE"  # 0 none, A trace, B slight, C marked, D severe, E maximum


def facs_grade(intensity_0_5: float) -> str:
    """FACS letter grade for a 0..5 intensity (rounded)."""
    return FACS_GRADES[int(np.clip(round(intensity_0_5), 0, 5))]


def _gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


class AUDecoder:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.au_codes = [str(c) for c in d["au_codes"]]
        self.feature_names = [str(n) for n in d["feature_names"]]
        self.mean, self.scale = d["mean"], d["scale"]
        self.use_baseline = bool(d["use_person_baseline"])
        self.kind = str(d["kind"])
        self.rule_codes = [str(c) for c in d["rule_codes"]] if "rule_codes" in d else []
        self.use_rule = d["use_rule"].astype(bool) if "use_rule" in d else np.zeros(len(self.au_codes), bool)
        self.rule_p99 = d["rule_p99"] if "rule_p99" in d else None
        self.cal_grid = d["cal_grid"] if "cal_grid" in d else None
        self.cal_curve = d["cal_curve"] if "cal_curve" in d else None
        self.layers = []
        i = 0
        while f"W{i}" in d:
            self.layers.append((d[f"W{i}"], d[f"b{i}"]))
            i += 1
        self.emo = None
        self.emo_codes: list[str] = []
        if "emo_W" in d:
            self.emo = ([str(x) for x in d["emo_labels"]], d["emo_W"], d["emo_b"], d["emo_mean"], d["emo_scale"])
            self.emo_codes = [str(c) for c in d["emo_codes"]] if "emo_codes" in d else self.au_codes
        self.emo_source = str(d["emo_source"]) if "emo_source" in d else "merged"
        self._history: list[np.ndarray] = []

    @staticmethod
    def available(mode: str = "photo") -> bool:
        return (paths.MODELS / f"au_decoder_{mode}.npz").exists()

    @classmethod
    def load(cls, mode: str = "photo") -> "AUDecoder | None":
        p = paths.MODELS / f"au_decoder_{mode}.npz"
        return cls(p) if p.exists() else None

    def reset(self):
        self._history.clear()

    def features(self, face: FaceResult) -> np.ndarray:
        x = geometry.feature_vector(face)
        if self.rule_codes:   # anatomy-prior inputs: the rule layer's AU values
            rule = action_units(face.blendshapes)
            x = np.concatenate([x, np.array([np.mean(rule[c]) for c in self.rule_codes], np.float32)])
        if self.use_baseline:
            # running per-person median: the face's own resting shape so far
            self._history.append(x)
            if len(self._history) > 900:
                self._history = self._history[-900:]
            base = np.median(np.stack(self._history), axis=0)
            x = np.concatenate([x, x - base])
        return x

    def predict_x(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / self.scale
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = _gelu(h)
        if len(self.layers) > 1:
            h = 1 / (1 + np.exp(-h))      # MLP ends in a sigmoid
        return np.clip(h * 5.0, 0, 5)     # FACS 0..5

    def __call__(self, face: FaceResult) -> dict[str, float]:
        """AU code -> intensity on the FACS 0..5 scale, for the AUs where the learned model wins.

        AUs where the rule layer scored better on held-out actors are left out,
        so merge_with_rules keeps the rule value for them.
        """
        v = self.predict_x(self.features(face))
        if self.cal_curve is not None:   # undo the shrink toward the mean (quantile mapping, per AU)
            v = np.array([np.interp(x / 5.0, self.cal_grid, self.cal_curve[j]) * 5.0 for j, x in enumerate(v)])
        if self.rule_p99 is not None:
            # Out-of-range guard: when the rule layer sees a stronger action than anything in
            # the training data, don't let the learned model extrapolate downward.
            rule = action_units(face.blendshapes)
            for j, c in enumerate(self.au_codes):
                r = float(np.mean(rule[c]))
                w = float(np.clip((r - self.rule_p99[j]) / 0.15, 0, 1))
                if w > 0:
                    v[j] = (1 - w) * v[j] + w * max(v[j], r * 5.0)
        return {c: float(x) for c, x, rule in zip(self.au_codes, v, self.use_rule) if not rule}

    def clip_emotion_from_records(self, faces: list[dict]) -> dict[str, float] | None:
        """Clip emotion from analyze.py face records ('aus' merged, 'aus_rules' raw rule values)."""
        if self.emo is None or not faces:
            return None
        merged = np.array([[np.mean(f["aus"][c]) for c in self.emo_codes] for f in faces])
        rules = np.array([[f["aus_rules"][c] for c in self.emo_codes] for f in faces])
        return self.clip_emotion({"rules": rules, "merged": merged}.get(self.emo_source, merged),
                                 second=merged if self.emo_source == "both" else None)

    def clip_emotion(self, au_sequence: np.ndarray, second: np.ndarray | None = None) -> dict[str, float] | None:
        """Emotion probabilities for a whole clip from its AU sequence (T, len(emo_codes)), 0..1 scale."""
        if self.emo is None or len(au_sequence) == 0:
            return None
        labels, W, b, m, s = self.emo
        def summary(A):
            A = np.asarray(A)
            return np.concatenate([A.mean(0), np.percentile(A, 90, axis=0), A.max(0)])
        f = summary(au_sequence) if second is None else np.concatenate([summary(au_sequence), summary(second)])
        z = ((f - m) / s) @ W + b
        p = np.exp(z - z.max()); p /= p.sum()
        return dict(zip(labels, map(float, p)))


def merge_with_rules(rule_aus: dict[str, tuple[float, float]], learned: dict[str, float]
                     ) -> dict[str, tuple[float, float]]:
    """Replace rule AUs with learned ones (0..1), keeping the rule layer's left/right ratio."""
    out = dict(rule_aus)
    for code, v5 in learned.items():
        v = v5 / 5.0
        if code in out:
            r, l = out[code]
            m = (r + l) / 2
            if m > 0.05:                       # keep the face's own asymmetry
                out[code] = (float(np.clip(v * r / m, 0, 1)), float(np.clip(v * l / m, 0, 1)))
            else:
                out[code] = (v, v)
        else:
            out[code] = (v, v)
    return out
