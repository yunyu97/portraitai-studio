"""Tests for the anatomy layer. Run:  python -m pytest tests   (or: python tests/test_anatomy.py)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from portrait_ai.anatomy import facs  # noqa: E402
from portrait_ai.temporal import OneEuro, movement_events  # noqa: E402


def bs(**kw):
    """Blendshape dict with everything 0 except the given values."""
    return {**{n: 0.0 for au in facs.ACTION_UNITS.values() for n in au.blend_r + au.blend_l}, **kw}


def test_every_au_muscle_exists():
    for au in facs.ACTION_UNITS.values():
        for m in au.muscles:
            assert m in facs.MUSCLES, (au.code, m)


def test_every_muscle_landmark_has_a_mirror():
    for m in facs.MUSCLES.values():
        for _, chain in facs.muscle_strands(m):
            assert all(0 <= i < 478 for i in chain)


def test_duchenne_smile_is_happy_and_genuine():
    # What MediaPipe reports for a real smile: lip corners + squint + brow down, no cheekSquint
    aus = facs.action_units(bs(mouthSmileLeft=0.9, mouthSmileRight=0.9, eyeSquintLeft=0.7,
                               eyeSquintRight=0.7, browDownLeft=0.8, browDownRight=0.8))
    emo = facs.emotions(aus)
    assert max(emo, key=emo.get) == "happiness"
    assert emo["anger"] < 0.2
    assert facs.smile_genuineness(aus) > 0.7


def test_social_smile_is_not_genuine():
    aus = facs.action_units(bs(mouthSmileLeft=0.8, mouthSmileRight=0.8))
    assert facs.smile_genuineness(aus) < 0.3


def test_frown_without_smile_stays_corrugator():
    aus = facs.action_units(bs(browDownLeft=0.8, browDownRight=0.8, eyeSquintLeft=0.6, eyeSquintRight=0.6))
    assert aus["AU4"][0] > 0.7 and aus["AU6"][0] < 0.1 and aus["AU7"][0] > 0.5
    assert facs.smile_genuineness(aus) is None


def test_one_sided_smile_reads_as_contempt():
    aus = facs.action_units(bs(mouthSmileLeft=0.7, mouthDimpleLeft=0.4))
    emo = facs.emotions(aus)
    assert emo["contempt"] > emo["happiness"]


def test_surprise():
    aus = facs.action_units(bs(browInnerUp=0.8, browOuterUpLeft=0.8, browOuterUpRight=0.8,
                               eyeWideLeft=0.7, eyeWideRight=0.7, jawOpen=0.7))
    emo = facs.emotions(aus)
    assert max(emo, key=emo.get) == "surprise"


def test_movement_events_onset_apex_offset():
    t = np.arange(0, 3, 1 / 30)
    v = np.clip(np.interp(t, [0, 0.5, 1.0, 1.8, 2.3, 3], [0.05, 0.05, 0.8, 0.8, 0.05, 0.05]), 0, 1)
    ev = movement_events(t, v)
    assert len(ev) == 1
    e = ev[0]
    assert abs(e["onset_s"] - 0.45) < 0.15 and abs(e["apex_s"] - 0.8) < 0.15


def test_movement_events_ignore_static_offset():
    t = np.arange(0, 3, 1 / 30)
    v = 0.3 + 0.02 * np.sin(t * 7)  # naturally hooded eyes: constant 'blink' 0.3
    assert movement_events(t, v) == []


def test_one_euro_reduces_jitter():
    rng = np.random.default_rng(0)
    x = np.ones(200) * 5 + rng.normal(0, 0.2, 200)
    f = OneEuro(min_cutoff=1.0, beta=0.0)
    y = np.array([f(np.array([v]), 1 / 30)[0] for v in x])
    assert y[50:].std() < x[50:].std() * 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("pass", name)
