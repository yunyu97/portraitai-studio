"""Tests for the learned decoder and its training helpers.

Run:  python tests/test_decoder.py
Tests that need the trained model or the sample photo are skipped if those files are absent.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from portrait_ai.anatomy.decoder import AUDecoder, facs_grade, merge_with_rules  # noqa: E402

SKIP = "skip"


def test_facs_grades():
    assert [facs_grade(v) for v in (0, 0.6, 1.4, 3.0, 4.2, 5)] == ["-", "A", "A", "C", "D", "E"]


def test_merge_keeps_asymmetry_and_rule_only_aus():
    rules = {"AU12": (0.6, 0.2), "AU7": (0.3, 0.3)}
    out = merge_with_rules(rules, {"AU12": 2.0})       # learned AU12 = 2/5 = 0.4 mean
    r, l = out["AU12"]
    assert abs((r + l) / 2 - 0.4) < 1e-6 and r > l      # same mean, right side still stronger
    assert out["AU7"] == (0.3, 0.3)                     # AU without a learned value is untouched


def test_flip_permutation_is_an_involution():
    try:
        from train_decoder import flip_permutation
    except ImportError:                                  # training script needs requirements-train.txt
        return SKIP
    names = ["bs:eyeBlinkLeft", "bs:eyeBlinkRight", "bs:jawOpen", "geo:eye_open_R", "geo:eye_open_L",
             "geo:brow_gap", "rule:AU12"]
    p = flip_permutation(names)
    assert list(p[p]) == list(range(len(names)))
    assert names[p[0]] == "bs:eyeBlinkRight" and names[p[3]] == "geo:eye_open_L" and p[2] == 2


def test_quantile_calibration_is_monotone():
    d = AUDecoder.load("photo")
    if d is None:
        return SKIP
    assert d.cal_curve is not None
    assert np.all(np.diff(d.cal_curve, axis=1) >= -1e-6)


def test_decoder_on_sample_portrait():
    d = AUDecoder.load("photo")
    img = ROOT / "test_media" / "portrait.jpg"          # a broadly smiling face (not in the repository)
    if d is None or not img.exists():
        return SKIP
    import cv2
    from portrait_ai.perception import FaceTracker
    face = FaceTracker()(cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB))[0]
    out = d(face)
    rule_aus = {c for c, u in zip(d.au_codes, d.use_rule) if u}
    assert not (set(out) & rule_aus)                    # rule-won AUs are left to the rule layer
    assert all(0 <= v <= 5 for v in out.values())
    assert out["AU12"] > 1.5 and out["AU6"] > 1.0       # broad genuine smile
    assert out["AU25"] > 2.0                            # lips clearly apart
    assert out.get("AU15", 0) < 1.0 and out.get("AU9", 0) < 1.0   # no frown / nose wrinkle


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print("skip" if fn() == SKIP else "pass", name)
