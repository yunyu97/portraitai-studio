"""Tests for the Phase 3 editing tools. Run:  python tests/test_edits.py

Uses test_media/portrait.jpg (skipped if absent).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai import anatomy  # noqa: E402
from portrait_ai.anatomy import geometry  # noqa: E402
from portrait_ai.edits import enhance, retouch, warp  # noqa: E402
from portrait_ai.edits.editor import EditRecipe, PortraitEditor  # noqa: E402
from portrait_ai.edits.masks import FaceMasks  # noqa: E402
from portrait_ai.perception import FaceTracker, Segmenter  # noqa: E402

SKIP = "skip"
IMG = ROOT / "test_media" / "portrait.jpg"
if not IMG.exists():
    IMG = ROOT / "test_media" / "sample_portrait.jpg"   # CC0 portrait shipped in the repository
_cache = {}


def setup():
    if not IMG.exists():
        return None
    if not _cache:
        rgb = cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2RGB)
        face = FaceTracker()(rgb)[0]
        seg = Segmenter()(rgb)
        _cache.update(rgb=rgb, face=face, seg=seg, masks=FaceMasks(rgb.shape, face, seg),
                      aus=anatomy.action_units(face.blendshapes))
    return _cache


def test_skin_mask_excludes_eyes_and_lips():
    c = setup()
    if c is None:
        return SKIP
    P, skin = c["face"].landmarks[:, :2], c["masks"].skin()
    for i in (468, 473, 13, 14):                       # iris centres, lip centre
        x, y = np.round(P[i]).astype(int)
        assert skin[y, x] < 0.2, i
    x, y = np.round(P[118]).astype(int)                # cheek
    assert skin[y, x] > 0.6


def test_expression_keep_follows_active_muscles():
    c = setup()
    if c is None:
        return SKIP
    m = c["masks"]
    P = c["face"].landmarks[:, :2]
    cf = np.round(P[33] - m.x_axis * 0.22 * m.io).astype(int)   # crow's feet, subject's right
    smiling = {"AU6": (0.7, 0.7), "AU12": (0.9, 0.9)}
    assert m.expression_keep(smiling)[cf[1], cf[0]] > 0.5
    assert m.expression_keep({"AU6": (0.0, 0.0)})[cf[1], cf[0]] < 0.05


def test_retouch_only_touches_skin_and_keeps_texture():
    c = setup()
    if c is None:
        return SKIP
    out, info = retouch.retouch(c["rgb"], c["masks"], c["aus"], 0.8)
    outside = c["masks"].skin() == 0
    assert np.array_equal(out[outside], c["rgb"][outside])
    assert info["texture_kept"] > 0.7


def test_dark_spots_kept_unless_asked():
    c = setup()
    if c is None:
        return SKIP
    rgb = c["rgb"].copy()
    P = c["face"].landmarks[:, :2]
    red_at, dark_at = np.round(P[118]).astype(int), np.round(P[347]).astype(int)
    cv2.circle(rgb, tuple(red_at), 3, (200, 60, 60), -1)      # red spot (acne-like)
    cv2.circle(rgb, tuple(dark_at), 3, (40, 25, 20), -1)      # dark spot (mole-like)
    default = retouch.find_blemishes(rgb, c["masks"])
    both = retouch.find_blemishes(rgb, c["masks"], include_dark=True)
    assert default[red_at[1], red_at[0]] and not default[dark_at[1], dark_at[0]]
    assert both[dark_at[1], dark_at[0]]


def test_zero_warp_is_identity_and_outside_untouched():
    c = setup()
    if c is None:
        return SKIP
    D0 = np.zeros((478, 2))
    assert np.array_equal(warp.warp_image(c["rgb"], c["face"], D0), c["rgb"])
    out = warp.warp_image(c["rgb"], c["face"], warp.au_displacements(c["face"], {"AU12": 0.5}))
    assert np.array_equal(out[:40], c["rgb"][:40])           # top rows: far from the face


def test_smile_warp_lifts_mouth_corners():
    c = setup()
    if c is None:
        return SKIP
    out = warp.apply_expression(c["rgb"], c["face"], {"AU12": 0.6})
    g0 = geometry.geometric_features(c["face"])
    g1 = geometry.geometric_features(FaceTracker()(out)[0])
    assert g1["corner_lift_R"] > g0["corner_lift_R"] and g1["corner_lift_L"] > g0["corner_lift_L"]


def test_smile_keeps_lip_thickness_and_leaves_eyes_alone():
    c = setup()
    if c is None:
        return SKIP
    f = c["face"]
    P = f.landmarks[:, :2]
    dx, dy = warp.smile_displacement(f, 0.8, 0.56, P[:, 0], P[:, 1])
    d = np.hypot(dx, dy) / f.interocular
    assert d[13] < 0.01 and d[14] < 0.01                     # mouth centre (upper / lower lip) stays
    assert d[61] > 0.08 and d[291] > 0.08                    # corners move
    for up_i, lo_i in ((40, 91), (270, 321), (185, 146), (409, 375)):   # same column of upper / lower lip
        assert abs(d[up_i] - d[lo_i]) < 0.02, (up_i, lo_i, d[up_i], d[lo_i])
    eyes = [33, 133, 159, 145, 153, 144, 263, 362, 386, 374, 380, 373]  # lids and eye corners (glasses zone)
    assert d[eyes].max() < 0.003, d[eyes].max()


def test_oblique_brow_au1_plus_au4_raises_inner_brow():
    c = setup()
    if c is None:
        return SKIP
    f = c["face"]
    _, up = warp.face_axes(f)
    d = warp.au_displacements(f, {"AU1": 0.5, "AU4": 0.3})
    assert np.dot(d[107], up) > 0                            # inner brow goes UP, not down
    d4 = warp.au_displacements(f, {"AU4": 0.3})
    assert np.dot(d4[107], up) < 0                           # AU4 alone lowers it


def test_relax_is_capped_at_rest():
    capped = warp.capped_amounts({"AU12": -0.8, "AU1": 2.0}, {"AU12": (0.3, 0.3), "AU1": (0.2, 0.2)})
    assert abs(capped["AU12"] + 0.3) < 1e-6 and abs(capped["AU1"] - 0.8) < 1e-6


def test_editor_verifies_smile():
    if not IMG.exists():
        return SKIP
    ed = PortraitEditor(cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2RGB))
    rep = ed.edit(EditRecipe(smile=-0.4)).report["verify"]   # relax his broad smile
    assert rep["requested"]["AU12"]["ok"]
    assert rep["outside_face_max_change"] == 0


def test_enhance_leaves_other_pixels_identical():
    c = setup()
    if c is None:
        return SKIP
    out = enhance.whiten_teeth(c["rgb"], c["masks"], 0.8)
    assert np.array_equal(out[c["masks"].teeth(c["rgb"]) == 0], c["rgb"][c["masks"].teeth(c["rgb"]) == 0])
    assert not np.array_equal(out, c["rgb"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print("skip" if fn() == SKIP else "pass", name)
