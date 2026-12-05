"""Facial anatomy layer: blendshapes -> FACS Action Units -> muscles -> emotions.

FACS (Facial Action Coding System, Ekman & Friesen 1978; revised 2002) breaks
every visible facial movement into Action Units (AUs). Each AU is produced by
one muscle (or a few). This module is the "anatomy knowledge" of the engine:
editing operations ask it which muscles a change involves, so edits move the
face the way real muscles would.

Sides: "R" and "L" are the SUBJECT's right and left (image left / right on an
unmirrored photo). MediaPipe's blendshape names follow ARKit ("...Left" =
subject's left): verified on 1,636 RAVDESS frames by correlating left-right
differences in eye closure (r=+0.69) and lip-corner lift (r=+0.35) between
geometry and blendshapes (scripts/check_sidedness.py). The landmark mirror
table below is verified by scripts/check_mirror.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Action Units
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionUnit:
    code: str                  # e.g. "AU12"
    name: str                  # FACS name
    muscles: tuple[str, ...]   # muscle keys (see MUSCLES)
    blend_r: tuple[str, ...]   # MediaPipe blendshapes for subject's right side
    blend_l: tuple[str, ...]   # ... and left side (same as right if bilateral)
    gain: float = 1.0          # raw blendshape scores are not calibrated; this rescales


def _bi(*names):   # bilateral blendshape: same channel both sides
    return names, names


def _lr(stem):     # sided blendshape pair
    return (stem + "Right",), (stem + "Left",)


ACTION_UNITS: dict[str, ActionUnit] = {au.code: au for au in [
    ActionUnit("AU1", "Inner brow raiser", ("frontalis_medial",), *_bi("browInnerUp")),
    ActionUnit("AU2", "Outer brow raiser", ("frontalis_lateral",), *_lr("browOuterUp")),
    ActionUnit("AU4", "Brow lowerer", ("corrugator", "procerus"), *_lr("browDown")),
    ActionUnit("AU5", "Upper lid raiser", ("levator_palpebrae",), *_lr("eyeWide")),
    ActionUnit("AU6", "Cheek raiser", ("orbicularis_oculi_orbital",), *_lr("cheekSquint"), gain=1.6),
    ActionUnit("AU7", "Lid tightener", ("orbicularis_oculi_palpebral",), *_lr("eyeSquint")),
    ActionUnit("AU9", "Nose wrinkler", ("levator_labii_alaeque_nasi", "procerus"), *_lr("noseSneer")),
    ActionUnit("AU10", "Upper lip raiser", ("levator_labii_superioris", "zygomaticus_minor"), *_lr("mouthUpperUp")),
    ActionUnit("AU12", "Lip corner puller", ("zygomaticus_major", "levator_anguli_oris"), *_lr("mouthSmile")),
    ActionUnit("AU14", "Dimpler", ("buccinator",), *_lr("mouthDimple"), gain=1.5),
    ActionUnit("AU15", "Lip corner depressor", ("depressor_anguli_oris",), *_lr("mouthFrown")),
    ActionUnit("AU16", "Lower lip depressor", ("depressor_labii_inferioris",), *_lr("mouthLowerDown")),
    ActionUnit("AU17", "Chin raiser", ("mentalis",), *_bi("mouthShrugLower")),
    ActionUnit("AU18", "Lip pucker", ("orbicularis_oris",), *_bi("mouthPucker")),
    ActionUnit("AU20", "Lip stretcher", ("risorius", "platysma"), *_lr("mouthStretch")),
    ActionUnit("AU22", "Lip funneler", ("orbicularis_oris",), *_bi("mouthFunnel")),
    ActionUnit("AU24", "Lip pressor", ("orbicularis_oris",), *_lr("mouthPress")),
    # AU25: lips part. FACS lists depressor labii inferioris OR relaxation of mentalis /
    # orbicularis oris; in smiles and speech the lips mostly part by relaxation plus the pull of
    # other AUs, so no muscle is highlighted for it (an active lower-lip pull is AU16). The rule
    # fallback uses jawOpen; the learned decoder replaces it.
    ActionUnit("AU25", "Lips part", (), *_bi("jawOpen")),
    ActionUnit("AU26", "Jaw drop", ("masseter_relax",), *_bi("jawOpen")),
    ActionUnit("AU28", "Lip suck", ("orbicularis_oris",), *_bi("mouthRollLower", "mouthRollUpper")),
    ActionUnit("AU34", "Cheek puff", ("buccinator",), *_bi("cheekPuff")),
    ActionUnit("AU45", "Blink / eyes closed", ("orbicularis_oculi_palpebral",), *_lr("eyeBlink")),
]}


def raw_action_units(blendshapes: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Direct blendshape -> AU mapping, before cross-talk correction."""
    out = {}
    for code, au in ACTION_UNITS.items():
        r = max(blendshapes.get(b, 0.0) for b in au.blend_r)
        l = max(blendshapes.get(b, 0.0) for b in au.blend_l)
        out[code] = (min(1.0, r * au.gain), min(1.0, l * au.gain))
    return out


def _crosstalk(aus: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Re-attribute blendshape responses to the muscles that really caused them.

    Blendshapes describe surface shape, not muscles, and several muscles make
    similar shapes. Rules from FACS co-activation (Ekman, Friesen & Hager 2002):

    * Cheek raiser (AU6, orbicularis oculi pars orbitalis) narrows the eye from
      BELOW and drags the lateral brow down. The tracker reports this as
      eyeSquint + browDown and almost never fires cheekSquint. So while the lip
      corners pull up (AU12), squint is credited to AU6, not AU7, and brow
      lowering is mostly AU6, not the corrugator (AU4).
    * A strong AU12 lifts the upper lip mechanically; mouthUpperUp then
      over-reports AU10 (levator labii), so it is damped during smiles.

    These hand-set priors are a stand-in: Phase 2 replaces them with a decoder
    learned from AU-labelled video.
    """
    out = dict(aus)
    for side in (0, 1):
        def g(code):
            return aus[code][side]
        smile = float(np.clip(g("AU12") / 0.5, 0, 1))           # 0 = no smile, 1 = clear smile
        squint = g("AU7")
        au6 = max(g("AU6"), squint * smile, g("AU4") * smile * 0.6)
        au7 = squint * (1 - 0.7 * smile)
        au4 = g("AU4") * (1 - 0.8 * smile)
        au10 = g("AU10") * (1 - 0.6 * smile)
        for code, v in (("AU6", au6), ("AU7", au7), ("AU4", au4), ("AU10", au10)):
            pair = list(out[code])
            pair[side] = float(min(1.0, v))
            out[code] = tuple(pair)
    return out


def action_units(blendshapes: dict[str, float]) -> dict[str, tuple[float, float]]:
    """AU intensities (right, left), each 0..1, from MediaPipe blendshapes."""
    return _crosstalk(raw_action_units(blendshapes))


def au_mean(aus: dict[str, tuple[float, float]], code: str) -> float:
    r, l = aus[code]
    return 0.5 * (r + l)


# ---------------------------------------------------------------------------
# Muscles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Muscle:
    key: str
    latin: str
    function: str
    strands_r: tuple[tuple[int, ...], ...]  # landmark chains, origin -> insertion, subject's right
    width: float = 0.18                     # stroke width, in interocular distances
    midline: bool = False                   # single muscle crossing the midline (no L/R copy)
    closed: bool = False                    # ring muscle (sphincter)


# Landmark chains were chosen by labelling the 478-point mesh on a frontal
# portrait (scripts/landmark_map.py) and following each muscle's anatomical
# origin -> insertion. Ring muscles list their ring.
MUSCLES: dict[str, Muscle] = {m.key: m for m in [
    Muscle("frontalis_medial", "M. frontalis (pars medialis)", "raises the inner brow; forehead lines",
           ((107, 108, 109), (66, 69, 67)), 0.22),
    Muscle("frontalis_lateral", "M. frontalis (pars lateralis)", "raises the outer brow",
           ((105, 104, 103), (63, 68, 54)), 0.22),
    Muscle("corrugator", "M. corrugator supercilii", "pulls brows down and together; vertical frown lines",
           ((8, 55, 65, 52),), 0.13),
    Muscle("procerus", "M. procerus", "pulls the skin between the brows down; nose-bridge lines",
           ((6, 168, 9),), 0.15, midline=True),
    Muscle("orbicularis_oculi_orbital", "M. orbicularis oculi (pars orbitalis)",
           "lifts the cheek and makes crow's feet: the 'genuine smile' muscle",
           ((55, 65, 52, 53, 46, 124, 35, 111, 117, 118, 119, 120, 121, 128, 245, 193),), 0.16, closed=True),
    Muscle("orbicularis_oculi_palpebral", "M. orbicularis oculi (pars palpebralis)", "closes and tightens the eyelids",
           ((33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),), 0.07, closed=True),
    Muscle("levator_palpebrae", "M. levator palpebrae superioris", "raises the upper eyelid (wide eyes)",
           ((246, 161, 160, 159, 158, 157, 173),), 0.08),
    Muscle("levator_labii_alaeque_nasi", "M. levator labii superioris alaeque nasi", "wrinkles the nose, flares the nostril",
           ((188, 174, 198, 49, 64),), 0.11),
    Muscle("levator_labii_superioris", "M. levator labii superioris", "raises the upper lip; deepens the nasolabial fold",
           ((120, 100, 142, 165, 39),), 0.12),
    Muscle("zygomaticus_minor", "M. zygomaticus minor", "raises the upper lip laterally",
           ((117, 101, 36, 203, 40),), 0.10),
    Muscle("zygomaticus_major", "M. zygomaticus major", "pulls the lip corner up and out: the main smile muscle",
           ((227, 123, 207, 61),), 0.16),
    Muscle("levator_anguli_oris", "M. levator anguli oris", "lifts the lip corner (deep, under the cheek)",
           ((36, 206, 61),), 0.10),
    Muscle("buccinator", "M. buccinator", "presses the cheek to the teeth; dimples; cheek puff",
           ((61, 216, 187, 147),), 0.16),
    Muscle("risorius", "M. risorius", "pulls the lip corner sideways (tense stretch)",
           ((61, 192, 215),), 0.09),
    Muscle("orbicularis_oris", "M. orbicularis oris", "closes, presses, purses and funnels the lips",
           ((61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185),),
           0.13, midline=True, closed=True),
    Muscle("depressor_anguli_oris", "M. depressor anguli oris", "pulls the lip corner down (sad / disapproving mouth)",
           ((61, 43, 202, 210, 169),), 0.13),
    Muscle("depressor_labii_inferioris", "M. depressor labii inferioris", "pulls the lower lip down",
           ((91, 106, 204, 211, 32),), 0.12),
    Muscle("mentalis", "M. mentalis", "raises and wrinkles the chin, pushes the lower lip up",
           ((83, 201, 208),), 0.13),
    Muscle("masseter_relax", "M. masseter (relaxing) + jaw openers", "the jaw drops as the masseter lets go",
           ((93, 147, 213, 138, 135),), 0.20),
    Muscle("platysma", "M. platysma", "pulls the lower face and lip corners down; tenses the neck",
           ((212, 136, 150),), 0.16),
]}

# Subject-right landmark -> subject-left landmark, for every index used above.
MIRROR = {
    107: 336, 108: 337, 109: 338, 66: 296, 69: 299, 67: 297, 105: 334, 104: 333, 103: 332,
    63: 293, 68: 298, 54: 284, 55: 285, 65: 295, 52: 282, 53: 283, 46: 276, 124: 353, 35: 265,
    111: 340, 117: 346, 118: 347, 119: 348, 120: 349, 121: 350, 128: 357, 245: 465, 193: 417,
    33: 263, 246: 466, 161: 388, 160: 387, 159: 386, 158: 385, 157: 384, 173: 398, 133: 362,
    155: 382, 154: 381, 153: 380, 145: 374, 144: 373, 163: 390, 7: 249, 188: 412, 174: 399,
    198: 420, 49: 279, 64: 294, 100: 329, 142: 371, 165: 391, 39: 269, 101: 330, 36: 266,
    203: 423, 40: 270, 227: 447, 123: 352, 207: 427, 61: 291, 206: 426, 216: 436, 187: 411,
    147: 376, 192: 416, 215: 435, 43: 273, 202: 422, 210: 430, 169: 394, 91: 321, 106: 335,
    204: 424, 211: 431, 32: 262, 83: 313, 201: 421, 208: 428, 93: 323, 213: 433, 138: 367,
    135: 364, 212: 432, 136: 365, 150: 379, 8: 8, 6: 6, 168: 168, 9: 9,
}


def muscle_strands(muscle: Muscle) -> list[tuple[str, tuple[int, ...]]]:
    """All strands of a muscle as (side, landmark chain); side is 'R', 'L' or 'C'."""
    if muscle.midline:
        return [("C", s) for s in muscle.strands_r]
    out = []
    for s in muscle.strands_r:
        out.append(("R", s))
        out.append(("L", tuple(MIRROR[i] for i in s)))
    return out


def muscle_activations(aus: dict[str, tuple[float, float]]) -> dict[str, dict[str, float]]:
    """Activation 0..1 of every muscle, per side: {muscle: {'R': a, 'L': a, 'C': a}}."""
    act = {k: {"R": 0.0, "L": 0.0, "C": 0.0} for k in MUSCLES}
    for code, (r, l) in aus.items():
        for m in ACTION_UNITS[code].muscles:
            a = act[m]
            a["R"] = max(a["R"], r)
            a["L"] = max(a["L"], l)
            a["C"] = max(a["C"], 0.5 * (r + l))
    return act


# ---------------------------------------------------------------------------
# Emotions (EMFACS prototype combinations)
# ---------------------------------------------------------------------------

EMOTION_PROTOTYPES: dict[str, tuple[str, ...]] = {
    "happiness": ("AU6", "AU12"),
    "sadness": ("AU1", "AU4", "AU15"),
    "surprise": ("AU1", "AU2", "AU5", "AU26"),
    "fear": ("AU1", "AU2", "AU4", "AU5", "AU7", "AU20", "AU26"),
    "anger": ("AU4", "AU5", "AU7", "AU24"),
    "disgust": ("AU9", "AU10", "AU15", "AU16"),
}


def emotions(aus: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Emotion scores 0..1 from AU combinations.

    A prototype scores high only when its AUs fire together: the mean
    intensity is damped by how incomplete the combination is.
    """
    out = {}
    for emo, codes in EMOTION_PROTOTYPES.items():
        v = np.array([au_mean(aus, c) for c in codes])
        mean = float(v.mean())
        coverage = float((v > 0.15).mean())
        out[emo] = mean * (0.4 + 0.6 * coverage)
    # Contempt: a ONE-sided lip corner pull / dimple.
    asym = max(abs(aus["AU12"][0] - aus["AU12"][1]), abs(aus["AU14"][0] - aus["AU14"][1]))
    out["contempt"] = float(np.clip(asym * 1.5 - 0.1, 0, 1))
    total = sum(out.values())
    out["neutral"] = float(np.clip(1.0 - 2.0 * total, 0, 1))
    return out


def smile_genuineness(aus: dict[str, tuple[float, float]]) -> float | None:
    """How 'Duchenne' a smile is: cheek raise (AU6) relative to lip-corner pull (AU12).

    A genuine smile recruits orbicularis oculi (AU6) together with zygomaticus
    major (AU12); a posed/social smile mostly lacks AU6. None if not smiling.
    """
    au12 = au_mean(aus, "AU12")
    if au12 < 0.25:
        return None
    return float(np.clip(au_mean(aus, "AU6") / (0.8 * au12), 0, 1))
