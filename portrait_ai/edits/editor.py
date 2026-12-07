"""PortraitEditor: analyse once, apply anatomy-aware edits, then VERIFY them.

    ed = PortraitEditor(rgb)
    result = ed.edit(EditRecipe(retouch=0.6, smile=0.4, eyes=0.4))
    result.image, result.report

After editing, the result is analysed again with the same perception and AU
models. The report says whether each requested muscle change actually shows up,
which other muscles drifted, how much skin texture survived, and whether pixels
outside the face changed. An edit that can't be measured is an edit you can't trust.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .. import anatomy
from ..anatomy import geometry
from ..anatomy.decoder import AUDecoder, merge_with_rules
from ..perception import FaceTracker, Segmenter
from . import enhance, retouch as retouch_mod, warp
from . import pro_retouch as pro_retouch_mod
from . import roi
from .masks import FaceMasks

# Which muscles to add when intensifying an emotion. Primary AUs are the EMFACS
# prototypes; secondary ones follow the Phase-2 measurement that stronger acted
# emotions mainly recruit EXTRA muscles (e.g. chin raiser AU17 in sadness: in 16%
# of normal vs 59% of strong clips), see docs/TIMING.md. Only AUs the warp
# engine can move are used (no AU9 nose wrinkle or AU24 lip press yet).
INTENSIFY = {
    "happiness": {"AU12": 1.0, "AU6": 0.8},
    "sadness": {"AU1": 0.8, "AU4": 0.4, "AU15": 0.8, "AU17": 0.7},
    "surprise": {"AU1": 0.8, "AU2": 1.0, "AU5": 0.6},
    "fear": {"AU1": 0.8, "AU2": 0.6, "AU4": 0.4, "AU5": 0.8, "AU20": 0.7},
    "anger": {"AU4": 1.0, "AU5": 0.4, "AU17": 0.3},
    "disgust": {"AU10": 0.9, "AU15": 0.5, "AU17": 0.6},
}


# The anatomical distance each muscle changes (anatomy/geometry.py) and the sign of the change.
# Used to verify shape edits directly; values are averaged over the two sides.
AU_GEOMETRY = {
    "AU1": [("brow_in_h", +1)],
    "AU2": [("brow_out_h", +1)],
    "AU4": [("brow_in_h", -1), ("brow_gap", -1)],
    "AU5": [("upper_lid_h", +1), ("eye_open", +1)],
    "AU6": [("lower_lid_h", +1), ("cheek_h", +1)],
    "AU10": [("upper_lip_h", +1)],
    "AU12": [("corner_lift", +1)],
    "AU15": [("corner_lift", -1)],
    "AU17": [("chin_h", -1)],
    "AU20": [("corner_out", +1)],
}


def _natural_sd() -> dict[str, float]:
    """Std of each geometric feature over the training frames (stored in the decoder file)."""
    d = AUDecoder.load("photo")
    if d is None:
        return {}
    return {n[4:]: float(s) for n, s in zip(d.feature_names, d.scale) if n.startswith("geo:")}


@dataclass
class EditRecipe:
    retouch: float = 0.0             # skin smoothing strength 0..1 (rule-based, Phase 3)
    pro_retouch: float = 0.0         # learned professional retouch 0..1 (Phase 4, needs models/retouch_unet.onnx)
    remove_dark_spots: bool = False  # also remove moles/freckles (off: they are identity features)
    keep_expression: float = 0.85    # protect the wrinkles of active muscles (0 = smooth everything)
    smile: float = 0.0               # -1..1, lip-corner pull (AU12); negative relaxes a smile
    genuine: bool = True             # with smile: add cheek raise (AU6) so it reads as a real smile
    expression: dict = field(default_factory=dict)   # direct AU amounts, e.g. {"AU1": 0.3}
    intensify: str | None = None     # emotion name from INTENSIFY
    intensify_amount: float = 0.4
    slim: float = 0.0                # jaw narrowing 0..1
    eyes: float = 0.0                # sclera/iris clarity 0..1
    teeth: float = 0.0               # whitening 0..1
    bg_blur: float = 0.0             # portrait-mode background blur 0..1

    def au_amounts(self) -> dict[str, float]:
        a: dict[str, float] = {}
        if self.smile:
            a["AU12"] = a.get("AU12", 0) + self.smile
            if self.genuine and self.smile > 0:
                a["AU6"] = a.get("AU6", 0) + 0.7 * self.smile
        if self.intensify:
            for code, w in INTENSIFY[self.intensify].items():
                a[code] = a.get(code, 0) + w * self.intensify_amount
        for code, v in self.expression.items():
            a[code] = a.get(code, 0) + float(v)
        return a


@dataclass
class EditResult:
    image: np.ndarray
    report: dict


def _pick(faces, target=None):
    """The face to edit: the one nearest `target` (x, y), else the largest."""
    if target is None:
        return max(faces, key=lambda f: f.interocular)
    return min(faces, key=lambda f: float(np.hypot(*(f.landmarks[1, :2] - np.asarray(target)))))


class PortraitEditor:
    """Edits ONE face (the largest, or the one nearest `target`). GroupEditor handles several."""
    def __init__(self, rgb: np.ndarray, target: tuple[float, float] | None = None, strict: bool = False):
        self.rgb = rgb
        self.tracker = FaceTracker(num_faces=4)
        # strict: only the normal-confidence pass (used on close-up crops, to reject false faces)
        faces = self.tracker(rgb) if strict else self.tracker.find(rgb)
        if not faces:
            raise ValueError("No face found in this image")
        self.face = _pick(faces, target)
        self.seg = Segmenter()(rgb)
        self.decoder = AUDecoder.load("photo")
        self.aus = self._measure(self.face)
        self.masks = FaceMasks(rgb.shape, self.face, self.seg)
        self._crop, self._crop_face, crop_seg, self._box = roi.crop_face(rgb, self.face, self.seg)
        self._crop_masks = FaceMasks(self._crop.shape, self._crop_face, crop_seg)
        self._sd = _natural_sd()

    def _measure(self, face) -> dict[str, tuple[float, float]]:
        aus = anatomy.action_units(face.blendshapes)
        if self.decoder is not None:
            aus = merge_with_rules(aus, self.decoder(face))
        return aus

    def edit(self, r: EditRecipe, verify: bool = True) -> EditResult:
        report: dict = {"recipe": asdict(r)}
        # all face edits run on a crop around the face (they are local), then are pasted back
        img, face, masks = self._crop, self._crop_face, self._crop_masks
        if r.pro_retouch > 0:
            img, info = pro_retouch_mod.pro_retouch(img, masks, self.aus, r.pro_retouch, r.keep_expression)
            report["pro_retouch"] = info
        if r.retouch > 0:
            img, info = retouch_mod.retouch(img, masks, self.aus, r.retouch,
                                            remove_dark_spots=r.remove_dark_spots, keep_expression=r.keep_expression)
            report["retouch"] = info
        if r.teeth > 0:
            img = enhance.whiten_teeth(img, masks, r.teeth)
        if r.eyes > 0:
            openness = 1.0 - max(self.face.blendshapes.get("eyeBlinkLeft", 0), self.face.blendshapes.get("eyeBlinkRight", 0))
            img = enhance.enhance_eyes(img, masks, r.eyes, eye_openness=openness * 1.5)
        requested = warp.capped_amounts(r.au_amounts(), self.aus)
        report["au_requested"] = {k: round(v, 3) for k, v in requested.items()}
        D = warp.au_displacements(face, requested)
        if r.slim > 0:
            D = D + warp.slim_displacements(face, r.slim)
        img = warp.warp_image(img, face, D)
        img = roi.paste(self.rgb, img, self._box)
        if r.bg_blur > 0:
            img = enhance.blur_background(img, self.seg, r.bg_blur)
        if verify:
            report["verify"] = self.verify(img, requested, check_background=r.bg_blur == 0)
        return EditResult(img, report)

    def verify(self, edited: np.ndarray, requested: dict[str, float], check_background: bool = True) -> dict:
        faces = self.tracker.find(edited)
        if not faces:
            return {"face_found": False}
        faces = [_pick(faces, self.face.landmarks[1, :2])]     # the same person as before
        # Warps change SHAPE. The geometric (blendshape rule) measurement is the direct check
        # of a shape change; the learned decoder is calibrated to the teacher's appearance-based
        # grades, which also expect skin creases a warp cannot create, so it is reported alongside.
        shape_before = anatomy.action_units(self.face.blendshapes)
        shape_after = anatomy.action_units(faces[0].blendshapes)
        learned_after = self._measure(faces[0])
        g0, g1 = geometry.geometric_features(self.face), geometry.geometric_features(faces[0])
        sd = self._sd if self._sd else {}
        out: dict = {"face_found": True, "requested": {}, "drift": {}}
        for code, amt in requested.items():
            b, a = float(np.mean(shape_before[code])), float(np.mean(shape_after[code]))
            # tracker check: a recognizer reads the AU moving >= 1/4 of the request, right direction
            tracker_ok = (a - b) * np.sign(amt) >= 0.25 * abs(amt) if abs(amt) > 0.02 else True
            # anatomy check: the muscle's own distance moved, in SDs of natural variation
            geo_sd = None
            if code in AU_GEOMETRY and sd:
                zs = []
                feats = AU_GEOMETRY[code]
                if code == "AU4" and requested.get("AU1", 0) > 0 and amt > 0:
                    feats = [("brow_gap", -1)]          # oblique AU1+4 brow: judged by drawing together
                for feat, sign in feats:
                    keys = [k for k in (f"{feat}_R", f"{feat}_L", feat) if k in g0]
                    dz = np.mean([(g1[k] - g0[k]) / sd.get(k, 1.0) for k in keys])
                    zs.append(sign * dz * np.sign(amt))
                geo_sd = float(np.mean(zs))
            geo_ok = geo_sd is not None and geo_sd >= 0.5 * abs(amt)   # 0.5 SD per unit asked
            out["requested"][code] = {
                "asked": round(amt, 3), "before": round(b, 3), "after": round(a, 3),
                "tracker_ok": bool(tracker_ok),
                "anatomy_sd": None if geo_sd is None else round(geo_sd, 2), "anatomy_ok": bool(geo_ok),
                "ok": bool(geo_ok or (geo_sd is None and tracker_ok)),
                "learned_before": round(float(np.mean(self.aus[code])), 3),
                "learned_after": round(float(np.mean(learned_after[code])), 3)}
        for code in shape_after:
            if code in requested:
                continue
            d = float(np.mean(shape_after[code]) - np.mean(shape_before[code]))
            if abs(d) > 0.12:
                out["drift"][code] = round(d, 3)
        # identity proxy: face shape outside the edited muscles (landmark RMS, interocular units)
        P0, P1 = self.face.landmarks[:, :2], faces[0].landmarks[:, :2]
        oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 127, 162, 21, 54, 103, 67, 109, 234, 93]
        out["upper_face_shift"] = round(float(np.sqrt(((P1[oval] - P0[oval]) ** 2).sum(1).mean()) / self.face.interocular), 4)
        if check_background:
            P = self.face.landmarks[:, :2]
            pad = 0.6 * self.face.interocular
            H, W = edited.shape[:2]
            m = np.ones((H, W), bool)
            x0, y0 = np.maximum(P.min(0) - pad, 0).astype(int)
            x1, y1 = np.minimum(P.max(0) + pad, [W, H]).astype(int)
            m[y0:y1, x0:x1] = False
            out["outside_face_max_change"] = int(np.abs(edited.astype(int) - self.rgb.astype(int))[m].max()) if m.any() else 0
        out["all_ok"] = all(v["ok"] for v in out["requested"].values())
        return out


class GroupEditor:
    """Edits every face in a photo (or only the largest). Each face is edited by its own
    PortraitEditor on a crop around it, and only the pixels that edit changed are pasted
    back, so neighbouring faces never overwrite each other. Background blur is applied once
    to the whole photo. Exposes .face / .aus of the largest face for analysis."""

    def __init__(self, rgb: np.ndarray, max_faces: int = 12):
        self.rgb = rgb
        faces = FaceTracker().find_all(rgb, max_faces)
        if not faces:
            raise ValueError("No face found in this image")
        H, W = rgb.shape[:2]
        self.parts: list[tuple[tuple[int, int, int, int], PortraitEditor]] = []
        for f in faces:
            P = f.landmarks[:, :2]
            (x0, y0), (x1, y1) = P.min(0), P.max(0)
            pad = 0.7 * max(x1 - x0, y1 - y0)
            box = (int(max(0, y0 - pad)), int(min(H, y1 + pad)), int(max(0, x0 - pad)), int(min(W, x1 + pad)))
            crop = np.ascontiguousarray(rgb[box[0]:box[1], box[2]:box[3]])
            centre = (P[1, 0] - box[2], P[1, 1] - box[0])
            try:
                self.parts.append((box, PortraitEditor(crop, target=centre, strict=True)))
            except ValueError:                        # not confirmed up close (e.g. a face-like pattern): skip
                continue
        if not self.parts:
            raise ValueError("No face found in this image")
        self.face, self.aus = self.parts[0][1].face, self.parts[0][1].aus
        self._seg = None

    @property
    def n_faces(self) -> int:
        return len(self.parts)

    def face_boxes(self) -> list[tuple[int, int, int, int]]:
        """(x, y, w, h) of each edited face's crop, largest face first."""
        return [(b[2], b[0], b[3] - b[2], b[1] - b[0]) for b, _ in self.parts]

    def edit(self, r: EditRecipe, verify: bool = True) -> EditResult:
        img = self.rgb.copy()
        per_face = []
        for (y0, y1, x0, x1), ed in self.parts:
            res = ed.edit(replace(r, bg_blur=0.0), verify=verify)
            changed = np.any(res.image != self.rgb[y0:y1, x0:x1], axis=2)
            region = img[y0:y1, x0:x1]
            region[changed] = res.image[changed]
            per_face.append(res.report)
        report = dict(per_face[0])
        report["recipe"] = asdict(r)
        report["n_faces"] = len(per_face)
        report["au_asked"] = {k: round(v, 3) for k, v in r.au_amounts().items()}
        report["per_face"] = per_face
        if r.bg_blur > 0:
            if self._seg is None:
                self._seg = Segmenter()(self.rgb)
            img = enhance.blur_background(img, self._seg, r.bg_blur)
        elif verify:
            outside = np.ones(img.shape[:2], bool)
            for (y0, y1, x0, x1), _ in self.parts:
                outside[y0:y1, x0:x1] = False
            diff = np.abs(img.astype(int) - self.rgb.astype(int)).max(2)
            report.setdefault("verify", {})["outside_face_max_change"] = int(diff[outside].max()) if outside.any() else 0
        changed = np.abs(img.astype(int) - self.rgb.astype(int)).max(2) > 2
        report["changed_pixels"] = int(changed.sum())
        return EditResult(img, report)
