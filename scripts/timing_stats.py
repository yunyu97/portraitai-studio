"""How muscles move over time, measured on RAVDESS: onset / apex / offset per emotion.

Uses the teacher AU curves stored by build_dataset.py. For each clip and each
emotion's key AUs, finds muscle actions (portrait_ai.temporal.movement_events)
and reports median durations, peak intensity and how often each AU fires,
split by acted intensity (normal vs strong).

Usage:  python scripts/timing_stats.py   -> docs/TIMING.md
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai.teacher.libreface import INTENSITY_AUS  # noqa: E402
from portrait_ai.temporal import movement_events  # noqa: E402

KEY_AUS = {  # the AUs that define each acted emotion (EMFACS), within the teacher's 12
    "happy": ["AU6", "AU12"], "sad": ["AU1", "AU4", "AU15", "AU17"], "angry": ["AU4", "AU5", "AU9"],
    "fearful": ["AU1", "AU2", "AU4", "AU5", "AU20"], "surprised": ["AU1", "AU2", "AU5", "AU26"],
    "disgust": ["AU4", "AU9", "AU15", "AU17"], "neutral": ["AU6", "AU12", "AU4"], "calm": ["AU6", "AU12", "AU4"],
}
CODES = [f"AU{a}" for a in INTENSITY_AUS]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    stats = defaultdict(lambda: defaultdict(list))
    n_clips = defaultdict(int)
    for p in sorted((ROOT / "data" / "features").glob("*.npz")):
        d = np.load(p)
        emo, inten = str(d["emotion"]), str(d["intensity"])
        n_clips[(emo, inten)] += 1
        A = d["au_intensity"] / 5.0
        for code in KEY_AUS[emo]:
            j = CODES.index(code)
            ev = movement_events(d["t"], A[:, j], on=0.15, off=0.08)
            s = stats[(emo, inten)]
            s[f"{code}_fired"].append(1.0 if ev else 0.0)
            s[f"{code}_level"].append(float(np.percentile(A[:, j], 90)))
            for e in ev:
                for k in ("onset_s", "apex_s", "offset_s", "peak_above_rest"):
                    s[f"{code}_{k}"].append(e[k])

    lines = ["# Muscle timing measured on RAVDESS", "",
             "Teacher AU curves (LibreFace) on acted speech clips, ~3.5 s each, sampled at 15 fps.",
             "**Fires** = share of clips in which the AU makes at least one onset→apex→offset action;",
             "**level** = 90th-percentile intensity (FACS 0..5); durations are medians over actions.", "",
             "## How to read this", "",
             "* **Levels are the reliable part.** Going from normal to strong, the biggest changes are in",
             "  secondary upper-face and chin muscles: sadness AU17 0.1→0.7 (fires in 16%→59% of clips),",
             "  surprise AU2 1.2→1.8, disgust AU9 0.6→1.1, sadness AU1 2.2→2.7; the main smile muscle",
             "  barely moves (happiness AU12 2.5→2.7, AU6 1.1→1.2), nor does surprise AU5 (1.2→1.3).",
             "  An 'intensify expression' edit should therefore add the secondary muscles, not just",
             "  exaggerate the main one. (8 actors: treat differences under ~0.3 as noise.)",
             "* **Durations here are speech pulses, not expression onsets.** The 0.1-0.3 s actions match",
             "  syllable rate: actors hold the expression while talking and the AUs pulse with speech.",
             "  True onset/apex/offset of a whole expression needs clips that start from a neutral face.",
             "* AU4 (brow lowerer) fires in ~55-60% of neutral/calm clips: brows move with speech",
             "  emphasis, so AU4 alone is weak evidence of anger or concentration.",
             "* RAVDESS smiles are speech smiles: AU6 only reaches ~1/5. Broad Duchenne smiles are",
             "  absent from this data (see PHASE2_RESULTS.md, calibration).", ""]
    for emo in ["happy", "sad", "angry", "fearful", "surprised", "disgust", "neutral", "calm"]:
        for inten in ("normal", "strong"):
            if (emo, inten) not in stats:
                continue
            s = stats[(emo, inten)]
            lines += [f"## {emo} ({inten}, {n_clips[(emo, inten)]} clips)", "",
                      "| AU | fires | level (0-5) | onset s | apex s | offset s |", "|---|---|---|---|---|---|"]
            for code in KEY_AUS[emo]:
                def med(k):
                    v = s.get(f"{code}_{k}", [])
                    return f"{np.median(v):.2f}" if v else "-"
                lines.append(f"| {code} | {np.mean(s[f'{code}_fired']):.0%} | "
                             f"{np.median(s[f'{code}_level']) * 5:.1f} | {med('onset_s')} | {med('apex_s')} | {med('offset_s')} |")
            lines.append("")
    (ROOT / "docs" / "TIMING.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
