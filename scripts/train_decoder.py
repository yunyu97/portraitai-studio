"""Train the learned AU decoder (features -> FACS AU intensities) and an emotion model.

Evaluation is always on HELD-OUT ACTORS (grouped cross-validation), so scores
measure how well it generalises to faces it has never seen.

  1. Phase-1 hand rules (baseline)
  2. Ridge regression
  3. Small MLP              (each with and without per-person baseline features)
Then clip-level emotion recognition vs. RAVDESS's acted-emotion labels.

Writes models/au_decoder_{photo,video}.npz (numpy-only inference) and docs/PHASE2_RESULTS.md.
Usage:  python scripts/train_decoder.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from portrait_ai.anatomy import facs  # noqa: E402
from portrait_ai.teacher.libreface import INTENSITY_AUS  # noqa: E402

import os
FEAT = Path(os.environ.get("PORTRAIT_FEATURES", ROOT / "data" / "features"))
AU_CODES = [f"AU{a}" for a in INTENSITY_AUS]
EMO_MERGE = {"calm": "neutral"}   # RAVDESS 'calm' and 'neutral' look the same on the face
torch.manual_seed(0)
np.random.seed(0)


def load():
    clips = []
    for p in sorted(FEAT.glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        clips.append({k: d[k] for k in d.files} | {"name": p.stem})
    names = list(clips[0]["feature_names"])
    return clips, names


def person_baseline(X, actors):
    """Per-person median feature vector (in deployment: running median over a video)."""
    B = np.zeros_like(X)
    for a in np.unique(actors):
        m = actors == a
        B[m] = np.median(X[m], axis=0)
    return B


def pcc(a, b):
    if a.std() < 1e-6 or b.std() < 1e-6:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rule_predictions(X, names):
    """Phase-1 hand rules applied to the stored blendshapes -> 12 teacher AUs (0..1)."""
    bs_idx = {n[3:]: i for i, n in enumerate(names) if n.startswith("bs:")}
    out = np.zeros((len(X), len(AU_CODES)), np.float32)
    for r, x in enumerate(X):
        aus = facs.action_units({n: float(x[i]) for n, i in bs_idx.items()})
        for c, code in enumerate(AU_CODES):
            if code in aus:
                out[r, c] = np.mean(aus[code])
            elif code == "AU25":
                out[r, c] = float(x[bs_idx["jawOpen"]])
    return out


RULE_CODES = list(facs.ACTION_UNITS)


def rule_features(X, names):
    """Anatomy-prior features: the Phase-1 rule AU intensities (bilateral mean), 21 values."""
    bs_idx = {n[3:]: i for i, n in enumerate(names) if n.startswith("bs:")}
    out = np.zeros((len(X), len(RULE_CODES)), np.float32)
    for r, x in enumerate(X):
        aus = facs.action_units({n: float(x[i]) for n, i in bs_idx.items()})
        out[r] = [np.mean(aus[c]) for c in RULE_CODES]
    return out


def flip_permutation(names):
    """Column permutation that mirrors the face: Left<->Right blendshapes, _R<->_L geometry."""
    idx = {n: i for i, n in enumerate(names)}
    perm = []
    for n in names:
        m = n
        if n.startswith("bs:"):
            m = n.replace("Left", "\0").replace("Right", "Left").replace("\0", "Right")
        elif n.endswith("_R"):
            m = n[:-2] + "_L"
        elif n.endswith("_L"):
            m = n[:-2] + "_R"
        perm.append(idx.get(m, idx[n]))
    return np.array(perm)


def smooth_targets(Y, clip_id, k=3):
    """Median-filter teacher labels along time within each clip (removes single-frame flicker)."""
    from scipy.ndimage import median_filter
    out = Y.copy()
    for c in np.unique(clip_id):
        m = clip_id == c
        out[m] = median_filter(Y[m], size=(k, 1), mode="nearest")
    return out


class MLP(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(128, 64), nn.GELU(), nn.Linear(64, d_out), nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


def train_mlp(X, Y, epochs=40, lr=2e-3):
    m = MLP(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for k in range(0, n, 256):
            idx = perm[k:k + 256]
            loss = nn.functional.mse_loss(m(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return m.eval()


def mlp_predict(m, X):
    with torch.no_grad():
        return m(torch.tensor(X, dtype=torch.float32)).numpy()


def fit_model(kind, X, Y, perm):
    """Fit on X plus its mirror image (perm); returns (scaler, model)."""
    Xa, Ya = np.vstack([X, X[:, perm]]), np.vstack([Y, Y])
    sc = StandardScaler().fit(Xa)
    if kind.startswith("ridge"):
        return sc, Ridge(alpha=10.0).fit(sc.transform(Xa), Ya)
    return sc, train_mlp(sc.transform(Xa), Ya)


def predict_model(sc, m, X):
    if isinstance(m, Ridge):
        return np.clip(m.predict(sc.transform(X)), 0, 1)
    return mlp_predict(m, sc.transform(X))


def evaluate_frames(X, Y, groups, kind, n_splits, perm):
    P = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits).split(X, Y, groups):
        sc, m = fit_model(kind, X[tr], Y[tr], perm)
        P[te] = predict_model(sc, m, X[te])
    return P


def clip_features(A):
    """Clip-level summary of an AU sequence: mean, 90th percentile, max."""
    return np.concatenate([A.mean(0), np.percentile(A, 90, axis=0), A.max(0)])


def main():
    clips, names = load()
    X0 = np.concatenate([c["X"] for c in clips])
    clip_id = np.concatenate([[i] * len(c["X"]) for i, c in enumerate(clips)])
    Y_raw = np.concatenate([c["au_intensity"] for c in clips]) / 5.0
    Y = smooth_targets(Y_raw, clip_id)
    actors = np.concatenate([[int(c["actor"])] * len(c["X"]) for c in clips])
    n_act = len(np.unique(actors))
    n_splits = min(4, n_act)
    # inputs: blendshapes + geometry + anatomy-prior (rule AU) features
    R = rule_features(X0, names)
    X = np.hstack([X0, R])
    in_names = names + [f"rule:{c}" for c in RULE_CODES]
    perm = flip_permutation(in_names)
    Xb = np.hstack([X, X - person_baseline(X, actors)])
    perm_b = np.concatenate([perm, perm + X.shape[1]])
    print(f"{len(clips)} clips, {len(X)} frames, {n_act} actors, {X.shape[1]} features")

    results = {}
    P_rule = rule_predictions(X0, names)
    results["Phase-1 rules"] = P_rule
    for kind in ("ridge", "mlp"):
        results[f"{kind}"] = evaluate_frames(X, Y, actors, kind, n_splits, perm)
        results[f"{kind} + person baseline"] = evaluate_frames(Xb, Y, actors, kind, n_splits, perm_b)
        print("  done", kind, flush=True)

    def table_of(res):
        return {k: [pcc(P[:, j], Y[:, j]) for j in range(len(AU_CODES))] for k, P in res.items()}

    table = table_of(results)
    best_photo = max(("ridge", "mlp"), key=lambda k: np.nanmean(table[k]))
    best_video = max(("ridge + person baseline", "mlp + person baseline", best_photo),
                     key=lambda k: np.nanmean(table[k]))
    # Hybrid: per AU, keep the rules where they beat the learned model on held-out actors.
    use_rule = {}
    for mode, kind in (("photo", best_photo), ("video", best_video)):
        mask = np.array([np.nan_to_num(table["Phase-1 rules"][j], nan=-1) > np.nan_to_num(table[kind][j], nan=-1)
                         for j in range(len(AU_CODES))])
        use_rule[mode] = mask
        H = results[kind].copy()
        H[:, mask] = P_rule[:, mask]
        results[f"hybrid ({mode}: {kind} / rules)"] = H
    table = table_of(results)
    best = f"hybrid (video: {best_video} / rules)"
    # Intensity calibration: MSE training shrinks strong expressions toward the mean, so FACS
    # grades read too low. Quantile mapping (held-out predictions -> teacher distribution) keeps
    # the ranking and restores the teacher's range. (Isotonic regression was tried first: it
    # fits E[teacher | prediction], which is itself pulled to zero and made strong-frame bias worse.)
    GRID = np.linspace(0, 1, 51)
    calib, cal_report = {}, []
    for mode, kind in (("photo", best_photo), ("video", best_video)):
        P = results[kind]
        C = np.tile(GRID, (len(AU_CODES), 1))
        for j in range(len(AU_CODES)):
            if not use_rule[mode][j]:
                ps = np.sort(P[:, j])
                rank = np.searchsorted(ps, GRID, side="right") / len(ps)
                C[j] = np.maximum.accumulate(np.quantile(Y[:, j], np.clip(rank, 0, 1)))
        calib[mode] = C.astype(np.float32)
        if mode == "photo":
            Pc = np.stack([np.interp(P[:, j], GRID, C[j]) for j in range(len(AU_CODES))], 1)
            for j, code in enumerate(AU_CODES):
                if use_rule[mode][j]:
                    continue
                hi = Y[:, j] >= 0.5          # teacher >= 2.5 on the 0..5 scale
                cal_report.append((code, 5 * np.abs(P[:, j] - Y[:, j]).mean(), 5 * np.abs(Pc[:, j] - Y[:, j]).mean(),
                                   5 * (P[hi, j] - Y[hi, j]).mean() if hi.sum() > 20 else np.nan,
                                   5 * (Pc[hi, j] - Y[hi, j]).mean() if hi.sum() > 20 else np.nan, int(hi.sum())))
    print("\nCalibration (FACS 0..5): AU  MAE before/after   bias on strong frames before/after")
    for code, m0, m1, b0, b1, n in cal_report:
        print(f"  {code:<5} {m0:.2f} / {m1:.2f}    {b0:+.2f} / {b1:+.2f}   (n={n})")
    print("\nPearson r vs teacher, held-out actors:")
    for k, v in table.items():
        print(f"  {k:<44} mean {np.nanmean(v):.3f}")

    # ---- emotion recognition, clip level, held-out actors -------------------------
    emo = np.array([EMO_MERGE.get(str(c["emotion"]), str(c["emotion"])) for c in clips])
    clip_act = np.array([int(c["actor"]) for c in clips])
    labels = sorted(set(emo))
    P_best = results[best]
    F_learned = np.stack([clip_features(P_best[clip_id == i]) for i in range(len(clips))])
    F_rule_au = np.stack([clip_features(P_rule[clip_id == i]) for i in range(len(clips))])
    # What the engine sees at runtime: all 21 rule AUs, with the 12 teacher AUs replaced by the hybrid.
    M = R.copy()
    for j, code in enumerate(AU_CODES):
        M[:, RULE_CODES.index(code)] = P_best[:, j]
    F_merged = np.stack([clip_features(M[clip_id == i]) for i in range(len(clips))])
    F_rule_all = np.stack([clip_features(R[clip_id == i]) for i in range(len(clips))])
    # Phase-1 emotion rules: argmax of mean rule emotion over the clip
    bs_idx = {n[3:]: i for i, n in enumerate(names) if n.startswith("bs:")}
    rule_emo_map = {"happiness": "happy", "sadness": "sad", "surprise": "surprised", "fear": "fearful",
                    "anger": "angry", "disgust": "disgust", "neutral": "neutral", "contempt": "disgust"}
    rule_pred = []
    for c in clips:
        acc = {}
        for x in c["X"]:
            e = facs.emotions(facs.action_units({n: float(x[i]) for n, i in bs_idx.items()}))
            for k, v in e.items():
                acc[k] = acc.get(k, 0) + v
        rule_pred.append(rule_emo_map[max(acc, key=acc.get)])
    rule_pred = np.array(rule_pred)

    def clf_cv(F):
        pred = np.empty(len(F), dtype=object)
        for tr, te in GroupKFold(n_splits).split(F, emo, clip_act):
            sc = StandardScaler().fit(F[tr])
            m = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(F[tr]), emo[tr])
            pred[te] = m.predict(sc.transform(F[te]))
        return pred.astype(str)

    emo_res = {
        "Phase-1 emotion rules": rule_pred,
        "classifier on Phase-1 rule AUs": clf_cv(F_rule_au),
        "classifier on learned AUs": clf_cv(F_learned),
        "classifier on all 21 rule AUs": clf_cv(F_rule_all),
        "classifier on merged AUs (engine)": clf_cv(F_merged),
        "classifier on rule + merged AUs": clf_cv(np.hstack([F_rule_all, F_merged])),
    }
    chance = max(np.mean(emo == lab) for lab in labels)
    emo_acc = {k: float(np.mean(v == emo)) for k, v in emo_res.items()}
    print("\nEmotion accuracy, held-out actors (chance = %.2f):" % chance)
    for k, v in emo_acc.items():
        print(f"  {k:<32} {v:.3f}")
    variants = {"rules": ("classifier on all 21 rule AUs", F_rule_all),
                "merged": ("classifier on merged AUs (engine)", F_merged),
                "both": ("classifier on rule + merged AUs", np.hstack([F_rule_all, F_merged]))}
    emo_source = max(variants, key=lambda k: emo_acc[variants[k][0]])
    emo_name, F_emo = variants[emo_source]
    print(f"  -> emotion model uses: {emo_source}")
    cm = confusion_matrix(emo, emo_res[emo_name], labels=labels)

    # ---- final models on all data: one for photos, one for video --------------------
    esc = StandardScaler().fit(F_emo)
    eclf = LogisticRegression(max_iter=3000, C=0.5).fit(esc.transform(F_emo), emo)
    emo_save = dict(emo_codes=np.array(RULE_CODES), emo_source=np.array(emo_source), emo_labels=np.array(eclf.classes_), emo_W=eclf.coef_.T.astype(np.float32),
                    emo_b=eclf.intercept_.astype(np.float32), emo_mean=esc.mean_.astype(np.float32),
                    emo_scale=esc.scale_.astype(np.float32))
    for mode, kind in (("photo", best_photo), ("video", best_video)):
        use_baseline = "baseline" in kind
        Xf, pf = (Xb, perm_b) if use_baseline else (X, perm)
        sc, model = fit_model(kind, Xf, Y, pf)
        hybrid_key = f"hybrid ({mode}: {kind} / rules)"
        save = {"feature_names": np.array(in_names), "rule_codes": np.array(RULE_CODES),
                "au_codes": np.array(AU_CODES), "use_rule": use_rule[mode],
                "mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32),
                "use_person_baseline": np.array(use_baseline), "kind": np.array(kind),
                "heldout_mean_r": np.array(np.nanmean(table[hybrid_key]))}
        if isinstance(model, Ridge):
            save["W0"], save["b0"] = model.coef_.T.astype(np.float32), model.intercept_.astype(np.float32)
        else:
            layers = [l for l in model.net if isinstance(l, nn.Linear)]
            for i, l in enumerate(layers):
                save[f"W{i}"] = l.weight.detach().numpy().T.astype(np.float32)
                save[f"b{i}"] = l.bias.detach().numpy().astype(np.float32)
        if mode == "video":
            save.update(emo_save)
        # Out-of-range guard: per teacher AU, the rule value's training 99th percentile, so the
        # runtime can fall back to the rules when a face is more extreme than anything seen in
        # training (e.g. a broad Duchenne smile; RAVDESS speech smiles only reach AU6 ~1/5).
        save["cal_grid"], save["cal_curve"] = GRID.astype(np.float32), calib[mode]
        save["rule_p99"] = np.array([np.percentile(R[:, RULE_CODES.index(c)], 99) for c in AU_CODES], np.float32)
        np.savez(ROOT / "models" / f"au_decoder_{mode}.npz", **save)

    # ---- report ---------------------------------------------------------------------
    lines = ["# Phase 2 results: learned AU decoder", "",
             f"Data: {len(clips)} RAVDESS clips, {len(X)} frames, {n_act} actors "
             f"(evaluation always on held-out actors, {n_splits}-fold grouped CV).", "",
             "## AU intensity: Pearson r against the LibreFace teacher", "",
             "| AU | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)]
    for j, code in enumerate(AU_CODES):
        name = facs.ACTION_UNITS[code].name if code in facs.ACTION_UNITS else "Lips part"
        lines.append(f"| {code} {name} | " + " | ".join(f"{table[k][j]:.2f}" for k in table) + " |")
    lines.append("| **mean** | " + " | ".join(f"**{np.nanmean(table[k]):.2f}**" for k in table) + " |")
    lines += ["", f"Kept: photo decoder = **{best_photo}**, video decoder = **{best_video}**, each combined",
              "per AU with the Phase-1 rules (rules kept where they score higher on held-out actors):", ""]
    for mode in ("photo", "video"):
        kept = [c for c, u in zip(AU_CODES, use_rule[mode]) if u]
        lines.append(f"- {mode}: rules kept for {', '.join(kept) if kept else 'no AU'}")
    lines += ["", "Training details: inputs are 52 blendshapes, 37 pose-free anatomical distances and the 21",
              "rule-layer AU values; mirror augmentation (left/right swapped); teacher labels median-filtered",
              "over 3 frames. The per-AU rule/learned choice uses the same cross-validation that is reported,",
              "so the hybrid row is slightly optimistic.", "",
              "## Intensity calibration (FACS 0-5 units, photo decoder)", "",
              "Quantile mapping per learned AU (held-out predictions -> teacher distribution; fitted on the",
              "same held-out predictions it is scored on, so mildly optimistic).",
              "Bias = mean(predicted - teacher) on strong frames (teacher >= 2.5).", "",
              "| AU | MAE before | MAE after | strong-frame bias before | after | strong frames |", "|---|---|---|---|---|---|"]
    lines += [f"| {c} | {m0:.2f} | {m1:.2f} | {b0:+.2f} | {b1:+.2f} | {n} |" for c, m0, m1, b0, b1, n in cal_report]
    lines += ["", f"## Emotion recognition (clip level, 7 classes, chance {chance:.2f})", "",
              "| Method | Accuracy |", "|---|---|"]
    lines += [f"| {k} | {v:.2f} |" for k, v in emo_acc.items()]
    lines += ["", "Confusion matrix (emotion model kept: " + emo_source + "; rows = acted emotion, columns = predicted):", "",
              "| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    lines += [f"| {labels[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]
    (ROOT / "docs" / "PHASE2_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "output").mkdir(exist_ok=True)
    (ROOT / "output" / "phase2_metrics.json").write_text(json.dumps(
        {"au_pcc": table, "emotion_acc": emo_acc, "best": best, "au_codes": AU_CODES}, indent=1))
    print("\nWrote models/au_decoder_photo.npz, models/au_decoder_video.npz, docs/PHASE2_RESULTS.md")


if __name__ == "__main__":
    main()
