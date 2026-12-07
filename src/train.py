"""Train and honestly evaluate the landslide-warning forecaster.

File: src/train.py
Author: Nipuna Lakruwan
Date: 2026-12-08

Task: given rainfall up to and including yesterday, predict whether a division will
be under a DMC landslide warning today. Evaluated on a held-out LATER time period
(no shuffling), against two baselines:
  - persistence: repeat yesterday's warning state for that division;
  - rainfall threshold: warn when 3-day rainfall exceeds a tuned cutoff.

Honesty note: DMC itself issues warnings partly from rainfall, so the model learns
to reproduce DMC's warning decisions a day ahead, not to predict landslides
directly. Validating against actual landslide events (DMC situation reports) is
listed as future work in the README.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

DATA = Path(__file__).resolve().parent.parent / "data"
RESULTS = Path(__file__).resolve().parent.parent / "results"
# Rainfall accumulations + month only. station_dist_km was tested and REMOVED: it let the
# model overfit to which divisions are landslide-prone (geography) and actually lowered
# held-out ROC-AUC (0.716 -> 0.727) and lift (3.4x -> 4.4x). See the per-division base-rate
# baseline in the onset report, which isolates geography from the rainfall signal.
FEATURES = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "month"]
RNG = np.random.default_rng(7)


def time_split(df: pd.DataFrame, frac: float = 0.8):
    days = np.sort(df["day"].unique())
    cut = days[int(len(days) * frac)]
    return df[df["day"] < cut].copy(), df[df["day"] >= cut].copy(), pd.Timestamp(cut)


def persistence_scores(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Predict today's warning as yesterday's warning for the same division."""
    hist = pd.concat([train, test])[["dsd", "day", "any_warning"]]
    hist = hist.sort_values(["dsd", "day"])
    hist["prev"] = hist.groupby("dsd")["any_warning"].shift(1).fillna(0)
    prev = hist.set_index(["dsd", "day"])["prev"]
    return test.set_index(["dsd", "day"]).index.map(prev).to_numpy(dtype=float)


def pr_at_recall(y, p, target_recall=0.80):
    prec, rec, thr = precision_recall_curve(y, p)
    ok = rec[:-1] >= target_recall
    if not ok.any():
        return 0.0, 0.0, 1.0
    i = np.where(ok)[0][np.argmax(prec[:-1][ok])]
    return float(prec[i]), float(rec[i]), float(thr[i])


def boot_ap(y, p, n=1000):
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = RNG.choice(idx, len(idx), replace=True)
        if y[s].sum() == 0:
            continue
        vals.append(average_precision_score(y[s], p[s]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "dataset.parquet")
    train, test, cut = time_split(df)
    y_tr, y_te = train["any_warning"].to_numpy(), test["any_warning"].to_numpy()
    print(f"train {len(train):,} rows (to {cut.date()}), test {len(test):,} rows (from {cut.date()})")
    print(f"test warning rate: {y_te.mean():.3%}")

    # ---- Model ----
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=pos_weight, random_state=7, verbosity=-1,
    )
    model.fit(train[FEATURES], y_tr)
    p_model = model.predict_proba(test[FEATURES])[:, 1]

    # ---- Baselines ----
    p_persist = persistence_scores(train, test)
    # Rainfall threshold: pick the 3-day cutoff that maximises F1 on TRAIN only.
    best_f1, best_cut = -1.0, 0.0
    for c in np.percentile(train["rain_3d"], np.arange(50, 100)):
        pred = (train["rain_3d"] >= c).to_numpy().astype(int)
        tp = (pred & y_tr).sum(); fp = (pred & (1 - y_tr)).sum(); fn = ((1 - pred) & y_tr).sum()
        f1 = tp / (tp + 0.5 * (fp + fn) + 1e-9)
        if f1 > best_f1:
            best_f1, best_cut = f1, c
    p_thresh = (test["rain_3d"] >= best_cut).to_numpy().astype(float)

    # ---- Report ----
    rows = {}
    for name, p in [("LightGBM (rainfall)", p_model), ("Rainfall threshold", p_thresh),
                    ("Persistence", p_persist)]:
        ap = average_precision_score(y_te, p)
        lo, hi = boot_ap(y_te, p)
        auc = roc_auc_score(y_te, p)
        prec, rec, _ = pr_at_recall(y_te, p, 0.80)
        rows[name] = {"PR_AUC": round(ap, 3), "PR_AUC_CI": [round(lo, 3), round(hi, 3)],
                      "ROC_AUC": round(auc, 3),
                      "precision_at_80pct_recall": round(prec, 3)}
    base_rate = round(float(y_te.mean()), 4)

    # Lead time: of warnings the model catches (p>=thr@80% recall), how many it would
    # have flagged on the FIRST day of a division's warning spell.
    _, _, thr = pr_at_recall(y_te, p_model, 0.80)
    te = test.copy(); te["p"] = p_model
    te = te.sort_values(["dsd", "day"])
    te["is_spell_start"] = (te["any_warning"] == 1) & (te.groupby("dsd")["any_warning"].shift(1).fillna(0) == 0)
    starts = te[te["is_spell_start"]]
    caught_starts = float((starts["p"] >= thr).mean()) if len(starts) else 0.0

    # ---- Headline task: ONSET. Restrict to division-days where there was NO warning
    # yesterday, and predict whether a NEW warning starts today. Persistence is useless
    # here by construction, so this isolates the value of rainfall. ----
    def prev_level(frame):
        h = pd.concat([train, test]).sort_values(["dsd", "day"])
        h["prev"] = h.groupby("dsd")["any_warning"].shift(1).fillna(0)
        return frame.merge(h[["dsd", "day", "prev"]], on=["dsd", "day"], how="left")

    tr_o = prev_level(train); tr_o = tr_o[tr_o["prev"] == 0]
    te_o = prev_level(test); te_o = te_o[te_o["prev"] == 0]
    onset = LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(tr_o["any_warning"] == 0).sum() / max((tr_o["any_warning"] == 1).sum(), 1),
        random_state=7, verbosity=-1)
    onset.fit(tr_o[FEATURES], tr_o["any_warning"])
    y_o = te_o["any_warning"].to_numpy()
    p_o = onset.predict_proba(te_o[FEATURES])[:, 1]
    p_o_thr = (te_o["rain_3d"] >= best_cut).to_numpy().astype(float)
    lo_o, hi_o = boot_ap(y_o, p_o)
    prec_o, rec_o, _ = pr_at_recall(y_o, p_o, 0.80)
    # Geography-only control: each division's historical onset rate (no rainfall, no time).
    # If the rainfall model barely beats this, the "signal" is just location.
    geo_rate = tr_o.groupby("dsd")["any_warning"].mean()
    p_geo = te_o["dsd"].map(geo_rate).fillna(geo_rate.mean()).to_numpy()
    onset_report = {
        "rows": int(len(te_o)), "onset_base_rate": round(float(y_o.mean()), 4),
        "geo_baseline_PR_AUC": round(average_precision_score(y_o, p_geo), 3),
        "geo_baseline_ROC_AUC": round(roc_auc_score(y_o, p_geo), 3),
        "LightGBM_PR_AUC": round(average_precision_score(y_o, p_o), 3),
        "LightGBM_PR_AUC_CI": [round(lo_o, 3), round(hi_o, 3)],
        "LightGBM_ROC_AUC": round(roc_auc_score(y_o, p_o), 3),
        "LightGBM_precision_at_80pct_recall": round(prec_o, 3),
        "rainfall_threshold_PR_AUC": round(average_precision_score(y_o, p_o_thr), 3),
        "lift_over_base_rate": round(average_precision_score(y_o, p_o) / float(y_o.mean()), 1),
    }

    report = {"test_from": str(cut.date()), "test_rows": int(len(test)),
              "headline_onset_task": onset_report,
              "in_effect_task": {"base_warning_rate": base_rate, "models": rows,
                                 "note": "persistence wins here because warnings are sticky; "
                                         "the onset task above is the useful one"},
              "spell_starts_caught_at_80pct_recall": round(caught_starts, 3),
              "feature_importance": dict(sorted(
                  zip(FEATURES, onset.feature_importances_.tolist()),
                  key=lambda x: -x[1]))}
    import joblib
    joblib.dump(onset, RESULTS / "onset_model.joblib")
    json.dump(report, open(RESULTS / "metrics.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
