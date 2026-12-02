"""Decision-rule comparison on out-of-fold scores (2026-10-22 iteration).

The shipped bundle thresholds the logistic score at 0 (balanced class weights) and applies a
batch clamp: if a batch of >= 10 problems has < 20% or > 80% predicted robust, the threshold
moves to the batch median.  Both were set on the 74%-robust training prevalence, while the
organisers say validation/test are close to balanced.  This script compares, on the same OOF
scores (train: leave-one-family-out, batched by configuration; val-sample: leave-one-val-
family-out, batched by model), the following rules

  plain              score >= 0
  clamp_median w     shipped rule with window w (fraction outside [lo, hi] -> batch median)
  clamp_edge w       fraction outside [lo, hi] -> threshold moved to the nearest window edge
                     (predict exactly lo or hi robust); w = [0.5, 0.5] is the pure rank rule
  rank 50%           top half of each batch predicted robust (immune to calibration shift)
  quantile-50 (train) per-configuration threshold = median in-sample training score of that
                     configuration (targets ~50% predicted robust on the training distribution)

Metrics: accuracy, balanced accuracy (the proxy for accuracy on a balanced test set) and the
fraction predicted robust, with 95% cluster-bootstrap CIs over families; paired differences to
the shipped rule.  ``min_batch`` is set to 1 for the val-sample so that the batch rules act on
its 1-7-row batches (on the test, every batch has 30 problems).

Usage: python -I decision_rules.py --spec <candidate name>
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import cv as cvmod
from aimo_robust import model as linmodel
from common import RESULTS, SEED, dump_json, load_json

RULES = [
    ("plain", {}),
    ("clamp_median_20_80", {"clamp": (0.2, 0.8), "mode": "median"}),
    ("clamp_median_30_70", {"clamp": (0.3, 0.7), "mode": "median"}),
    ("clamp_edge_20_80", {"clamp": (0.2, 0.8), "mode": "edge"}),
    ("clamp_edge_30_70", {"clamp": (0.3, 0.7), "mode": "edge"}),
    ("clamp_edge_40_60", {"clamp": (0.4, 0.6), "mode": "edge"}),
    ("rank_50", {"clamp": (0.5, 0.5), "mode": "edge"}),
    ("quantile50_train", {"quantile": 0.5}),
]


def apply_rule(d: pd.DataFrame, rule: dict, min_batch: int, train_scores: dict | None) -> np.ndarray:
    pred = np.zeros(len(d))
    for g, idx in d.groupby("group").indices.items():
        s = d.score.values[idx]
        if "quantile" in rule:
            thr = float(np.quantile(train_scores[g], rule["quantile"])) if g in train_scores else 0.0
            pred[idx] = (s >= thr).astype(float)
        else:
            art = {"threshold": 0.0}
            pred[idx] = linmodel.decide(s, art, batch_clamp=rule.get("clamp"), min_batch=min_batch,
                                        clamp_mode=rule.get("mode", "median")).astype(float)
    return pred


def metrics(y: np.ndarray, pred: np.ndarray, fam: np.ndarray, ref: np.ndarray | None, n_boot: int = 2000) -> dict:
    out = {"accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "frac_pred_robust": float(pred.mean()), "n": int(len(y))}
    rng = np.random.default_rng(SEED)
    fams = np.unique(fam)
    idx_by = {f: np.where(fam == f)[0] for f in fams}
    acc, bal, dacc, dbal = [], [], [], []
    for _ in range(n_boot):
        pick = rng.choice(fams, size=len(fams), replace=True)
        idx = np.concatenate([idx_by[f] for f in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        acc.append((pred[idx] == y[idx]).mean())
        bal.append(balanced_accuracy_score(y[idx], pred[idx]))
        if ref is not None:
            dacc.append((pred[idx] == y[idx]).mean() - (ref[idx] == y[idx]).mean())
            dbal.append(balanced_accuracy_score(y[idx], pred[idx]) - balanced_accuracy_score(y[idx], ref[idx]))
    out["accuracy_ci"] = [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))]
    out["balanced_accuracy_ci"] = [float(np.percentile(bal, 2.5)), float(np.percentile(bal, 97.5))]
    if ref is not None:
        out["delta_accuracy_vs_shipped"] = float((pred == y).mean() - (ref == y).mean())
        out["delta_accuracy_vs_shipped_ci"] = [float(np.percentile(dacc, 2.5)), float(np.percentile(dacc, 97.5))]
        out["delta_balanced_accuracy_vs_shipped"] = float(balanced_accuracy_score(y, pred) - balanced_accuracy_score(y, ref))
        out["delta_balanced_accuracy_vs_shipped_ci"] = [float(np.percentile(dbal, 2.5)), float(np.percentile(dbal, 97.5))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="candidate name (oof/<name>.csv and oof_val/<name>.csv must exist)")
    ap.add_argument("--shipped-rule", default="clamp_median_20_80")
    ap.add_argument("--out", default="decision_rules.json")
    args = ap.parse_args()
    tr = pd.read_csv(cvmod.oof_file(cvmod.OOF_DIR, args.spec))
    tr = tr[tr.y.notna()]
    va = pd.read_csv(cvmod.oof_file(cvmod.OOF_VAL_DIR, args.spec))
    va = va[va.y.notna()]
    # in-sample training scores per configuration for the quantile rule: fit the candidate on all rows
    cv_all = load_json(RESULTS / "cv_all.json")
    spec_d = dict(cv_all[args.spec]["spec"])
    spec_d["blocks"], spec_d["aux"], spec_d["grid"] = tuple(spec_d["blocks"]), tuple(spec_d["aux"]), tuple(spec_d["grid"])
    spec_d["tfidf_ngram"] = tuple(spec_d.get("tfidf_ngram", (2, 4)))
    spec = cvmod.Spec(**spec_d)
    df = cvmod.load_rows()
    feats = cvmod.Features(df)
    tr_all = cvmod.training_rows(df, spec)
    c = cvmod.select_c(tr_all, spec, feats)
    Xtr, _, _ = cvmod.build_design(tr_all, tr_all.iloc[:1], spec, feats)
    est = cvmod.make_estimator(spec, c).fit(Xtr, cvmod.target(tr_all, spec))
    s_in = cvmod.scores_from(est, Xtr, spec)
    train_scores = {g: s_in[tr_all.group.values == g] for g in tr_all.group.unique()}

    out = {"spec": args.spec, "shipped_rule": args.shipped_rule, "rules": {}, "val_min_batch": 1, "train_min_batch": 10,
           "train_batches": {g: int(n) for g, n in tr.group.value_counts().items()},
           "val_batches": {g: int(n) for g, n in va.group.value_counts().items()},
           "quantile50_train_thresholds": {g: float(np.quantile(v, 0.5)) for g, v in train_scores.items()}}
    ref_tr = apply_rule(tr, dict(RULES)[args.shipped_rule], 10, train_scores)
    ref_va = apply_rule(va, dict(RULES)[args.shipped_rule], 1, train_scores)
    for name, rule in RULES:
        p_tr = apply_rule(tr, rule, 10, train_scores)
        p_va = apply_rule(va, rule, 1, train_scores)
        out["rules"][name] = {
            "train_oof": metrics(tr.y.values, p_tr, tr.family.values, None if name == args.shipped_rule else ref_tr),
            "val_oof": metrics(va.y.values, p_va, va.family.values, None if name == args.shipped_rule else ref_va),
            "train_batches_changed": int(sum(1 for g, idx in tr.groupby("group").indices.items()
                                             if abs(p_tr[idx].mean() - (tr.score.values[idx] >= 0).mean()) > 1e-9)),
            "val_batches_changed": int(sum(1 for g, idx in va.groupby("group").indices.items()
                                           if abs(p_va[idx].mean() - (va.score.values[idx] >= 0).mean()) > 1e-9)),
        }
    # selection rule (pre-stated): best train-OOF balanced accuracy among rules whose val-OOF accuracy is not
    # below the shipped rule's; ties -> the shipped rule
    ship = out["rules"][args.shipped_rule]
    cands = [(n, r) for n, r in out["rules"].items() if r["val_oof"]["accuracy"] >= ship["val_oof"]["accuracy"] - 1e-9]
    cands.sort(key=lambda nr: (round(nr[1]["train_oof"]["balanced_accuracy"], 6), nr[0] == args.shipped_rule), reverse=True)
    best = cands[0]
    out["selected_rule"] = best[0] if best[1]["train_oof"]["balanced_accuracy"] > ship["train_oof"]["balanced_accuracy"] + 1e-9 else args.shipped_rule
    out["selection_rule"] = ("max train-OOF balanced accuracy among rules with val-OOF accuracy >= shipped rule; "
                             "ties or no strict improvement -> keep shipped rule")
    dump_json(out, RESULTS / args.out)
    print(json.dumps({n: {"train_acc": round(r["train_oof"]["accuracy"], 3), "train_bal": round(r["train_oof"]["balanced_accuracy"], 3),
                          "train_robust": round(r["train_oof"]["frac_pred_robust"], 2),
                          "val_acc": round(r["val_oof"]["accuracy"], 3), "val_bal": round(r["val_oof"]["balanced_accuracy"], 3),
                          "val_robust": round(r["val_oof"]["frac_pred_robust"], 2)} for n, r in out["rules"].items()}, indent=1))
    print("selected:", out["selected_rule"])


if __name__ == "__main__":
    main()
