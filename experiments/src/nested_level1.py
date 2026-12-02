"""Nested model selection for the Level-1 text models (2026-10-22 iteration).

The 2026-10-21 report selected the shipped text model as the best of 17 cross-validated
specifications without nesting, so its 72.7% balanced accuracy was mildly optimistic.
This script estimates the accuracy of the *procedure* "pick the candidate with the best
leave-one-family-out balanced accuracy (tie: AUROC)" over the fixed candidate pool
``cv.level1c_specs()`` (feature set x TF-IDF size x auxiliary rows x label rule x C):

    for every outer family F:
        for every candidate: inner LOFO over the remaining families -> inner bal / AUROC
        refit the inner winner on all rows except F, predict F

Everything goes through ``cv.build_design`` / ``cv.make_estimator`` so that the inner
fits are byte-identical to the single-candidate CV numbers in ``cv_level1c.json``.

Usage: python -I nested_level1.py --shard 0 --nshards 2   (then --merge)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import cv as cvmod
from common import RESULTS, dump_json, load_json

OUT = RESULTS / "nested_level1"


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, spec: cvmod.Spec, feats: cvmod.Features) -> np.ndarray:
    Xtr, Xte, _ = cvmod.build_design(tr, te, spec, feats)
    est = cvmod.make_estimator(spec, spec.grid[0]).fit(Xtr, cvmod.target(tr, spec))
    return cvmod.scores_from(est, Xte, spec)


def inner_cv(tr_all: pd.DataFrame, ev_inner: pd.DataFrame, spec: cvmod.Spec, feats: cvmod.Features) -> tuple[float, float, float]:
    oof = np.full(len(ev_inner), np.nan)
    for G in sorted(ev_inner.family.unique()):
        tr = tr_all[tr_all.family != G]
        te = ev_inner[ev_inner.family == G]
        if len(np.unique(cvmod.target(tr, spec))) < 2:
            return 0.0, 0.5, 0.0
        oof[np.where(ev_inner.family.values == G)[0]] = fit_predict(tr, te, spec, feats)
    y = ev_inner.y.values
    pred = (oof >= 0).astype(float)
    return (float(balanced_accuracy_score(y, pred)), float(roc_auc_score(y, oof)), float((pred == y).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = cvmod.load_rows()
    ev = df[df.source.eq("train") & df.y.notna()]
    fams = sorted(ev.family.unique())
    specs = cvmod.level1c_specs()
    if args.merge:
        rows = [load_json(p) for p in sorted(OUT.glob("fold_*.json"))]
        assert len(rows) == len(fams), f"{len(rows)} folds of {len(fams)}"
        oof = pd.concat([pd.DataFrame(r["pred"]) for r in rows]).set_index("idx").loc[ev.index]
        res = cvmod.evaluate(oof.score.values, ev.y.values, ev.family.values, 0.0)
        res["chosen"] = {r["family"]: r["chosen"] for r in rows}
        names = [r["chosen"]["name"] for r in rows]
        res["chosen_counts"] = {n: names.count(n) for n in sorted(set(names))}
        res["n_distinct_chosen"] = len(set(names))
        res["chosen_feature_counts"] = {}
        res["chosen_label_counts"] = {}
        res["chosen_c_counts"] = {}
        for r in rows:
            sp = r["chosen"]
            ft = "+".join(sp["blocks"]) + (str(sp["tfidf_max_features"]) if "tfidf" in sp["blocks"] else "")
            res["chosen_feature_counts"][ft] = res["chosen_feature_counts"].get(ft, 0) + 1
            lab = ("train" if not sp["aux"] else "train+sf:" + sp["sf_label"])
            res["chosen_label_counts"][lab] = res["chosen_label_counts"].get(lab, 0) + 1
            res["chosen_c_counts"][str(sp["grid"][0])] = res["chosen_c_counts"].get(str(sp["grid"][0]), 0) + 1
        res["inner_best_bal_mean"] = float(np.mean([r["chosen"]["inner_bal"] for r in rows]))
        res["n_candidates"] = len(specs)
        res["c_grid"] = list(cvmod.L1C_C_GRID)
        res["seconds_total"] = float(sum(r["seconds"] for r in rows))
        # the same procedure applied to all 27 families = the shipped pick (from cv_level1c.json)
        pool_path = RESULTS / "cv_level1c.json"
        if pool_path.exists():
            pool = load_json(pool_path)
            ranked = sorted(pool.items(), key=lambda kv: (round(kv[1]["balanced_accuracy"], 6), round(kv[1]["auroc"], 6)), reverse=True)
            res["full_data_pick"] = {"name": ranked[0][0], **{k: ranked[0][1][k] for k in ("accuracy", "balanced_accuracy", "auroc")}}
            res["full_data_pick"]["val_oof"] = ranked[0][1].get("val_oof")
            res["pool_best_balanced_accuracy"] = ranked[0][1]["balanced_accuracy"]
            res["pool_median_balanced_accuracy"] = float(np.median([v["balanced_accuracy"] for v in pool.values()]))
            res["pool_mean_balanced_accuracy"] = float(np.mean([v["balanced_accuracy"] for v in pool.values()]))
            res["optimism_best_minus_nested"] = float(ranked[0][1]["balanced_accuracy"] - res["balanced_accuracy"])
            res["full_data_pick_chosen_in_folds"] = int(names.count(ranked[0][0]))
        cvmod.OOF_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"idx": ev.index, "pkey": ev.pkey.values, "family": ev.family.values, "group": ev.group.values,
                      "y": ev.y.values, "drop": ev["drop"].values, "score": oof.score.values,
                      "pred": (oof.score.values >= 0).astype(float)}).to_csv(cvmod.OOF_DIR / "L1_nested_selection.csv", index=False)
        dump_json(res, RESULTS / "cv_nested_level1.json")
        print(json.dumps({k: v for k, v in res.items() if k != "chosen"}, indent=1))
        return
    feats = cvmod.Features(df)
    my_fams = [F for i, F in enumerate(fams) if i % args.nshards == args.shard]
    for F in my_fams:
        outp = OUT / f"fold_{int(F):03d}.json"
        if outp.exists():
            continue
        t0 = time.time()
        ev_inner = ev[ev.family != F]
        best = None
        table = {}
        for spec in specs:
            tr_all = cvmod.training_rows(df, spec)
            tr_all = tr_all[tr_all.family != F]
            bal, auc, acc = inner_cv(tr_all, ev_inner, spec, feats)
            table[spec.name] = {"bal": bal, "auc": auc, "acc": acc}
            key = (round(bal, 6), round(auc, 6))
            if best is None or key > best[0]:
                best = (key, spec)
        spec = best[1]
        tr_all = cvmod.training_rows(df, spec)
        tr_all = tr_all[tr_all.family != F]
        te = ev[ev.family == F]
        s = fit_predict(tr_all, te, spec, feats)
        dump_json({"family": int(F), "chosen": {**spec.to_dict(), "inner_bal": best[0][0], "inner_auc": best[0][1]},
                   "inner_table": table,
                   "pred": [{"idx": int(i), "score": float(v)} for i, v in zip(te.index, s)],
                   "seconds": round(time.time() - t0, 1)}, outp)
        print(f"fold family={F} chosen={spec.name} inner_bal={best[0][0]:.3f} inner_auc={best[0][1]:.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
