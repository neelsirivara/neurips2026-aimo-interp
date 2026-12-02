"""Nested model selection: how good is "sweep layers, keep the best" really?

For every outer family fold F, every candidate hidden-state spec (layer x pooling x
auxiliary set, C fixed to the value the sweep always chose) is scored by an inner
leave-one-family-out CV on the remaining families; the inner winner (by balanced
accuracy, tie AUROC) is refitted on the remaining families and predicts F.  The
resulting out-of-fold predictions estimate the accuracy of the *procedure*, free
of the winner's-curse bias of picking the best of 68 OOF numbers.

Usage: python -I nested_select.py --shard 0 --nshards 3   (then --merge)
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

LAYERS = list(range(0, 33, 2))
C_FIXED = 0.001
OUT = RESULTS / "nested"


def candidates() -> list[cvmod.Spec]:
    specs = []
    for aux_name, aux in (("train", ()), ("train+sf+math", ("sf", "math"))):
        for pooling in ("last", "mean"):
            for L in LAYERS:
                specs.append(cvmod.Spec(f"L2_hidden_{pooling}_L{L:02d}_{aux_name}", ("hidden",), layer=L,
                                        pooling=pooling, aux=aux, grid=(C_FIXED,)))
    return specs


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, spec: cvmod.Spec, feats: cvmod.Features) -> np.ndarray:
    Xtr, Xte, _ = cvmod.build_design(tr, te, spec, feats)
    est = cvmod.make_estimator(spec, C_FIXED).fit(Xtr, cvmod.target(tr, spec))
    return cvmod.scores_from(est, Xte, spec)


def inner_cv(tr_all: pd.DataFrame, ev_inner: pd.DataFrame, spec: cvmod.Spec, feats: cvmod.Features) -> tuple[float, float]:
    oof = np.full(len(ev_inner), np.nan)
    fams = sorted(ev_inner.family.unique())
    for G in fams:
        tr = tr_all[tr_all.family != G]
        te = ev_inner[ev_inner.family == G]
        idx = np.where(ev_inner.family.values == G)[0]
        oof[idx] = fit_predict(tr, te, spec, feats)
    y = ev_inner.y.values
    pred = (oof >= 0).astype(float)
    return balanced_accuracy_score(y, pred), roc_auc_score(y, oof)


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
    if args.merge:
        rows = []
        for p in sorted(OUT.glob("fold_*.json")):
            rows.append(load_json(p))
        assert len(rows) == len(fams), f"{len(rows)} folds of {len(fams)}"
        oof = pd.concat([pd.DataFrame(r["pred"]) for r in rows]).set_index("idx").loc[ev.index]
        res = cvmod.evaluate(oof.score.values, ev.y.values, ev.family.values, 0.0)
        res["chosen"] = {r["family"]: r["chosen"] for r in rows}
        chosen_names = [r["chosen"]["name"] for r in rows]
        res["chosen_counts"] = {n: chosen_names.count(n) for n in sorted(set(chosen_names))}
        res["chosen_layers"] = sorted(int(r["chosen"]["layer"]) for r in rows)
        res["chosen_pooling_counts"] = {p: sum(1 for r in rows if r["chosen"]["pooling"] == p) for p in ("last", "mean")}
        res["chosen_aux_counts"] = {a: sum(1 for r in rows if r["chosen"]["aux"] == a) for a in ("train", "train+sf+math")}
        res["inner_best_bal_mean"] = float(np.mean([r["chosen"]["inner_bal"] for r in rows]))
        res["n_candidates"] = len(candidates())
        res["c_fixed"] = C_FIXED
        cvmod.OOF_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"idx": ev.index, "pkey": ev.pkey.values, "family": ev.family.values, "group": ev.group.values,
                      "y": ev.y.values, "drop": ev["drop"].values, "score": oof.score.values,
                      "pred": (oof.score.values >= 0).astype(float)}).to_csv(cvmod.OOF_DIR / "L2_nested_selection.csv", index=False)
        dump_json(res, RESULTS / "cv_nested_selection.json")
        print(json.dumps({k: v for k, v in res.items() if k != "chosen"}, indent=1))
        return
    feats = cvmod.Features(df)
    specs = candidates()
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
            bal, auc = inner_cv(tr_all, ev_inner, spec, feats)
            table[spec.name] = {"bal": bal, "auc": auc}
            key = (round(bal, 6), round(auc, 6))
            if best is None or key > best[0]:
                best = (key, spec)
        spec = best[1]
        tr_all = cvmod.training_rows(df, spec)
        tr_all = tr_all[tr_all.family != F]
        te = ev[ev.family == F]
        s = fit_predict(tr_all, te, spec, feats)
        dump_json({"family": int(F), "chosen": {"name": spec.name, "layer": spec.layer, "pooling": spec.pooling,
                                                 "aux": "train" if not spec.aux else "train+" + "+".join(spec.aux),
                                                 "inner_bal": best[0][0], "inner_auc": best[0][1]},
                   "inner_table": table,
                   "pred": [{"idx": int(i), "score": float(v)} for i, v in zip(te.index, s)],
                   "seconds": round(time.time() - t0, 1)}, outp)
        print(f"fold family={F} chosen={spec.name} inner_bal={best[0][0]:.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
