"""Nested Level-1 selection over the round-3 candidate pool (120 = 75 of 2026-10-22 + 45 length candidates).

Pre-registered in ``results/round3/PREREG.md`` (Part A.5).  The procedure is the one of
``nested_level1.py`` -- for every outer family fold, every candidate is scored by an inner
leave-one-family-out CV on the remaining families, the inner winner (max balanced accuracy, tie
AUROC, first in pool order on exact ties) is refitted and predicts the held-out family -- applied to
the enlarged pool.  The inner tables of the 75 old candidates are read from
``results/nested_level1/fold_*.json`` (same deterministic code path; a reproduction check recomputes
two of them in the first fold), the 45 new candidates (``cv.level1e_specs``) are computed here.

Usage: python -I nested_level1_r3.py --shard 0 --nshards 4   (then --merge)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

import cv as cvmod
from common import RESULTS, dump_json, load_json
from nested_level1 import fit_predict, inner_cv

OLD = RESULTS / "nested_level1"
OUT = RESULTS / "nested_level1_r3"
REPRO_SPECS = ("L1c_hand_train_C30", "L1c_tfidf1000_train+sf_C3")


def pool_specs() -> tuple[list[cvmod.Spec], list[cvmod.Spec]]:
    return cvmod.level1c_specs(), cvmod.level1e_specs()


def select(table: dict, order: list[str]):
    best = None
    for name in order:
        t = table[name]
        key = (round(t["bal"], 6), round(t["auc"], 6))
        if best is None or key > best[0]:
            best = (key, name)
    return best


def merge(ev: pd.DataFrame, fams: list, old_specs, new_specs) -> None:
    rows = [load_json(p) for p in sorted(OUT.glob("fold_*.json"))]
    assert len(rows) == len(fams), f"{len(rows)} folds of {len(fams)}"
    oof = pd.concat([pd.DataFrame(r["pred"]) for r in rows]).set_index("idx").loc[ev.index]
    res = cvmod.evaluate(oof.score.values, ev.y.values, ev.family.values, 0.0)
    by_name = {s.name: s for s in old_specs + new_specs}
    res["chosen"] = {r["family"]: r["chosen"] for r in rows}
    names = [r["chosen"]["name"] for r in rows]
    res["chosen_counts"] = {n: names.count(n) for n in sorted(set(names))}
    res["n_distinct_chosen"] = len(set(names))
    res["chosen_feature_counts"], res["chosen_label_counts"], res["chosen_c_counts"] = {}, {}, {}
    for r in rows:
        sp = r["chosen"]
        ft = "+".join(sp["blocks"]) + (str(sp["tfidf_max_features"]) if "tfidf" in sp["blocks"] else "")
        res["chosen_feature_counts"][ft] = res["chosen_feature_counts"].get(ft, 0) + 1
        lab = ("train" if not sp["aux"] else "train+sf:" + sp["sf_label"])
        res["chosen_label_counts"][lab] = res["chosen_label_counts"].get(lab, 0) + 1
        res["chosen_c_counts"][str(sp["grid"][0])] = res["chosen_c_counts"].get(str(sp["grid"][0]), 0) + 1
    res["inner_best_bal_mean"] = float(np.mean([r["chosen"]["inner_bal"] for r in rows]))
    res["n_candidates"] = len(old_specs) + len(new_specs)
    res["n_candidates_old"], res["n_candidates_new"] = len(old_specs), len(new_specs)
    res["c_grid"] = list(cvmod.L1C_C_GRID)
    res["seconds_total_new_candidates"] = float(sum(r["seconds"] for r in rows))
    res["chosen_changed_vs_r2_folds"] = int(sum(1 for r in rows if r["chosen"]["name"] != r["chosen_r2"]))
    res["chosen_len_block_folds"] = int(sum(1 for r in rows if "len" in r["chosen"]["blocks"]))
    res["reproduction_check"] = next((r["reproduction_check"] for r in rows if "reproduction_check" in r), None)
    # the same procedure applied to all 27 families = the pool pick (cv_level1c.json + cv_level1e.json)
    pool = {}
    for p in (RESULTS / "cv_level1c.json", RESULTS / "cv_level1e.json"):
        if p.exists():
            pool.update(load_json(p))
    pool = {k: v for k, v in pool.items() if k in by_name}
    if pool:
        ranked = sorted(pool.items(), key=lambda kv: (round(kv[1]["balanced_accuracy"], 6), round(kv[1]["auroc"], 6)), reverse=True)
        res["full_data_pick"] = {"name": ranked[0][0], **{k: ranked[0][1][k] for k in ("accuracy", "balanced_accuracy", "auroc")}}
        res["full_data_pick"]["val_oof"] = ranked[0][1].get("val_oof")
        res["pool_best_balanced_accuracy"] = ranked[0][1]["balanced_accuracy"]
        res["pool_median_balanced_accuracy"] = float(np.median([v["balanced_accuracy"] for v in pool.values()]))
        res["pool_mean_balanced_accuracy"] = float(np.mean([v["balanced_accuracy"] for v in pool.values()]))
        res["optimism_best_minus_nested"] = float(ranked[0][1]["balanced_accuracy"] - res["balanced_accuracy"])
        res["full_data_pick_chosen_in_folds"] = int(names.count(ranked[0][0]))
        res["n_pool_scored"] = len(pool)
    # preserve the round-2 (75-pool) result and OOF file once
    old_json, old_r2 = RESULTS / "cv_nested_level1.json", RESULTS / "cv_nested_level1_r2.json"
    if old_json.exists() and not old_r2.exists():
        prev = load_json(old_json)
        if prev.get("n_candidates") == len(old_specs):
            shutil.copyfile(old_json, old_r2)
    old_csv, old_csv_r2 = cvmod.OOF_DIR / "L1_nested_selection.csv", cvmod.OOF_DIR / "L1_nested_selection_r2.csv"
    if old_csv.exists() and not old_csv_r2.exists():
        shutil.copyfile(old_csv, old_csv_r2)
    pd.DataFrame({"idx": ev.index, "pkey": ev.pkey.values, "family": ev.family.values, "group": ev.group.values,
                  "y": ev.y.values, "drop": ev["drop"].values, "score": oof.score.values,
                  "pred": (oof.score.values >= 0).astype(float)}).to_csv(cvmod.OOF_DIR / "L1_nested_selection.csv", index=False)
    dump_json(res, RESULTS / "cv_nested_level1.json")
    print(json.dumps({k: v for k, v in res.items() if k != "chosen"}, indent=1))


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
    old_specs, new_specs = pool_specs()
    if args.merge:
        merge(ev, fams, old_specs, new_specs)
        return
    feats = cvmod.Features(df)
    order = [s.name for s in old_specs] + [s.name for s in new_specs]
    by_name = {s.name: s for s in old_specs + new_specs}
    my_fams = [F for i, F in enumerate(fams) if i % args.nshards == args.shard]
    for F in my_fams:
        outp = OUT / f"fold_{int(F):03d}.json"
        if outp.exists():
            continue
        t0 = time.time()
        old = load_json(OLD / f"fold_{int(F):03d}.json")
        table = dict(old["inner_table"])
        assert set(table) == {s.name for s in old_specs}, "old inner table does not cover the 75-candidate pool"
        ev_inner = ev[ev.family != F]
        extra = {}
        if int(F) == int(fams[0]):
            for name in REPRO_SPECS:
                spec = by_name[name]
                tr_all = cvmod.training_rows(df, spec)
                tr_all = tr_all[tr_all.family != F]
                bal, auc, acc = inner_cv(tr_all, ev_inner, spec, feats)
                extra[name] = {"stored": table[name], "recomputed": {"bal": bal, "auc": auc, "acc": acc},
                               "max_abs_diff": float(max(abs(bal - table[name]["bal"]), abs(auc - table[name]["auc"]), abs(acc - table[name]["acc"])))}
        for spec in new_specs:
            tr_all = cvmod.training_rows(df, spec)
            tr_all = tr_all[tr_all.family != F]
            bal, auc, acc = inner_cv(tr_all, ev_inner, spec, feats)
            table[spec.name] = {"bal": bal, "auc": auc, "acc": acc}
        key, name = select(table, order)
        spec = by_name[name]
        tr_all = cvmod.training_rows(df, spec)
        tr_all = tr_all[tr_all.family != F]
        te = ev[ev.family == F]
        s = fit_predict(tr_all, te, spec, feats)
        rec = {"family": int(F), "chosen": {**spec.to_dict(), "inner_bal": key[0], "inner_auc": key[1]},
               "chosen_r2": old["chosen"]["name"], "inner_table": table,
               "pred": [{"idx": int(i), "score": float(v)} for i, v in zip(te.index, s)],
               "seconds": round(time.time() - t0, 1)}
        if extra:
            rec["reproduction_check"] = extra
        dump_json(rec, outp)
        print(f"fold family={F} chosen={name} (r2: {old['chosen']['name']}) inner_bal={key[0]:.3f} inner_auc={key[1]:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
