"""Merge CV shards, run paired comparisons and ablation summaries.

Writes
  results/cv_all.json      every spec from cv_level1.json, cv_level2_*.json, cv_level3*.json
  results/analysis.json    best-per-level table, paired L2-vs-L1 and vs-baseline tests,
                           intercept / auxiliary-data ablations, layer sweep, clamp effect

Usage: python -I analysis.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import json
import re

import numpy as np
import pandas as pd

import cv as cvmod
from common import RESULTS, dump_json, load_json

OOF = RESULTS / "oof"


def merge() -> dict:
    out = {}
    for p in sorted(RESULTS.glob("cv_level*.json")):
        d = load_json(p)
        for k, v in d.items():
            if "spec" in v:
                out[k] = v
    dump_json(out, RESULTS / "cv_all.json")
    return out


def best(cv_all: dict, pred) -> tuple[str, dict]:
    c = [(k, v) for k, v in cv_all.items() if pred(k, v)]
    c.sort(key=lambda kv: (round(kv[1]["balanced_accuracy"], 6), round(kv[1]["auroc"], 6)), reverse=True)
    return c[0]


def thr(v: dict) -> float:
    return 0.0 if v["spec"]["model"] == "logreg" else -cvmod.DROP_THRESHOLD


def oof_path(name: str):
    return cvmod.oof_file(OOF, name)      # ':' -> '@' (see cv.oof_file)


def oof(name: str) -> pd.DataFrame:
    return pd.read_csv(oof_path(name))


def clamp_effect(name: str, v: dict, lo=0.2, hi=0.8, min_batch=10) -> dict:
    """Apply the shipped batch clamp to the OOF scores, batch = configuration group."""
    from aimo_robust import model as linmodel

    d = oof(name)
    d = d[d.y.notna()]
    art = {"threshold": thr(v)}
    pred_plain = (d.score.values >= art["threshold"]).astype(float)
    pred_clamp = np.zeros(len(d))
    n_trig = 0
    for g, idx in d.groupby("group").indices.items():
        s = d.score.values[idx]
        p = linmodel.decide(s, art, batch_clamp=(lo, hi), min_batch=min_batch).astype(float)
        n_trig += int(abs(p.mean() - pred_plain[idx].mean()) > 1e-9)
        pred_clamp[idx] = p
    y = d.y.values
    return {"accuracy_plain": float((pred_plain == y).mean()), "accuracy_clamped": float((pred_clamp == y).mean()),
            "batches_triggered": n_trig, "n_batches": int(d.group.nunique()),
            "frac_pred_robust_plain": float(pred_plain.mean()), "frac_pred_robust_clamped": float(pred_clamp.mean()),
            "per_group_frac_pred_robust_plain": {g: float(pred_plain[idx].mean()) for g, idx in d.groupby("group").indices.items()}}


INCUMBENT = "L1_hand+tfidf_train+sf_fine_nointercepts"      # shipped 2026-10-21 (round 1)
INCUMBENT_R2 = "L1c_tfidf4000_train+sf_C30"                 # shipped 2026-10-22 (round-2 pool winner)


def is_r2_pool(k: str) -> bool:
    """The 75 candidates of the 2026-10-22 pool (the round-3 extension adds ``L1c_len*``)."""
    return k.startswith("L1c_") and not k.startswith("L1c_len")


def l1_selection(cv_all: dict, pool: dict, incumbent: str) -> dict:
    """Pre-stated rule (2026-10-22, re-used unchanged on 2026-10-23): the pool winner (max LOFO balanced
    accuracy, tie AUROC) replaces the incumbent only if it is not worse on either check -- LOFO balanced
    accuracy on the 80 training rows AND leave-one-val-family-out accuracy on the 24 val-sample rows -- and
    strictly better on at least one.  If the pool winner *is* the incumbent nothing changes."""
    out = {"incumbent": incumbent, "rule": "ship pool winner iff bal >= incumbent bal and val-OOF acc >= incumbent val-OOF acc, "
                                           "with a strict improvement on at least one; otherwise keep incumbent",
           "n_pool": len(pool)}
    if not pool or incumbent not in cv_all:
        out.update(pool_winner=None, shipped=incumbent, reason="no candidate pool")
        return out
    pw_name, pw = best(pool, lambda k, v: True)
    inc = cv_all[incumbent]
    pw_val = (pw.get("val_oof") or {}).get("accuracy", np.nan)
    inc_val = (inc.get("val_oof") or {}).get("accuracy", np.nan)
    d_bal = pw["balanced_accuracy"] - inc["balanced_accuracy"]
    d_val = pw_val - inc_val
    ok = (d_bal >= -1e-9) and (d_val >= -1e-9) and (d_bal > 1e-9 or d_val > 1e-9)
    out.update(pool_winner=pw_name, shipped=pw_name if ok else incumbent,
               pool_winner_bal=pw["balanced_accuracy"], incumbent_bal=inc["balanced_accuracy"],
               pool_winner_val_acc=pw_val, incumbent_val_acc=inc_val, delta_bal=d_bal, delta_val_acc=d_val,
               pool_winner_is_incumbent=(pw_name == incumbent),
               reason=("pool winner is the incumbent" if pw_name == incumbent else
                       "pool winner not worse on either check and better on at least one" if ok else
                       "pool winner ties the incumbent on both checks (no strict improvement)"
                       if (abs(d_bal) <= 1e-9 and abs(d_val) <= 1e-9) else
                       "pool winner fails a check (train LOFO balanced accuracy or val-sample OOF accuracy)"))
    # paired comparison pool winner vs incumbent on the 80 OOF rows
    if pw_name != incumbent and oof_path(pw_name).exists() and oof_path(incumbent).exists():
        out["paired_pool_winner_minus_incumbent"] = cvmod.paired_compare(oof(pw_name), oof(incumbent), 0.0, 0.0)
    return out


def pool_summary(cv_all: dict, pool: dict, incumbent: str) -> dict:
    """Table and one-factor-at-a-time summary of a candidate pool (train LOFO and val-sample OOF)."""
    out = {"n": len(pool),
           "table": sorted([{"name": k, "balanced_accuracy": v["balanced_accuracy"], "auroc": v["auroc"],
                             "accuracy": v["accuracy"], "frac_pred_robust": v["frac_pred_robust"],
                             "val_acc": (v.get("val_oof") or {}).get("accuracy"),
                             "val_bal": (v.get("val_oof") or {}).get("balanced_accuracy"),
                             "val_auc": (v.get("val_oof") or {}).get("auroc"),
                             "features": "+".join(v["spec"]["blocks"]) + (str(v["spec"].get("tfidf_max_features", 4000)) if "tfidf" in v["spec"]["blocks"] else ""),
                             "aux": ("train" if not v["spec"]["aux"] else "train+sf:" + v["spec"].get("sf_label", "max")),
                             "C": v["spec"]["grid"][0]} for k, v in pool.items()],
                           key=lambda r: (-r["balanced_accuracy"], -r["auroc"])),
           "bal_min": float(min(v["balanced_accuracy"] for v in pool.values())),
           "bal_max": float(max(v["balanced_accuracy"] for v in pool.values())),
           "bal_median": float(np.median([v["balanced_accuracy"] for v in pool.values()])),
           "n_above_incumbent": int(sum(v["balanced_accuracy"] > cv_all[incumbent]["balanced_accuracy"] + 1e-9 for v in pool.values())) if incumbent in cv_all else None,
           "incumbent": incumbent,
           "val_acc_min": float(min((v.get("val_oof") or {}).get("accuracy", np.nan) for v in pool.values())),
           "val_acc_max": float(max((v.get("val_oof") or {}).get("accuracy", np.nan) for v in pool.values())),
           "val_acc_median": float(np.median([(v.get("val_oof") or {}).get("accuracy", np.nan) for v in pool.values()])),
           "val_auc_median": float(np.median([(v.get("val_oof") or {}).get("auroc", np.nan) for v in pool.values()])),
           "n_val_acc_above_always_false": int(sum((v.get("val_oof") or {}).get("accuracy", 0) > 0.625 + 1e-9 for v in pool.values()))}
    by = {}
    for r in out["table"]:
        for key in (("features", r["features"]), ("aux", r["aux"]), ("C", str(r["C"]))):
            d = by.setdefault(key[0], {}).setdefault(key[1], {"best_bal": -1, "best_auc": -1, "mean_bal": [], "mean_val_acc": [], "best_val_acc": -1})
            d["best_bal"] = max(d["best_bal"], r["balanced_accuracy"])
            d["best_auc"] = max(d["best_auc"], r["auroc"])
            d["best_val_acc"] = max(d["best_val_acc"], r["val_acc"] if r["val_acc"] is not None else -1)
            d["mean_bal"].append(r["balanced_accuracy"])
            d["mean_val_acc"].append(r["val_acc"] if r["val_acc"] is not None else np.nan)
    for g in by.values():
        for d in g.values():
            d["mean_bal"] = float(np.mean(d["mean_bal"]))
            d["mean_val_acc"] = float(np.nanmean(d["mean_val_acc"]))
    out["by"] = by
    return out


def length_diagnostic(cv_all: dict) -> dict | None:
    """Round 3: true DeepSeek token count (``L1t_lentok*``) vs the model-free proxy (``L1c_len*``), same settings."""
    pairs = []
    for k, v in cv_all.items():
        if not k.startswith("L1t_"):
            continue
        c = k.replace("L1t_lentok", "L1c_len")
        if c in cv_all:
            w = cv_all[c]
            pairs.append({"tok": k, "proxy": c, "bal_tok": v["balanced_accuracy"], "bal_proxy": w["balanced_accuracy"],
                          "auc_tok": v["auroc"], "auc_proxy": w["auroc"],
                          "val_acc_tok": (v.get("val_oof") or {}).get("accuracy"), "val_acc_proxy": (w.get("val_oof") or {}).get("accuracy")})
    if not pairs:
        return None
    d_bal = np.asarray([p["bal_tok"] - p["bal_proxy"] for p in pairs])
    d_auc = np.asarray([p["auc_tok"] - p["auc_proxy"] for p in pairs])
    return {"n_pairs": len(pairs), "pairs": pairs,
            "mean_delta_bal_tok_minus_proxy": float(d_bal.mean()), "max_abs_delta_bal": float(np.abs(d_bal).max()),
            "mean_delta_auc_tok_minus_proxy": float(d_auc.mean()), "max_abs_delta_auc": float(np.abs(d_auc).max()),
            "best_bal_tok": float(max(p["bal_tok"] for p in pairs)), "best_bal_proxy": float(max(p["bal_proxy"] for p in pairs)),
            "best_auc_tok": float(max(p["auc_tok"] for p in pairs)), "best_auc_proxy": float(max(p["auc_proxy"] for p in pairs))}


def main() -> None:
    cv_all = merge()
    base = load_json(RESULTS / "cv_baselines.json")
    an = {"n_specs": len(cv_all)}

    # ---- Level 1: the 2026-10-21 incumbent (best of the 20 legacy specs) and the 2026-10-22 candidate pool
    l1_legacy_name, l1_legacy = best(cv_all, lambda k, v: k.startswith("L1_") and ":" not in k)   # the 20 specs of 2026-10-21
    pool_r2 = {k: v for k, v in cv_all.items() if is_r2_pool(k)}                                  # 75 candidates (2026-10-22)
    pool = {k: v for k, v in cv_all.items() if k.startswith("L1c_")}                               # 120 with the round-3 length candidates
    an["l1_selection_r2"] = l1_selection(cv_all, pool_r2, INCUMBENT)
    # round 3 (2026-10-23): same rule, incumbent = the round-2 pool winner, pool = 120 candidates
    an["l1_selection"] = l1_selection(cv_all, pool, INCUMBENT_R2) if len(pool) > len(pool_r2) else dict(an["l1_selection_r2"])
    an["l1_selection"]["round"] = 3 if len(pool) > len(pool_r2) else 2
    l1_name = an["l1_selection"]["shipped"]
    l1 = cv_all[l1_name]
    l2_only_name, l2_only = best(cv_all, lambda k, v: k.startswith("L2_") and tuple(v["spec"]["blocks"]) == ("hidden",))
    hid_any_name, hid_any = best(cv_all, lambda k, v: k.startswith(("L2_", "L3_")))
    wb_name, wb = (best(cv_all, lambda k, v: k.startswith("L3_") and "hidden" not in v["spec"]["blocks"])
                   if any(k.startswith("L3_") for k in cv_all) else (None, None))
    an["best"] = {"L1": {"name": l1_name, **l1}, "L2_hidden_only": {"name": l2_only_name, **l2_only},
                  "hidden_any": {"name": hid_any_name, **hid_any}, "L1_legacy": {"name": l1_legacy_name, **l1_legacy}}
    if pool:
        pw = an["l1_selection"]["pool_winner"]
        an["best"]["L1_pool_winner"] = {"name": pw, **cv_all[pw]}
        an["best"]["L1_r2_shipped"] = {"name": INCUMBENT_R2, **cv_all[INCUMBENT_R2]} if INCUMBENT_R2 in cv_all else None
    if any(k.startswith("L1c_len_") for k in cv_all):
        n, v = best(cv_all, lambda k, v: k.startswith("L1c_len_"))            # length block alone (3 model-free columns)
        an["best"]["L1_len_only"] = {"name": n, **v}
        n, v = best(cv_all, lambda k, v: k.startswith("L1c_len+tfidf"))
        an["best"]["L1_len_tfidf"] = {"name": n, **v}
        # paired against the round-2 shipped candidate on the same 80 OOF rows
        an["length_vs_r2_shipped"] = {}
        for tag in ("L1_len_only", "L1_len_tfidf"):
            nm = an["best"][tag]["name"]
            if nm != INCUMBENT_R2 and oof_path(nm).exists() and oof_path(INCUMBENT_R2).exists():
                an["length_vs_r2_shipped"][tag] = {"name": nm, **cvmod.paired_compare(oof(nm), oof(INCUMBENT_R2), 0.0, 0.0)}
    an["length_diag"] = length_diagnostic(cv_all)
    # ---- label-definition experiment (shipped incumbent spec, sample-full rows relabelled)
    lv = {}
    for lab, key in (("max", INCUMBENT), ("core", "L1_hand+tfidf_train+sf:core_fine_nointercepts"),
                     ("strict", "L1_hand+tfidf_train+sf:strict_fine_nointercepts"),
                     ("mean", "L1_hand+tfidf_train+sf:mean_fine_nointercepts")):
        if key in cv_all:
            v = cv_all[key]
            lv[lab] = {"name": key, **{m: v[m] for m in ("accuracy", "balanced_accuracy", "auroc", "accuracy_ci",
                                                       "balanced_accuracy_ci", "auroc_ci", "frac_pred_robust")},
                       "val_oof": v.get("val_oof")}
    an["label_variants"] = lv
    # ---- candidate pool summary and nested estimate
    nested_l1 = load_json(RESULTS / "cv_nested_level1.json") if (RESULTS / "cv_nested_level1.json").exists() else None
    nested_l1_r2 = load_json(RESULTS / "cv_nested_level1_r2.json") if (RESULTS / "cv_nested_level1_r2.json").exists() else None
    if pool_r2:
        an["pool_r2"] = pool_summary(cv_all, pool_r2, INCUMBENT)          # 75 candidates vs the 2026-10-21 incumbent
    if pool:
        an["pool"] = pool_summary(cv_all, pool, INCUMBENT_R2 if len(pool) > len(pool_r2) else INCUMBENT)
        an["pool"]["n_new_round3"] = len(pool) - len(pool_r2)
    if nested_l1:
        an["nested_l1"] = {k: nested_l1[k] for k in nested_l1 if k != "chosen"}
    if nested_l1_r2:
        an["nested_l1_r2"] = {k: nested_l1_r2[k] for k in nested_l1_r2 if k != "chosen"}
    tp = RESULTS / "round3" / "transfer_probe.json"
    an["transfer_probe"] = load_json(tp) if tp.exists() else None
    an["decision_rules"] = load_json(RESULTS / "decision_rules.json") if (RESULTS / "decision_rules.json").exists() else None
    if wb_name:
        an["best"]["L3_wb_only"] = {"name": wb_name, **wb}

    # ---- paired comparisons (same 80 OOF rows)
    def pc(a, va, b, vb):
        return cvmod.paired_compare(oof(a), oof(b), thr(va), thr(vb))

    an["paired"] = {
        "L2_hidden_only_minus_L1": pc(l2_only_name, l2_only, l1_name, l1),
        "hidden_any_minus_L1": pc(hid_any_name, hid_any, l1_name, l1),
    }
    # L1 vs always-true baseline: build a pseudo-OOF frame for always-true
    d1 = oof(l1_name)
    at = d1.copy()
    at["score"] = 1.0
    an["paired"]["L1_minus_always_true"] = cvmod.paired_compare(d1, at, thr(l1), 0.5)
    an["paired"]["hidden_any_minus_always_true"] = cvmod.paired_compare(oof(hid_any_name), at, thr(hid_any), 0.5)

    # ---- ablations: intercepts and auxiliary data (Level 1 hand features; hidden best layer)
    abl = {}
    for k, v in cv_all.items():
        if "nointercepts" in k or k.startswith("L1_hand_") or k.startswith("L1_hand+tfidf") or k.startswith("L1_tfidf"):
            abl[k] = {m: v[m] for m in ("accuracy", "balanced_accuracy", "auroc", "accuracy_ci", "balanced_accuracy_ci", "auroc_ci", "frac_pred_robust")}
    an["ablations"] = abl

    # ---- layer sweep table
    sweep = []
    for k, v in cv_all.items():
        m = re.match(r"L2_hidden_(last|mean)_L(\d+)_(train(?:\+sf\+math|\+sf)?)$", k)
        if m:
            sweep.append({"pooling": m.group(1), "layer": int(m.group(2)), "aux": m.group(3),
                          "auroc": v["auroc"], "balanced_accuracy": v["balanced_accuracy"], "accuracy": v["accuracy"],
                          "auroc_ci": v["auroc_ci"], "balanced_accuracy_ci": v["balanced_accuracy_ci"]})
    sweep.sort(key=lambda r: (r["aux"], r["pooling"], r["layer"]))
    an["layer_sweep"] = sweep
    if sweep:
        for pooling in ("last", "mean"):
            for aux in sorted({r["aux"] for r in sweep}):
                rows = [r for r in sweep if r["pooling"] == pooling and r["aux"] == aux]
                if rows:
                    an.setdefault("layer_sweep_summary", {})[f"{pooling}|{aux}"] = {
                        "n_layers": len(rows), "mean_auroc": float(np.mean([r["auroc"] for r in rows])),
                        "max_auroc": float(np.max([r["auroc"] for r in rows])),
                        "argmax_auroc_layer": int(rows[int(np.argmax([r["auroc"] for r in rows]))]["layer"]),
                        "mean_bal": float(np.mean([r["balanced_accuracy"] for r in rows])),
                        "max_bal": float(np.max([r["balanced_accuracy"] for r in rows])),
                        "argmax_bal_layer": int(rows[int(np.argmax([r["balanced_accuracy"] for r in rows]))]["layer"])}

    # ---- clamp effect on OOF (train prevalence 74%, so the clamp is expected to cost here)
    an["clamp_effect"] = {"L1": clamp_effect(l1_name, l1), "hidden_any": clamp_effect(hid_any_name, hid_any)}

    # ---- nested-selection diagnosis: where does the procedure lose?
    nested_csv = OOF / "L2_nested_selection.csv"
    if nested_csv.exists():
        import glob

        nest = pd.read_csv(nested_csv)
        single = oof(l2_only_name)
        chosen = {load_json(f)["family"]: load_json(f)["chosen"]["name"] for f in glob.glob(str(RESULTS / "nested" / "fold_*.json"))}
        nest["chosen"] = nest.family.map(chosen)
        mm = nest.merge(single[["idx", "score", "pred"]], on="idx", suffixes=("_nest", "_single"))
        same = mm[mm.chosen == l2_only_name]
        other = mm[mm.chosen != l2_only_name]
        an["nested_diagnosis"] = {
            "best_single_spec": l2_only_name,
            "folds_same_choice": int(same.family.nunique()), "rows_same_choice": int(len(same)),
            "score_corr_same": float(np.corrcoef(same.score_nest, same.score_single)[0, 1]) if len(same) > 2 else None,
            "decision_agreement_same": float((same.pred_nest == same.pred_single).mean()) if len(same) else None,
            "acc_nested_same": float((same.pred_nest == same.y).mean()) if len(same) else None,
            "acc_single_same": float((same.pred_single == same.y).mean()) if len(same) else None,
            "folds_other_choice": int(other.family.nunique()), "rows_other_choice": int(len(other)),
            "acc_nested_other": float((other.pred_nest == other.y).mean()) if len(other) else None,
            "acc_single_other": float((other.pred_single == other.y).mean()) if len(other) else None,
            "families_all_or_nothing": int(sum(1 for _, d in mm.groupby("family") if d.pred_nest.nunique() == 1 and len(d) > 1)),
            "families_multi_row": int(sum(1 for _, d in mm.groupby("family") if len(d) > 1)),
        }

    # ---- organisers' baselines (quoted; different data/CV)
    an["organizer_baselines_quoted"] = {
        "linear_probe_last_token_acc": 0.584, "uncertainty_based_acc": 0.692,
        "note": "DeepSeek-R1-0528-Qwen3-8B, 10-fold CV on an organiser sample set (arXiv:2607.13899); "
                "uncertainty-profiling kit README reports CV balanced accuracy 0.626 for qwen3-8b:low"}
    an["baselines_local"] = base
    an["unique_hand_features"] = len(__import__("aimo_robust.textfeat", fromlist=["x"]).HAND_FEATURE_NAMES)
    dump_json(an, RESULTS / "analysis.json")
    print(json.dumps({"best": {k: {"name": v["name"], "acc": round(v["accuracy"], 3), "bal": round(v["balanced_accuracy"], 3),
                                   "auc": round(v["auroc"], 3)} for k, v in an["best"].items()},
                      "paired": {k: {"d_acc": round(v["delta_accuracy"], 3), "ci": [round(x, 3) for x in v["delta_accuracy_ci"]],
                                     "p": round(v["mcnemar_exact_p"], 3)} for k, v in an["paired"].items()},
                      "clamp": {k: {kk: vv for kk, vv in v.items() if kk != "per_group_frac_pred_robust_plain"} for k, v in an["clamp_effect"].items()},
                      "sweep": an.get("layer_sweep_summary")}, indent=1))


if __name__ == "__main__":
    main()
