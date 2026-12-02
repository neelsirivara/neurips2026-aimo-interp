"""Fit the selected specs on all training rows and export JSON artifacts.

Selection is data-driven from ``results/cv_all.json`` (written by analysis.py):
the best Level-1 spec and the best hidden-state spec (Level 2/3) by out-of-fold
balanced accuracy (ties: AUROC).  The hidden-state spec is shipped first in the
fallback chain only if its OOF balanced accuracy beats Level 1; otherwise only
Level 1 ships and the negative result is recorded in ``final_selection.json``.

Also produces
* ``results/val_sample_eval.json``   clean (overlap-excluded) and leaky val-sample accuracy
* ``results/noise_robustness.json``  prediction flip rate under multiplicative noise on
                                      hidden states (proxy for bf16 kernel differences)

Usage: python -I train_final.py [--l1 SPEC] [--l2 SPEC|none] [--clamp 0.2,0.8] [--min-batch 10]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd

import cv as cvmod
from aimo_robust import __version__ as PKG_VERSION
from aimo_robust import model as linmodel
from aimo_robust.encoder import ENCODER_ID
from aimo_robust.infer import group_key
from common import RESULTS, SEED, SUBMISSION, dump_json, load_json

ART = SUBMISSION / "bundle" / "artifacts"


def spec_from_dict(d: dict) -> cvmod.Spec:
    d = dict(d)
    d["blocks"] = tuple(d["blocks"])
    d["aux"] = tuple(d["aux"])
    d["grid"] = tuple(d["grid"])
    if "tfidf_ngram" in d:
        d["tfidf_ngram"] = tuple(d["tfidf_ngram"])
    return cvmod.Spec(**d)


def pick(cv_all: dict, prefixes: tuple[str, ...], exclude_substr: tuple[str, ...] = ()) -> tuple[str, dict]:
    cands = [(k, v) for k, v in cv_all.items() if k.startswith(prefixes) and "spec" in v
             and not any(s in k for s in exclude_substr)]
    if not cands:
        raise SystemExit(f"no candidates for {prefixes}")
    cands.sort(key=lambda kv: (round(kv[1]["balanced_accuracy"], 6), round(kv[1]["auroc"], 6)), reverse=True)
    return cands[0]


def fit_export(spec: cvmod.Spec, df: pd.DataFrame, feats: cvmod.Features, *, name: str, level: int,
               clamp, min_batch: int, cv_entry: dict | None, exclude_families: set | None = None,
               clamp_mode: str = "median") -> dict:
    tr = cvmod.training_rows(df, spec)
    if exclude_families:
        tr = tr[~tr.family.isin(exclude_families)]
    c = cvmod.select_c(tr, spec, feats)
    Xtr, _, state = cvmod.build_design(tr, tr.iloc[:1], spec, feats)
    est = cvmod.make_estimator(spec, c).fit(Xtr, cvmod.target(tr, spec))
    coef = est.coef_.ravel()
    groups = state["groups"]
    nf = len(coef) - len(groups)
    offsets = {g: float(coef[nf + j]) for j, g in enumerate(groups)}
    comp = [v for g, v in offsets.items() if g.startswith("aimo|")]
    art = {
        "name": name, "level": level, "kind": spec.model, "blocks": list(spec.blocks),
        "layer": int(spec.layer), "pooling": spec.pooling,
        "tfidf": state["tfidf"].to_dict() if state["tfidf"] is not None else None,
        "mu": state["mu"].tolist(), "sd": state["sd"].tolist(),
        "pca_mean": state["pca"].mean_.tolist() if state["pca"] is not None else None,
        "pca_components": state["pca"].components_.tolist() if state["pca"] is not None else None,
        "coef": coef[:nf].tolist(),
        "intercept": float(np.ravel(est.intercept_)[0]),
        "group_offsets": offsets,
        "default_offset": float(np.mean(comp)) if comp else 0.0,
        "threshold": float(cvmod.threshold_for(spec)),
        "sign": 1.0 if spec.model == "logreg" else -1.0,
        "batch_clamp": list(clamp) if clamp else None,
        "min_batch": int(min_batch),
        "clamp_mode": clamp_mode,
        "train_info": {
            "spec": spec.to_dict(), "C": c, "n_rows": int(len(tr)),
            "n_problems": int(tr.pkey.nunique()), "n_families": int(tr.family.nunique()),
            "sources": {s: int(n) for s, n in tr.source.value_counts().items()},
            "frac_robust_rows": float(np.nanmean(tr.y.values)) if spec.model == "logreg" else None,
            "n_features": int(nf), "groups": groups,
            "excluded_families": sorted(int(f) for f in exclude_families) if exclude_families else [],
            "cv_oof": {k: cv_entry[k] for k in ("accuracy", "balanced_accuracy", "auroc", "accuracy_ci",
                                                "balanced_accuracy_ci", "auroc_ci")} if cv_entry else None,
            "sklearn": __import__("sklearn").__version__, "numpy": np.__version__,
            "python": platform.python_version(), "seed": SEED, "package_version": PKG_VERSION,
        },
    }
    return art


def to_numpy_art(a: dict) -> dict:
    b = dict(a)
    for k in ("mu", "sd", "coef", "pca_mean", "pca_components"):
        if b.get(k) is not None:
            b[k] = np.asarray(b[k], dtype=np.float64)
    return b


def features_for(art: dict, feats: cvmod.Features, keys: list[str]) -> np.ndarray:
    from aimo_robust.textfeat import CharNgramTfidf

    blocks = []
    for b in art["blocks"]:
        if b == "tfidf":
            tf = CharNgramTfidf.from_dict(art["tfidf"])
            blocks.append(feats.block("tfidf", keys, tfidf=tf))
        else:
            blocks.append(feats.block(b, keys, layer=art["layer"], pooling=art["pooling"]))
    return np.concatenate(blocks, axis=1)


def eval_rows(art: dict, feats: cvmod.Features, rows: pd.DataFrame, *, clamp=False) -> dict:
    a = to_numpy_art(art)
    X = features_for(art, feats, rows.pkey.tolist())
    groups = [group_key(m, e) for m, e in zip(rows.model_id, rows.effort)]
    s = linmodel.score(X, groups, a)
    pred = (s >= a["threshold"]).astype(float) if not clamp else None
    y = rows.y.values
    acc = float((pred == y).mean())
    tpr = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
    tnr = float(1 - pred[y == 0].mean()) if (y == 0).any() else float("nan")
    from sklearn.metrics import roc_auc_score

    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")
    rng = np.random.default_rng(SEED)
    fam = rows.family.values
    fams = np.unique(fam)
    accs = []
    for _ in range(2000):
        pickf = rng.choice(fams, size=len(fams), replace=True)
        idx = np.concatenate([np.where(fam == f)[0] for f in pickf])
        accs.append((pred[idx] == y[idx]).mean())
    return {"n": int(len(rows)), "accuracy": acc, "accuracy_ci": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "balanced_accuracy": float(np.nanmean([tpr, tnr])), "auroc": auc, "frac_pred_robust": float(pred.mean()),
            "frac_true_robust": float(y.mean()), "n_families": int(len(fams)),
            "groups_seen": int(sum(g in a["group_offsets"] for g in groups))}


def noise_check(art: dict, feats: cvmod.Features, df: pd.DataFrame, rel_levels=(0.005, 0.01, 0.02, 0.05), n_rep=50) -> dict:
    """Flip rate of the shipped decision when every hidden feature is multiplied by (1 + eps*N(0,1))."""
    if not any(b in ("hidden", "wb") for b in art["blocks"]):
        return {"skipped": "no hidden features"}
    a = to_numpy_art(art)
    ev = df[df.source.eq("train") & df.y.notna()]
    X = features_for(art, feats, ev.pkey.tolist())
    groups = [group_key(m, e) for m, e in zip(ev.model_id, ev.effort)]
    base = linmodel.score(X, groups, a) >= a["threshold"]
    rng = np.random.default_rng(SEED)
    out = {}
    for eps in rel_levels:
        flips = []
        for _ in range(n_rep):
            Xn = X * (1.0 + eps * rng.standard_normal(X.shape))
            flips.append(float(((linmodel.score(Xn, groups, a) >= a["threshold"]) != base).mean()))
        out[str(eps)] = {"flip_rate_mean": float(np.mean(flips)), "flip_rate_max": float(np.max(flips))}
    margins = np.abs(linmodel.score(X, groups, a) - a["threshold"])
    out["margin_quantiles"] = {q: float(np.quantile(margins, float(q))) for q in ("0.05", "0.25", "0.5")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", default="auto")
    ap.add_argument("--l2", default="auto", help="spec name, 'auto' or 'none'")
    ap.add_argument("--clamp", default="auto", help="lo,hi | none | auto (= rule selected in results/decision_rules.json)")
    ap.add_argument("--clamp-mode", default="auto", help="median | edge | auto")
    ap.add_argument("--min-batch", type=int, default=10)
    ap.add_argument("--force-l2", action="store_true", help="ship L2 first even if it does not beat L1 OOF")
    ap.add_argument("--note", default="", help="free-text justification recorded in final_selection.json (e.g. for an explicit --l1)")
    args = ap.parse_args()
    dr_path = RESULTS / "decision_rules.json"
    dr = load_json(dr_path) if dr_path.exists() else None
    rule_name = dr["selected_rule"] if dr else "clamp_median_20_80"
    rule_cfg = {"plain": (None, "median"), "clamp_median_20_80": ((0.2, 0.8), "median"), "clamp_median_30_70": ((0.3, 0.7), "median"),
                "clamp_edge_20_80": ((0.2, 0.8), "edge"), "clamp_edge_30_70": ((0.3, 0.7), "edge"),
                "clamp_edge_40_60": ((0.4, 0.6), "edge"), "rank_50": ((0.5, 0.5), "edge")}
    if rule_name not in rule_cfg:
        raise SystemExit(f"decision rule {rule_name} is not a batch rule the artifact can express")
    if args.clamp == "auto":
        clamp, clamp_mode = rule_cfg[rule_name]
    else:
        clamp = tuple(float(x) for x in args.clamp.split(",")) if args.clamp and args.clamp != "none" else None
        clamp_mode = "median" if args.clamp_mode == "auto" else args.clamp_mode
    if args.clamp_mode != "auto":
        clamp_mode = args.clamp_mode

    cv_all = load_json(RESULTS / "cv_all.json")
    an_path = RESULTS / "analysis.json"
    an = load_json(an_path) if an_path.exists() else None
    df = cvmod.load_rows()
    feats = cvmod.Features(df)
    t0 = time.time()

    if args.l1 == "auto":
        if an and an.get("l1_selection", {}).get("shipped"):
            l1_name = an["l1_selection"]["shipped"]          # pre-stated rule applied in analysis.py
        else:
            l1_name = pick(cv_all, ("L1_",))[0]
        l1_cv = cv_all[l1_name]
    else:
        l1_name, l1_cv = args.l1, cv_all[args.l1]
    l2_name = l2_cv = None
    if args.l2 != "none":
        l2_name, l2_cv = (pick(cv_all, ("L2_", "L3_")) if args.l2 == "auto" else (args.l2, cv_all[args.l2]))
    print("selected L1:", l1_name, {k: round(l1_cv[k], 3) for k in ("accuracy", "balanced_accuracy", "auroc")})
    if l2_name:
        print("selected L2/3:", l2_name, {k: round(l2_cv[k], 3) for k in ("accuracy", "balanced_accuracy", "auroc")})

    ART.mkdir(parents=True, exist_ok=True)
    l1_spec = spec_from_dict(l1_cv["spec"])
    l1_art = fit_export(l1_spec, df, feats, name=l1_name, level=1, clamp=clamp, min_batch=args.min_batch, cv_entry=l1_cv,
                        clamp_mode=clamp_mode)
    dump_json(l1_art, ART / "level1.json")
    arts = {"level1": l1_art}
    ship_l2 = False
    if l2_name:
        l2_spec = spec_from_dict(l2_cv["spec"])
        lvl = 3 if any(b == "wb" for b in l2_spec.blocks) else 2
        l2_art = fit_export(l2_spec, df, feats, name=l2_name, level=lvl, clamp=clamp, min_batch=args.min_batch, cv_entry=l2_cv,
                            clamp_mode=clamp_mode)
        dump_json(l2_art, ART / "level2.json")
        arts["level2"] = l2_art
        # Conservative rule: the hidden-state level was selected among ~70 specs, so its OOF number
        # is optimistically biased.  If the nested-selection estimate exists, use it instead.
        nested_path = RESULTS / "cv_nested_selection.json"
        nested = load_json(nested_path) if nested_path.exists() else None
        l2_est = nested["balanced_accuracy"] if nested else l2_cv["balanced_accuracy"]
        ship_l2 = args.force_l2 or (l2_est > l1_cv["balanced_accuracy"] + 1e-9)

    # prior
    trl = df[df.source.eq("train") & df.y.notna()]
    gm = {group_key(m, e): bool(d.y.mean() >= 0.5) for (m, e), d in trl.groupby(["model_id", "effort"])}
    prior = {"group_majority": gm, "group_frac_robust": {group_key(m, e): float(d.y.mean()) for (m, e), d in trl.groupby(["model_id", "effort"])},
             "default": bool(trl.y.mean() >= 0.5), "n_rows": int(len(trl))}
    dump_json(prior, ART / "prior.json")

    chain = (["artifacts/level2.json", "artifacts/level1.json"] if ship_l2 else ["artifacts/level1.json"])
    manifest = {"artifacts": chain, "prior": "artifacts/prior.json", "encoder_id": ENCODER_ID,
                "package_version": PKG_VERSION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "note": "fallback order; each level is a plain-numpy linear scorer (see aimo_robust/model.py)"}
    dump_json(manifest, ART / "manifest.json")
    # artifacts that are not in the fallback chain do not travel in the bundle
    unshipped = RESULTS / "unshipped_artifacts"
    unshipped.mkdir(parents=True, exist_ok=True)
    if not ship_l2 and (ART / "level2.json").exists():
        (ART / "level2.json").replace(unshipped / "level2.json")
        arts_path = {"level1": ART / "level1.json", "level2": unshipped / "level2.json"}
    else:
        for stale in unshipped.glob("*.json"):
            stale.unlink()

    # ---- val-sample: leaky (all training rows) and clean (families overlapping val excluded)
    val = df[df.source.eq("val") & df.y.notna()]
    val_fams = set(val.family.unique())
    ve = {}
    for key, art in arts.items():
        ve[key] = {"leaky": eval_rows(art, feats, val)}
        spec = spec_from_dict(art["train_info"]["spec"])
        clean_art = fit_export(spec, df, feats, name=art["name"], level=art["level"], clamp=None, min_batch=0,
                               cv_entry=None, exclude_families=val_fams)
        ve[key]["clean"] = eval_rows(clean_art, feats, val)
        ve[key]["clean"]["n_train_rows"] = clean_art["train_info"]["n_rows"]
        ve[key]["oof"] = cvmod.run_spec_val_oof(spec, df, feats)
        ve[key]["oof"]["description"] = "leave-one-val-family-out; trained on all other training + auxiliary rows"
    ve["val_prior_always_true"] = float(val.y.mean())
    ve["val_prior_always_false"] = float(1 - val.y.mean())
    ve["n_val_rows"] = int(len(val))
    ve["n_val_problems"] = int(val.pkey.nunique())
    ve["n_val_families_overlapping_train"] = int(len(val_fams & set(df[df.source.eq("train")].family.unique())))
    dump_json(ve, RESULTS / "val_sample_eval.json")

    nz = {key: noise_check(art, feats, df) for key, art in arts.items()}
    dump_json(nz, RESULTS / "noise_robustness.json")

    tp_path = RESULTS / "round3" / "transfer_probe.json"
    tp = load_json(tp_path) if tp_path.exists() else None
    sel = {"l1": {"name": l1_name, **{k: l1_cv[k] for k in ("accuracy", "balanced_accuracy", "auroc", "accuracy_ci", "balanced_accuracy_ci", "auroc_ci")}},
           # round 3 (2026-10-23): the MATH->AIMO transferred DeepSeek hidden-state probe ships only if its pre-registered gate passes
           "probe_gate": (tp["gate"] if tp else None), "probe_shipped": bool(tp and tp["gate"]["pass"]),
           "l1_round": (an or {}).get("l1_selection", {}).get("round"),
           "l2": ({"name": l2_name, **{k: l2_cv[k] for k in ("accuracy", "balanced_accuracy", "auroc", "accuracy_ci", "balanced_accuracy_ci", "auroc_ci")}} if l2_name else None),
           "ship_l2_first": ship_l2, "chain": chain, "clamp": clamp, "min_batch": args.min_batch,
           "clamp_mode": clamp_mode, "decision_rule": rule_name if args.clamp == "auto" else "manual",
           "l1_selection": (an or {}).get("l1_selection"),
           "l2_estimate_used_for_decision": (l2_est if l2_name else None),
           "l2_estimate_source": ("nested_selection" if (l2_name and (RESULTS / "cv_nested_selection.json").exists()) else "oof_best"),
           "nested_selection": ({k: (load_json(RESULTS / "cv_nested_selection.json")[k]) for k in ("accuracy", "balanced_accuracy", "auroc", "accuracy_ci", "balanced_accuracy_ci", "auroc_ci", "chosen_counts", "chosen_layers")} if (RESULTS / "cv_nested_selection.json").exists() else None),
           "selection_rule": "Level 1: analysis.l1_selection (pool winner by max LOFO balanced accuracy, tie AUROC, replaces the incumbent of the previous round only if not worse on train LOFO bal. acc. and val-sample OOF acc.); Qwen3.5-4B hidden-state level shipped first only if its nested-selection balanced accuracy (fallback: OOF) beats level 1's OOF balanced accuracy; MATH->AIMO transferred DeepSeek probe shipped only if results/round3/transfer_probe.json gate passes; batch decision rule from decision_rules.json",
           "l1_explicit": args.l1 != "auto", "note": args.note,
           "l1_auto_pick": pick(cv_all, ("L1_",))[0], "l1_pool_pick": (pick(cv_all, ("L1c_",))[0] if any(k.startswith("L1c_") for k in cv_all) else None),
           "artifact_bytes": {p.name: p.stat().st_size for p in ART.glob("*.json")},
           "seconds": round(time.time() - t0, 1)}
    dump_json(sel, RESULTS / "final_selection.json")
    print(json.dumps({k: v for k, v in sel.items() if k not in ("l1", "l2")}, indent=1))
    print("val-sample:", json.dumps({k: (v if not isinstance(v, dict) else {kk: (vv["accuracy"] if isinstance(vv, dict) else vv) for kk, vv in v.items()}) for k, v in ve.items()}, indent=1))
    print("noise:", json.dumps(nz, indent=1)[:1500])


if __name__ == "__main__":
    main()
