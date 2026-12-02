"""Round-3 decision record (2026-10-23), pre-registered in ``results/round3/PREREG.md``.

Collects, in one file, everything the round-3 ship decision rests on:

* Part A: the 120-candidate pool winner vs the incumbent ``L1c_tfidf4000_train+sf_C30`` under the
  unchanged ship rule (``analysis.json: l1_selection``), with paired cluster-bootstrap differences
  (accuracy, balanced accuracy, AUROC), McNemar, and how many decisions actually differ;
  the nested estimate of the 120-pool procedure vs the 75-pool procedure of round 2 (paired on the
  same 80 rows); the re-run of the decision-rule comparison on the shipped candidate.
* Part B: the integration gate of the MATH->AIMO transfer test (``round3/transfer_probe.json``).
* Part C: the generation-feature default (not shipped) and the reason.
* The bundle state (sha256 of both archives; rebuilt or not).

Writes ``results/round3/decision.json``.  Usage: python -I round3_decision.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import cv as cvmod
from common import MAC, RESULTS, SEED, SUBMISSION, dump_json, load_json

R3 = RESULTS / "round3"
INCUMBENT = "L1c_tfidf4000_train+sf_C30"


def paired_auroc(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = cvmod.N_BOOT) -> dict:
    """Cluster bootstrap (families) of AUROC(a) - AUROC(b) on the same rows."""
    assert (a.idx.values == b.idx.values).all()
    m = a.y.notna().values
    y, fam, sa, sb = a.y.values[m], a.family.values[m], a.score.values[m], b.score.values[m]
    rng = np.random.default_rng(SEED)
    fams = np.unique(fam)
    by = {f: np.where(fam == f)[0] for f in fams}
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([by[f] for f in rng.choice(fams, size=len(fams), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        d.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    return {"delta_auroc": float(roc_auc_score(y, sa) - roc_auc_score(y, sb)),
            "delta_auroc_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "n": int(m.sum())}


def summary(v: dict) -> dict:
    keys = ("accuracy", "accuracy_ci", "balanced_accuracy", "balanced_accuracy_ci", "auroc", "auroc_ci", "frac_pred_robust", "n", "n_families")
    out = {k: v[k] for k in keys if k in v}
    if v.get("val_oof"):
        out["val_oof"] = {k: v["val_oof"][k] for k in keys if k in v["val_oof"]}
    if v.get("spec"):
        sp = v["spec"]
        out["features"] = "+".join(sp["blocks"]) + (str(sp.get("tfidf_max_features", 4000)) if "tfidf" in sp["blocks"] else "")
        out["training_rows"] = "train" if not sp["aux"] else "train+sf:" + sp.get("sf_label", "max")
        out["C"] = sp["grid"][0]
    return out


def sha(p: _Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def import_check() -> dict:
    """Unzip both archives into a temporary directory and run the bundle builder's import whitelist on them
    (``build_bundle.check_imports`` raises on a disallowed import; its ``main`` is not run, so nothing is rebuilt)."""
    import tempfile
    import zipfile

    import build_bundle

    res = {}
    with tempfile.TemporaryDirectory(prefix="r3_import_check_") as tmp:
        for name in ("aimo_main.zip", "aimo_small.zip"):
            d = _Path(tmp) / name.replace(".zip", "")
            with zipfile.ZipFile(SUBMISSION / name) as z:
                z.extractall(d)
                files = sorted(z.namelist())
            imports = build_bundle.check_imports(d)
            res[name] = {"n_files": len(files), "files": files, "top_level_imports": sorted(imports),
                         "allowed": True, "bundle_dir_identical": all(
                             (SUBMISSION / "bundle" / f).exists() and (SUBMISSION / "bundle" / f).read_bytes() == (d / f).read_bytes()
                             for f in files if f != "small.txt")}
    return res


def local_eval_record() -> dict:
    """Round-3 local-eval runs on the unzipped archives (tags ``r3_*``) and whether their predictions equal round 2's."""
    out = {}
    for tag, old in (("r3_val_sample", "val_sample"), ("r3_train_cases", "train_cases"), ("r3_val_sample_small", "val_sample")):
        p = RESULTS / f"local_eval_{tag}.json"
        if not p.exists():
            continue
        s = load_json(p)
        same = []
        for r in range(s["runs"]):
            a, b = RESULTS / "local_eval" / f"{tag}_run{r}.json", RESULTS / "local_eval" / f"{old}_run0.json"
            same.append(load_json(a)["predictions"] == load_json(b)["predictions"])
        out[tag] = {k: s[k] for k in ("scores", "balanced_accuracy", "runs", "deterministic", "wall_seconds", "levels_used",
                                      "frac_pred_robust", "clamped_batches", "n_cases")} | {"predictions_identical_to_round2": all(same)}
    return out


MAC_MODELS = {"deepseek": "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B", "qwen35": "Qwen_Qwen3.5-4B",
              "skywork": "Skywork_Skywork-OR1-Math-7B", "olmo": "allenai_Olmo-3-7B-Think"}


def length_proxy_check() -> dict:
    """Label-free check quoted in PREREG.md: the model-free piece count (``textfeat.length_features``) against the
    true prompt-token counts measured on the Mac (organisers' user-only template), over all public problems."""
    df = cvmod.load_rows()
    feats = cvmod.Features(df)
    out = {}
    for key in ("deepseek", "qwen35"):
        idx = MAC / "hidden" / MAC_MODELS[key] / "index.jsonl"
        if not idx.exists():
            continue
        tok = {}
        for line in idx.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["variant"] == "user":
                tok[r["problem_id"]] = float(r["prompt_tokens"])
        keys = sorted(k for k in tok if k in feats.len)
        pieces = np.expm1(np.asarray([feats.len[k][2] for k in keys]))
        t = np.asarray([tok[k] for k in keys])
        slope, icpt = np.polyfit(pieces, t, 1)
        out[key] = {"n": len(keys), "pearson_log": float(np.corrcoef(np.log1p(pieces), np.log1p(t))[0, 1]),
                    "pearson_raw": float(np.corrcoef(pieces, t)[0, 1]),
                    "residual_sd_tokens": float(np.std(t - (slope * pieces + icpt), ddof=2)),
                    "slope_tokens_per_piece": float(slope), "intercept_tokens": float(icpt)}
    return out


def mac_generation_summary() -> dict:
    """Counts behind the generation-feature statements: rows, generated tokens, cap hits on AIMO problems, failures."""
    out = {"per_model": {}}
    tot = 0
    for key, safe in MAC_MODELS.items():
        p = MAC / "features" / f"{safe}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        aimo = [r for r in rows if r.get("source") != "math"]
        fails = MAC / "features" / f"{safe}.failures.jsonl"
        n_fail = len({pid for line in fails.read_text(encoding="utf-8").splitlines() if line.strip()
                      for pid in json.loads(line).get("problem_ids", [])}) if fails.exists() else 0
        toks = int(sum(r.get("gen_num_tokens") or 0 for r in rows))
        tot += toks
        out["per_model"][key] = {"n_rows": len(rows), "n_aimo": len(aimo), "n_math": len(rows) - len(aimo), "generated_tokens": toks,
                                 "aimo_hit_cap": int(sum(bool(r.get("hit_cap")) for r in aimo)), "failed_problems": n_fail,
                                 "max_new_tokens": rows[0]["settings"].get("max_new_tokens") if rows else None}
    out["generated_tokens_total"] = tot
    out["failed_problems_total"] = int(sum(v["failed_problems"] for v in out["per_model"].values()))
    return out


def main() -> None:
    cv_all = load_json(RESULTS / "cv_all.json")
    an = load_json(RESULTS / "analysis.json")
    sel = an["l1_selection"]
    assert sel["round"] == 3 and sel["incumbent"] == INCUMBENT, sel
    pw = sel["pool_winner"]
    out = {"prereg": "results/round3/PREREG.md", "seed": SEED, "date": "2026-10-23"}

    # ------------------------------------------------------------------ Part A: ship rule
    tr_inc, tr_pw = pd.read_csv(cvmod.oof_file(cvmod.OOF_DIR, INCUMBENT)), pd.read_csv(cvmod.oof_file(cvmod.OOF_DIR, pw))
    va_inc, va_pw = pd.read_csv(cvmod.oof_file(cvmod.OOF_VAL_DIR, INCUMBENT)), pd.read_csv(cvmod.oof_file(cvmod.OOF_VAL_DIR, pw))
    tr_inc, tr_pw = tr_inc[tr_inc.y.notna()].reset_index(drop=True), tr_pw[tr_pw.y.notna()].reset_index(drop=True)
    va_inc, va_pw = va_inc[va_inc.y.notna()].reset_index(drop=True), va_pw[va_pw.y.notna()].reset_index(drop=True)
    d_bal, d_val = sel["delta_bal"], sel["delta_val_acc"]
    checks = {"train_lofo_bal_not_worse": bool(d_bal >= -1e-9), "val_oof_acc_not_worse": bool(d_val >= -1e-9),
              "strictly_better_on_at_least_one": bool(d_bal > 1e-9 or d_val > 1e-9)}
    changed = sel["shipped"] != INCUMBENT
    pw_inc_train = {
        "n_rows": int(len(tr_inc)),
        "n_decisions_differ": int(((tr_pw.score.values >= 0) != (tr_inc.score.values >= 0)).sum()),
        "spearman_scores": float(pd.Series(tr_pw.score.values).corr(pd.Series(tr_inc.score.values), method="spearman")),
        "paired": sel.get("paired_pool_winner_minus_incumbent"),
        "paired_auroc": paired_auroc(tr_pw, tr_inc)}
    pw_inc_val = {
        "n_rows": int(len(va_inc)),
        "n_decisions_differ": int(((va_pw.score.values >= 0) != (va_inc.score.values >= 0)).sum()),
        "spearman_scores": float(pd.Series(va_pw.score.values).corr(pd.Series(va_inc.score.values), method="spearman")),
        "delta_auroc": float(cv_all[pw]["val_oof"]["auroc"] - cv_all[INCUMBENT]["val_oof"]["auroc"])}
    out["A_ship_rule"] = {
        "rule": sel["rule"], "incumbent": INCUMBENT, "pool_winner": pw, "n_pool": sel["n_pool"],
        "pool_winner_selected_by": ("tie on LOFO balanced accuracy broken by AUROC"
                                    if abs(cv_all[pw]["balanced_accuracy"] - cv_all[INCUMBENT]["balanced_accuracy"]) <= 1e-9 else "LOFO balanced accuracy"),
        "incumbent_cv": summary(cv_all[INCUMBENT]), "pool_winner_cv": summary(cv_all[pw]),
        "delta_train_bal": d_bal, "delta_val_acc": d_val,
        "delta_train_auroc": float(cv_all[pw]["auroc"] - cv_all[INCUMBENT]["auroc"]),
        "checks": checks, "changed": changed, "shipped": sel["shipped"], "reason": sel["reason"],
        "pool_winner_vs_incumbent_train": pw_inc_train, "pool_winner_vs_incumbent_val": pw_inc_val,
        "pool_summary": {k: an["pool"][k] for k in an["pool"] if k not in ("table", "by")},
        "best_length_only": summary(an["best"]["L1_len_only"]) | {"name": an["best"]["L1_len_only"]["name"]},
        "best_length_only_vs_incumbent": (an.get("length_vs_r2_shipped") or {}).get("L1_len_only"),
        "true_tokens_vs_proxy": {k: v for k, v in (an.get("length_diag") or {}).items() if k != "pairs"}}

    # ------------------------------------------------------------------ Part A: nested estimates
    n3, n2 = load_json(RESULTS / "cv_nested_level1.json"), load_json(RESULTS / "cv_nested_level1_r2.json")
    o3, o2 = pd.read_csv(cvmod.OOF_DIR / "L1_nested_selection.csv"), pd.read_csv(cvmod.OOF_DIR / "L1_nested_selection_r2.csv")
    o3, o2 = o3[o3.y.notna()].reset_index(drop=True), o2[o2.y.notna()].reset_index(drop=True)
    keep = ("accuracy", "accuracy_ci", "balanced_accuracy", "balanced_accuracy_ci", "auroc", "auroc_ci", "frac_pred_robust",
            "n_candidates", "n_distinct_chosen", "chosen_counts", "chosen_feature_counts", "chosen_label_counts", "chosen_c_counts",
            "inner_best_bal_mean", "pool_best_balanced_accuracy", "pool_median_balanced_accuracy", "optimism_best_minus_nested")
    extra3 = ("chosen_changed_vs_r2_folds", "chosen_len_block_folds", "full_data_pick_chosen_in_folds", "reproduction_check")
    diff = (o3.score.values >= 0) != (o2.score.values >= 0)
    out["A_nested"] = {
        "r3_120_pool": {k: n3[k] for k in keep if k in n3} | {k: n3[k] for k in extra3 if k in n3},
        "r2_75_pool": {k: n2[k] for k in keep if k in n2},
        "paired_r3_minus_r2": cvmod.paired_compare(o3, o2, 0.0, 0.0) | paired_auroc(o3, o2),
        "n_rows_decisions_differ": int(diff.sum()),
        "n_families_prediction_changed": int(pd.Series(diff).groupby(o3.family.values).any().sum()),
        "note": "same 27 outer folds and inner protocol; the 120-pool adds 45 length candidates to the 75 of round 2"}

    # ------------------------------------------------------------------ Part A: decision rule re-run
    dr_old, dr_new = load_json(RESULTS / "decision_rules.json"), load_json(R3 / "decision_rules_r3.json")
    out["A_decision_rule"] = {"spec": dr_new["spec"], "selected_rule": dr_new["selected_rule"],
                              "identical_to_round2_file": dr_old == dr_new, "rule": dr_new["selection_rule"]}

    # ------------------------------------------------------------------ Part B: transfer gate
    tp = load_json(R3 / "transfer_probe.json")
    ds, qw = tp["encoders"]["deepseek"], tp["encoders"]["qwen35"]
    lt = tp["baselines"]["length_tokens"]
    out["B_transfer"] = {
        "gate": tp["gate"], "shipped": bool(tp["gate"]["pass"]),
        "deepseek": {"layer": ds["chosen_layer"], "math_lopo_auroc": ds["math_lopo_auroc_by_layer"][str(ds["chosen_layer"])],
                     "T1_auroc": ds["T1_rows"]["auroc"], "T1_auroc_ci": ds["T1_rows"]["auroc_ci"], "T1_bal": ds["T1_rows"]["balanced_accuracy"],
                     "T2_acc": ds["T2_val_rows"]["accuracy"], "paired_vs_length": ds["paired_T1_probe_minus_length_tokens"],
                     "paired_vs_level1": ds["paired_T1_probe_minus_level1"]},
        "qwen35": {"layer": qw["chosen_layer"], "math_lopo_auroc": qw["math_lopo_auroc_by_layer"][str(qw["chosen_layer"])],
                   "T1_auroc": qw["T1_rows"]["auroc"], "T1_bal": qw["T1_rows"]["balanced_accuracy"], "T2_acc": qw["T2_val_rows"]["accuracy"]},
        "length_tokens": {"math_lopo_auroc": lt["math_lopo_auroc"], "T1_auroc": lt["T1_rows"]["auroc"], "T1_auroc_ci": lt["T1_rows"]["auroc_ci"],
                          "finding": "the length -> robust relation learned on MATH (longer = robust) reverses on the AIMO rows (AUROC < 0.5)"},
        "runtime_worker_estimate_30_problems_seconds": tp["runtime_estimate"]["worker_estimate_30_problems_seconds"]}

    # ------------------------------------------------------------------ Part C
    out["C_trace_features"] = {"shipped": False,
                               "reason": "pre-registered default: reconsidered only if Part B ships and leaves > 1500 s; Part B did not ship"}

    # ------------------------------------------------------------------ outcome + bundle
    out["decision"] = ("keep incumbent " + INCUMBENT + ": the 120-pool winner ties it on both pre-registered checks "
                       "(no strict improvement); the transfer-probe gate fails; no generation features") if not changed else (
                       "replace incumbent by " + sel["shipped"])
    out["bundle"] = {"rebuilt": changed, "aimo_main_sha256": sha(SUBMISSION / "aimo_main.zip"),
                     "aimo_small_sha256": sha(SUBMISSION / "aimo_small.zip"),
                     "aimo_main_bytes": (SUBMISSION / "aimo_main.zip").stat().st_size,
                     "aimo_small_bytes": (SUBMISSION / "aimo_small.zip").stat().st_size}
    out["A_length_proxy_check"] = length_proxy_check()
    out["C_mac_generation"] = mac_generation_summary()
    out["bundle"]["import_check"] = import_check()
    out["local_eval"] = local_eval_record()
    dump_json(out, R3 / "decision.json")
    print(json.dumps({"decision": out["decision"], "checks": checks, "deltas": [d_bal, d_val],
                      "nested_r3": [n3["balanced_accuracy"], n3["balanced_accuracy_ci"]], "nested_r2": [n2["balanced_accuracy"], n2["balanced_accuracy_ci"]],
                      "paired_r3_minus_r2": out["A_nested"]["paired_r3_minus_r2"], "nested_rows_differ": out["A_nested"]["n_rows_decisions_differ"],
                      "nested_fams_changed": out["A_nested"]["n_families_prediction_changed"],
                      "pw_vs_inc_train": pw_inc_train, "pw_vs_inc_val": pw_inc_val}, indent=1))


if __name__ == "__main__":
    main()
