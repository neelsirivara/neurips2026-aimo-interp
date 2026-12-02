"""Generate paper/results_macros.tex from the result JSON files.

Every number that appears in the report is a macro defined here.  Missing inputs
emit \\textbf{??} so that an unfinished pipeline is visible in the PDF.

Usage: python -I make_macros.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import json
import re

from common import PAPER, RESULTS, load_json

MISSING = r"\textbf{??}"
lines: list[str] = []


_D2W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def latex_name(s: str) -> str:
    s = "".join(_D2W.get(ch, ch) for ch in s)
    words = [w[:1].upper() + w[1:] for w in s.replace("_", " ").split()]
    return "".join(ch for ch in "".join(words) if ch.isalpha())


def m(name: str, value) -> None:
    name = "".join(ch for ch in name if ch.isalpha())
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def pct(x, nd=1):
    return MISSING if x is None else f"{100 * x:.{nd}f}"


def num(x, nd=3):
    return MISSING if x is None else f"{x:.{nd}f}"


def ci(v, key, nd=1):
    if v is None or f"{key}_ci" not in v:
        return MISSING
    lo, hi = v[f"{key}_ci"]
    return f"[{100 * lo:.{nd}f}, {100 * hi:.{nd}f}]"


def metrics(prefix: str, v: dict | None) -> None:
    for key, short in (("accuracy", "Acc"), ("balanced_accuracy", "Bal"), ("auroc", "Auc")):
        m(prefix + short, pct(v[key]) if v else MISSING)
        m(prefix + short + "CI", ci(v, key))
    m(prefix + "FracRobust", pct(v["frac_pred_robust"]) if v and "frac_pred_robust" in v else MISSING)


def safe_load(name):
    p = RESULTS / name
    return load_json(p) if p.exists() else None


# ---------------------------------------------------------------- evaluation-design shift (added 2026-10-30)
# Inputs (read only): results/data/unified.csv (public labels), results/deepdive_2026-10-26/intercepts_check.json
# (pre-registered C1 check), results/deepdive_2026-10-26/public_runs_2026-10-26.json (our two private-validation runs),
# analysis.json (nested estimate).  Descriptive counting and exact binomial arithmetic only; no model is fitted here.
TEST_N_RANGE = (30, 50)  # organisers' stated size of the final test set ("30-50 questions", getting-started issue #6)


def label_axes(source: str) -> dict | None:
    """How much of a public label set a problem-only or a model-only predictor could get right.

    problem_only: sum over problems of the majority label count (best constant per problem);
    model_only:   sum over configurations (model, effort) of the majority label count;
    mixed:        problems with >= 2 labelled rows whose labels differ between configurations."""
    import csv
    p = RESULTS / "data" / "unified.csv"
    if not p.exists():
        return None
    with p.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] == source and r["label"] in ("True", "False")]
    byp: dict = {}
    bym: dict = {}
    for r in rows:
        y = r["label"] == "True"
        byp.setdefault(r["pkey"], []).append(y)
        bym.setdefault((r["model_id"], r["effort"]), []).append(y)

    def best(groups):
        return sum(max(sum(v), len(v) - sum(v)) for v in groups.values())

    multi = [v for v in byp.values() if len(v) >= 2]
    n_pos = sum(r["label"] == "True" for r in rows)
    return {"rows": len(rows), "problems": len(byp), "configs": len(bym), "problem_only": best(byp), "model_only": best(bym),
            "majority": max(n_pos, len(rows) - n_pos), "multi": len(multi), "mixed": sum(0 < sum(v) < len(v) for v in multi),
            # singletons are trivially "right" for a problem-only predictor, so also report the multi-row problems alone
            "single": len(byp) - len(multi), "multi_rows": sum(len(v) for v in multi),
            "multi_problem_only": sum(max(sum(v), len(v) - sum(v)) for v in multi)}


def variance_split() -> dict | None:
    """Share of max_drop variance explained by problem means and by configuration means on train-main-v2 (all rows
    with a drop), raw (as in data/data_summary.json) and adjusted for the number of groups (adjusted R^2)."""
    import csv
    p = RESULTS / "data" / "unified.csv"
    if not p.exists():
        return None
    with p.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] == "train" and r["drop"] != ""]
    y = [float(r["drop"]) for r in rows]
    n = len(y)
    mu = sum(y) / n
    tot = sum((v - mu) ** 2 for v in y)
    out = {"n": n}
    for name, key in (("problem", lambda r: r["pkey"]), ("config", lambda r: (r["model_id"], r["effort"]))):
        groups: dict = {}
        for r, v in zip(rows, y):
            groups.setdefault(key(r), []).append(v)
        means = {k: sum(v) / len(v) for k, v in groups.items()}
        r2 = 1 - sum((v - means[key(r)]) ** 2 for r, v in zip(rows, y)) / tot
        k = len(groups)
        out[name] = {"groups": k, "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k)}
    return out


def _binom_cdf(k: int, n: int, p: float) -> float:
    from math import comb
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def design_shift_macros(an: dict | None) -> None:
    for src, P in (("train", "DSTrain"), ("val", "DSVal")):
        ax = label_axes(src)
        for key, short in (("rows", "Rows"), ("problems", "Problems"), ("configs", "Configs"), ("problem_only", "ProbOnly"),
                           ("model_only", "ModelOnly"), ("majority", "Majority"), ("multi", "Multi"), ("mixed", "Mixed")):
            m(P + short, ax[key] if ax else MISSING)
        for key, short in (("single", "Single"), ("multi_rows", "MultiRows"), ("multi_problem_only", "MultiProbOnly")):
            m(P + short, ax[key] if ax else MISSING)
        m(P + "ProbOnlyPct", pct(ax["problem_only"] / ax["rows"]) if ax else MISSING)
        m(P + "ModelOnlyPct", pct(ax["model_only"] / ax["rows"]) if ax else MISSING)
        m(P + "MajorityPct", pct(ax["majority"] / ax["rows"]) if ax else MISSING)
    ic = safe_load("deepdive_2026-10-26/intercepts_check.json")
    inc = c1 = None
    if ic:
        res = ic["results"]
        inc = res.get("L1c_tfidf4000_train+sf_C30")
        c1 = next((v for k, v in res.items() if k.startswith("DD_C1")), None)
    for P, v in (("DSInc", inc), ("DSCOne", c1)):
        for key, short in (("accuracy", "Acc"), ("balanced_accuracy", "Bal"), ("auroc", "Auc")):
            m(P + "Train" + short, pct(v[key]) if v else MISSING)
            m(P + "Train" + short + "CI", ci(v, key))
            m(P + "Val" + short, pct(v["val_oof"][key]) if v else MISSING)
            m(P + "Val" + short + "CI", ci(v["val_oof"] if v else None, key))
        m(P + "TrainFracRobust", pct(v["frac_pred_robust"]) if v else MISSING)
        m(P + "ValFracRobust", pct(v["val_oof"]["frac_pred_robust"]) if v else MISSING)
    if inc and c1:
        m("DSCOneDTrainBal", f"{100 * (c1['balanced_accuracy'] - inc['balanced_accuracy']):+.1f}")
        m("DSCOneDValAcc", f"{100 * (c1['val_oof']['accuracy'] - inc['val_oof']['accuracy']):+.1f}")
        m("DSCOneVerdict", "passes" if ic["rule"]["pass"] else "fails")
        m("DSCOneOffsetSD", num(c1.get("group_offset_sd_mean"), 2))
        sub = ic.get("val_competition_subset", {})
        si, sc = sub.get("L1c_tfidf4000_train+sf_C30"), next((v for k, v in sub.items() if k.startswith("DD_C1")), None)
        m("DSCompN", si["n"] if si else MISSING)
        m("DSCompIncCorrect", si["correct"] if si else MISSING)
        m("DSCompCOneCorrect", sc["correct"] if sc else MISSING)
    else:
        for k in ("DSCOneDTrainBal", "DSCOneDValAcc", "DSCOneVerdict", "DSCOneOffsetSD", "DSCompN", "DSCompIncCorrect", "DSCompCOneCorrect"):
            m(k, MISSING)
    # private-validation runs: predictions by configuration, and how the two scores fit chance vs the nested estimate
    runs = safe_load("deepdive_2026-10-26/public_runs_2026-10-26.json")
    nest = ((an or {}).get("nested_l1_r2") or {}).get("balanced_accuracy")
    m("DSNestedRefPct", pct(nest) if nest is not None else MISSING)
    for t, P in (("main", "DSMain"), ("small", "DSSmall")):
        r = (runs or {}).get(t)
        if not r:
            for k in ("N", "Correct", "PredRobust", "PLeNested", "DeepseekN", "DeepseekPredRobust"):
                m(P + k, MISSING)
            continue
        n, k_ok = r["summary"]["n"], r["summary"]["correct"]
        m(P + "N", n); m(P + "Correct", k_ok); m(P + "PredRobust", r["summary"]["pred_robust"])
        m(P + "PLeNested", f"{_binom_cdf(k_ok, n, nest):.2f}" if nest is not None else MISSING)
        ds_preds = r["summary"]["pred_by_config"].get("DeepSeek-R1-0528-Qwen3-8B", [])
        m(P + "DeepseekN", len(ds_preds)); m(P + "DeepseekPredRobust", sum(ds_preds))
        for cfg, preds in r["summary"]["pred_by_config"].items():
            m(P + "Pred" + latex_name(cfg.replace("-", " ").replace(".", " ").replace(":", " ")), f"{sum(preds)}/{len(preds)}")
    if runs:
        main_ds = {c["id"] for c in runs["main"]["cases"] if c["model"].startswith("deepseek-ai/")}
        small_ds = {c["id"] for c in runs["small"]["cases"] if c["model"].startswith("deepseek-ai/")}
        m("DSDeepseekDistinct", len(main_ds | small_ds))
    else:
        m("DSDeepseekDistinct", MISSING)
    vs = variance_split()
    m("VarAdjProblem", pct(vs["problem"]["adj_r2"]) if vs else MISSING)
    m("VarAdjConfig", pct(vs["config"]["adj_r2"]) if vs else MISSING)
    m("VarNRows", vs["n"] if vs else MISSING)
    m("VarNProblems", vs["problem"]["groups"] if vs else MISSING)
    m("VarNConfigs", vs["config"]["groups"] if vs else MISSING)
    # spread of a final score on the test set if the true accuracy were 50% (binomial SD, in points)
    lo_n, hi_n = TEST_N_RANGE
    m("DSTestNLo", lo_n); m("DSTestNHi", hi_n)
    m("DSTestSdAtNLo", f"{100 * (0.25 / lo_n) ** 0.5:.1f}"); m("DSTestSdAtNHi", f"{100 * (0.25 / hi_n) ** 0.5:.1f}")


def main() -> None:
    ds = safe_load("data/data_summary.json")
    base = safe_load("cv_baselines.json")
    an = safe_load("analysis.json")
    cv_all = safe_load("cv_all.json") or {}
    sel = safe_load("final_selection.json")
    ve = safe_load("val_sample_eval.json")
    nz = safe_load("noise_robustness.json")
    le_val = safe_load("local_eval_val_sample.json")
    le_train = safe_load("local_eval_train_cases.json")
    le_train_noenc = safe_load("local_eval_train_cases_noenc.json")
    bi = safe_load("bundle_info.json")
    enc_meta = safe_load("cache/hidden/encode_meta.json")

    # ---------------- data
    if ds:
        t = ds["train"]
        m("NTrainRows", t["rows"]); m("NTrainLabelled", t["labelled"]); m("NTrainRobust", t["robust"])
        m("NTrainNonRobust", t["nonrobust"]); m("NTrainUnlabelled", t["unlabelled"]); m("NTrainProblems", t["problems"])
        m("NTrainFamilies", t["families"]); m("NTrainConfigs", t["configs"]); m("TrainPrevalence", pct(t["prevalence_robust"]))
        m("NSfRows", ds["sf"]["rows"]); m("NSfLabelled", ds["sf"]["labelled_nonzero_base"]); m("NSfProblems", ds["sf"]["problems"])
        m("NSfConfigs", ds["sf"]["configs"]); m("NSfRobust", ds["sf"]["robust_nonzero_base"]); m("NSfNonRobust", ds["sf"]["nonrobust_nonzero_base"])
        m("NValRows", ds["val"]["rows"]); m("NValRobust", ds["val"]["robust"]); m("NValNonRobust", ds["val"]["nonrobust"])
        m("NValProblems", ds["val"]["problems"]); m("NValProblemsOverlap", ds["val"]["problems_overlapping_train"]); m("NValConfigs", ds["val"]["configs"])
        m("NMathRows", ds["math"]["rows"]); m("NMathRobust", ds["math"]["robust"]); m("NMathNonRobust", ds["math"]["nonrobust"])
        m("NUniqueProblems", ds["unique_problems"]); m("NUniqueAimoProblems", ds["unique_aimo_problems"])
        m("NTrainVariantSiblings", ds["train_problems_with_variant_siblings"])
        tv = ds["train_variance"]
        m("VarExplainedProblem", pct(tv["frac_explained_by_problem_mean"])); m("VarExplainedConfig", pct(tv["frac_explained_by_config_mean"]))
        wf = ds.get("within_family_pairs", {})
        m("FamilyPairs", wf.get("n_pairs", MISSING)); m("FamilyPairAbsDiff", num(wf.get("mean_abs_diff"), 2))
        m("RandomPairAbsDiff", num(wf.get("random_pair_mean_abs_diff"), 2))
        m("NTotalRows", ds["n_rows_total"])
    if enc_meta:
        m("EncLayers", enc_meta["n_layers_plus_embedding"] - 1); m("EncHidden", enc_meta["hidden_dim"])
        secs = list(enc_meta["per_problem_seconds"].values())
        m("EncMeanSeconds", num(sum(secs) / len(secs), 1)); m("EncTotalMinutes", num(sum(secs) / 60, 0)); m("EncNProblems", len(secs))
        m("TransformersVersion", enc_meta["transformers_version"]); m("TorchVersion", enc_meta["torch_version"].split("+")[0])

    # ---------------- baselines
    if base:
        metrics("AlwaysTrue", base["always_true"]); metrics("ConfigPrior", base["config_prior"])
        metrics("OracleDrop", base["oracle_other_configs_drop"]); metrics("OracleVote", base["oracle_other_configs_vote"])
        m("OracleRowsWithOthers", base["oracle_other_configs_drop"]["n_rows_with_other_configs"])
        m("NEvalRows", base["always_true"]["n"]); m("NEvalFamilies", base["always_true"]["n_families"])

    # ---------------- best per level + paired tests
    if an:
        b = an["best"]
        metrics("LOne", b["L1"]); m("LOneName", b["L1"]["name"].replace("_", "\\_"))
        metrics("LTwo", b["L2_hidden_only"]); m("LTwoName", b["L2_hidden_only"]["name"].replace("_", "\\_"))
        m("LTwoLayer", b["L2_hidden_only"]["spec"]["layer"]); m("LTwoPooling", b["L2_hidden_only"]["spec"]["pooling"])
        m("LTwoAux", "+".join(b["L2_hidden_only"]["spec"]["aux"]) or "none")
        metrics("HidAny", b["hidden_any"]); m("HidAnyName", b["hidden_any"]["name"].replace("_", "\\_"))
        m("HidAnyBlocks", "+".join(b["hidden_any"]["spec"]["blocks"]))
        if "L3_wb_only" in b:
            metrics("LThree", b["L3_wb_only"]); m("LThreeName", b["L3_wb_only"]["name"].replace("_", "\\_"))
        else:
            metrics("LThree", None); m("LThreeName", MISSING)
        for key, short in (("L2_hidden_only_minus_L1", "LTwoVsLOne"), ("hidden_any_minus_L1", "HidAnyVsLOne"),
                           ("L1_minus_always_true", "LOneVsAlways"), ("hidden_any_minus_always_true", "HidAnyVsAlways")):
            p = an["paired"].get(key)
            m(short + "DAcc", (f"{100 * p['delta_accuracy']:+.1f}") if p else MISSING)
            m(short + "DAccCI", (f"[{100 * p['delta_accuracy_ci'][0]:+.1f}, {100 * p['delta_accuracy_ci'][1]:+.1f}]") if p else MISSING)
            m(short + "DBal", (f"{100 * p['delta_balanced_accuracy']:+.1f}") if p else MISSING)
            m(short + "DBalCI", (f"[{100 * p['delta_balanced_accuracy_ci'][0]:+.1f}, {100 * p['delta_balanced_accuracy_ci'][1]:+.1f}]") if p else MISSING)
            m(short + "McNemarP", num(p["mcnemar_exact_p"], 2) if p else MISSING)
            m(short + "NAB", f"{p['mcnemar_a_right_b_wrong']}/{p['mcnemar_a_wrong_b_right']}" if p else MISSING)
        ls = an.get("layer_sweep_summary", {})
        for k, v in ls.items():
            tag = latex_name(k.replace("|", " ").replace("+", " "))
            m("Sweep" + tag + "MeanAuc", pct(v["mean_auroc"])); m("Sweep" + tag + "MaxAuc", pct(v["max_auroc"]))
            m("Sweep" + tag + "ArgmaxAucLayer", v["argmax_auroc_layer"]); m("Sweep" + tag + "MaxBal", pct(v["max_bal"]))
            m("Sweep" + tag + "ArgmaxBalLayer", v["argmax_bal_layer"]); m("Sweep" + tag + "NLayers", v["n_layers"])
            m("Sweep" + tag + "MeanBalX", pct(v["mean_bal"]))
        m("NSweepLayers", len({r["layer"] for r in an["layer_sweep"]}))
        if ls:
            m("SweepMeanBalMin", pct(min(v["mean_bal"] for v in ls.values()))); m("SweepMeanBalMax", pct(max(v["mean_bal"] for v in ls.values())))
            m("SweepMeanAucMin", pct(min(v["mean_auroc"] for v in ls.values()))); m("SweepMeanAucMax", pct(max(v["mean_auroc"] for v in ls.values())))
        m("NSpecs", an["n_specs"])
        ce = an["clamp_effect"]
        for k, short in (("L1", "LOne"), ("hidden_any", "HidAny")):
            m("Clamp" + short + "AccPlain", pct(ce[k]["accuracy_plain"])); m("Clamp" + short + "AccClamped", pct(ce[k]["accuracy_clamped"]))
            m("Clamp" + short + "Triggered", ce[k]["batches_triggered"]); m("Clamp" + short + "NBatches", ce[k]["n_batches"])
        ob = an["organizer_baselines_quoted"]
        m("OrgProbeAcc", pct(ob["linear_probe_last_token_acc"])); m("OrgUncAcc", pct(ob["uncertainty_based_acc"]))
        m("NHandFeatures", an["unique_hand_features"])
    # ablation table entries (every L1 spec and selected hidden ablations)
    for k, v in cv_all.items():
        tag = latex_name(re.sub(r"[^A-Za-z0-9]+", " ", k))
        metrics("Spec" + tag, v)

    nd = (an or {}).get("nested_diagnosis")
    if nd:
        m("NestedSameFolds", nd["folds_same_choice"]); m("NestedSameRows", nd["rows_same_choice"])
        m("NestedSameCorr", num(nd["score_corr_same"], 2)); m("NestedSameAgree", pct(nd["decision_agreement_same"], 0))
        m("NestedOtherFolds", nd["folds_other_choice"]); m("NestedOtherRows", nd["rows_other_choice"])
        m("NestedOtherAccNested", pct(nd["acc_nested_other"], 0)); m("NestedOtherAccSingle", pct(nd["acc_single_other"], 0))
        m("NestedAllOrNothing", nd["families_all_or_nothing"]); m("NestedMultiRowFamilies", nd["families_multi_row"])
    nested = safe_load("cv_nested_selection.json")
    if nested:
        metrics("Nested", nested)
        m("NestedNChosen", len(nested["chosen_counts"]))
        top = max(nested["chosen_counts"].items(), key=lambda kv: kv[1])
        m("NestedTopChoice", "most often " + chr(92) + "texttt{" + top[0].replace("_", chr(92) + "_") + "}, " + str(top[1]) + "$" + chr(92) + "times$")
        m("NestedNCandidates", nested["n_candidates"]); m("NestedInnerBestBalMean", pct(nested["inner_best_bal_mean"]))
        m("NestedPoolingLast", nested["chosen_pooling_counts"]["last"]); m("NestedPoolingMean", nested["chosen_pooling_counts"]["mean"])
        m("NestedAuxTrain", nested["chosen_aux_counts"]["train"]); m("NestedAuxAll", nested["chosen_aux_counts"]["train+sf+math"])
    else:
        metrics("Nested", None); m("NestedNChosen", MISSING); m("NestedTopChoice", MISSING)
    if sel and sel.get("l2_estimate_used_for_decision") is not None:
        m("LTwoDecisionEstimate", pct(sel["l2_estimate_used_for_decision"])); m("LTwoDecisionSource", sel["l2_estimate_source"].replace("_", " "))

    # ---------------- final selection, val-sample, noise, local eval, bundle
    if sel:
        m("ShipLTwoFirst", "yes" if sel["ship_l2_first"] else "no"); m("ChainLength", len(sel["chain"]))
        m("ClampLo", pct(sel["clamp"][0], 0) if sel["clamp"] else MISSING); m("ClampHi", pct(sel["clamp"][1], 0) if sel["clamp"] else MISSING)
        m("ClampMinBatch", sel["min_batch"])
        tot = sum(sel["artifact_bytes"].values())
        m("ArtifactKB", f"{tot / 1024:.0f}")
    if ve:
        for key, short in (("level1", "LOne"), ("level2", "LTwo")):
            v = ve.get(key)
            for variant in ("leaky", "clean"):
                vv = v[variant] if v else None
                m(f"Val{short}{variant.title()}Acc", pct(vv["accuracy"]) if vv else MISSING)
                m(f"Val{short}{variant.title()}AccCI", ci(vv, "accuracy") if vv else MISSING)
                m(f"Val{short}{variant.title()}Bal", pct(vv["balanced_accuracy"]) if vv else MISSING)
                m(f"Val{short}{variant.title()}Auc", pct(vv["auroc"]) if vv else MISSING)
                m(f"Val{short}{variant.title()}FracRobust", pct(vv["frac_pred_robust"]) if vv else MISSING)
            m(f"Val{short}CleanNTrain", v["clean"]["n_train_rows"] if v else MISSING)
        m("ValAlwaysTrueAcc", pct(ve["val_prior_always_true"])); m("ValAlwaysFalseAcc", pct(ve["val_prior_always_false"]))
        m("NValEvalRows", ve["n_val_rows"]); m("NValFamOverlap", ve["n_val_families_overlapping_train"])
    if nz:
        for key, short in (("level1", "LOne"), ("level2", "LTwo")):
            v = nz.get(key)
            for eps, tag in (("0.005", "Half"), ("0.01", "One"), ("0.02", "Two"), ("0.05", "Five")):
                m(f"Noise{short}Flip{tag}", pct(v[eps]["flip_rate_mean"]) if v and eps in v else MISSING)
            mq = (v or {}).get("margin_quantiles", {})
            m(f"Noise{short}MarginQFive", num(mq.get("0.05"), 2) if mq else MISSING)
            m(f"Noise{short}MarginMedian", num(mq.get("0.5"), 2) if mq else MISSING)
    if le_val:
        m("LocalValAcc", pct(le_val["scores"]["accuracy"])); m("LocalValCoverage", num(le_val["scores"]["coverage"], 1))
        m("LocalValInvalid", le_val["scores"]["invalid_predictions"]); m("LocalValDeterministic", "identical" if le_val["deterministic"] else MISSING)
        m("LocalValBal", pct(le_val["balanced_accuracy"])); m("LocalValWall", num(max(le_val["wall_seconds"]), 1))
        m("LocalValLevels", ",".join(str(x) for x in (le_val["levels_used"] or [])))
        m("LocalValFracRobust", pct(le_val["frac_pred_robust"]))
    le_l2 = safe_load("local_eval_val_sample_l2scratch.json")
    if le_l2:
        m("LocalValLtwoAcc", pct(le_l2["scores"]["accuracy"])); m("LocalValLtwoWall", num(max(le_l2["wall_seconds"]), 0))
        m("LocalValLtwoLevels", ",".join(str(x) for x in (le_l2["levels_used"] or []))); m("LocalValLtwoCoverage", num(le_l2["scores"]["coverage"], 1))
        m("LocalValLtwoInvalid", le_l2["scores"]["invalid_predictions"])
    if le_train:
        m("LocalTrainAcc", pct(le_train["scores"]["accuracy"])); m("LocalTrainCoverage", num(le_train["scores"]["coverage"], 1))
        m("LocalTrainInvalid", le_train["scores"]["invalid_predictions"]); m("LocalTrainDeterministic", "identical" if le_train["deterministic"] else MISSING)
        m("LocalTrainWall", num(max(le_train["wall_seconds"]), 1)); m("LocalTrainNCases", le_train["n_cases"])
        m("LocalTrainLevels", ",".join(str(x) for x in (le_train["levels_used"] or []))); m("LocalTrainClamped", le_train["clamped_batches"])
    if le_train_noenc:
        m("LocalTrainNoEncAcc", pct(le_train_noenc["scores"]["accuracy"])); m("LocalTrainNoEncWall", num(max(le_train_noenc["wall_seconds"]), 1))
        m("LocalTrainNoEncLevels", ",".join(str(x) for x in (le_train_noenc["levels_used"] or [])))
    if bi:
        m("BundleMainKB", f"{bi['main_zip']['bytes'] / 1024:.0f}"); m("BundleSmallKB", f"{bi['small_zip']['bytes'] / 1024:.0f}")
        m("BundleNFiles", bi["n_files"]); m("BundleShaMain", bi["main_zip"]["sha256"][:12])

    # ---------------- 2026-10-22 iteration: label variants, candidate pool, nested Level-1, decision rules
    if ds and "sf_label_variants" in ds:
        for col, tag in (("label", "Max"), ("label_core", "Core"), ("label_strict", "Strict"), ("label_mean", "Mean")):
            v = ds["sf_label_variants"][col]
            m(f"NSfRobust{tag}", v["robust"]); m(f"NSfNonRobust{tag}", v["nonrobust"]); m(f"NSfUnlab{tag}", v["unlabelled"])
    lv = (an or {}).get("label_variants", {})
    for lab in ("max", "core", "strict", "mean"):
        v = lv.get(lab)
        tag = "LabVar" + lab.title()
        metrics(tag, v)
        vo = (v or {}).get("val_oof")
        m(tag + "ValAcc", pct(vo["accuracy"]) if vo else MISSING); m(tag + "ValAccCI", ci(vo, "accuracy") if vo else MISSING)
        m(tag + "ValBal", pct(vo["balanced_accuracy"]) if vo else MISSING); m(tag + "ValAuc", pct(vo["auroc"]) if vo else MISSING)
        m(tag + "ValFracRobust", pct(vo["frac_pred_robust"]) if vo else MISSING)
    tt = lambda x: chr(92) + "texttt{" + str(x).replace("_", chr(92) + "_") + "}"
    plus = lambda x: f"{100 * x:+.1f}"
    pci = lambda v, k: f"[{100 * v[k + '_ci'][0]:+.1f}, {100 * v[k + '_ci'][1]:+.1f}]"

    def emit_pool(prefix: str, pool: dict | None) -> None:
        """Candidate-pool macros; ``Pool*`` = current (120, round 3), ``PoolRTwo*`` = the 75 of round 2."""
        if not pool:
            for k in ("N", "BalMin", "BalMax", "BalMedian", "ValAccMin", "ValAccMax", "ValAccMedian", "ValAucMedian", "NAboveIncumbent", "NValAboveAlwaysFalse", "NNew"):
                m(prefix + k, MISSING)
            return
        m(prefix + "N", pool["n"]); m(prefix + "BalMin", pct(pool["bal_min"])); m(prefix + "BalMax", pct(pool["bal_max"])); m(prefix + "BalMedian", pct(pool["bal_median"]))
        m(prefix + "ValAccMin", pct(pool["val_acc_min"])); m(prefix + "ValAccMax", pct(pool["val_acc_max"])); m(prefix + "ValAccMedian", pct(pool["val_acc_median"]))
        m(prefix + "ValAucMedian", pct(pool["val_auc_median"])); m(prefix + "NAboveIncumbent", pool["n_above_incumbent"] if pool["n_above_incumbent"] is not None else MISSING)
        m(prefix + "NValAboveAlwaysFalse", pool["n_val_acc_above_always_false"]); m(prefix + "NNew", pool.get("n_new_round3", 0))
        for grp, key in (("features", "Feat"), ("aux", "Aux"), ("C", "C")):
            for name, d in pool["by"].get(grp, {}).items():
                tag = latex_name(name.replace("+", " ").replace(":", " ").replace(".", "p"))
                m(f"{prefix}{key}{tag}BestBal", pct(d["best_bal"])); m(f"{prefix}{key}{tag}MeanBal", pct(d["mean_bal"])); m(f"{prefix}{key}{tag}MeanValAcc", pct(d["mean_val_acc"]))
                m(f"{prefix}{key}{tag}BestAuc", pct(d["best_auc"])); m(f"{prefix}{key}{tag}BestValAcc", pct(d["best_val_acc"]))

    def emit_nested_l1(prefix: str, nl: dict | None) -> None:
        if not nl:
            metrics(prefix, None)
            for k in ("NChosen", "NCandidates", "TopChoice", "TopChoiceCount", "InnerBestBalMean", "Optimism", "PoolBest", "PoolMedian", "FullPickChosenInFolds",
                      "FullPickName", "FeatureCounts", "LabelCounts", "CCounts", "SecondsTotal", "ChangedFolds", "LenFolds", "NNew", "ReproMaxDiff"):
                m(prefix + k, MISSING)
            return
        metrics(prefix, nl)
        m(prefix + "NChosen", nl["n_distinct_chosen"]); m(prefix + "NCandidates", nl["n_candidates"])
        top = max(nl["chosen_counts"].items(), key=lambda kv: kv[1])
        m(prefix + "TopChoice", tt(top[0])); m(prefix + "TopChoiceCount", top[1])
        m(prefix + "InnerBestBalMean", pct(nl["inner_best_bal_mean"]))
        m(prefix + "Optimism", plus(nl["optimism_best_minus_nested"]) if "optimism_best_minus_nested" in nl else MISSING)
        m(prefix + "PoolBest", pct(nl.get("pool_best_balanced_accuracy"))); m(prefix + "PoolMedian", pct(nl.get("pool_median_balanced_accuracy")))
        m(prefix + "FullPickChosenInFolds", nl.get("full_data_pick_chosen_in_folds", MISSING))
        m(prefix + "FullPickName", tt(nl["full_data_pick"]["name"]) if nl.get("full_data_pick") else MISSING)
        fc = nl.get("chosen_feature_counts", {}); lc = nl.get("chosen_label_counts", {}); cc = nl.get("chosen_c_counts", {})
        m(prefix + "FeatureCounts", ", ".join(f"{k} {v}" + chr(92) + "texttimes" for k, v in sorted(fc.items(), key=lambda kv: -kv[1])) or MISSING)
        m(prefix + "LabelCounts", ", ".join(f"{k} {v}" + chr(92) + "texttimes" for k, v in sorted(lc.items(), key=lambda kv: -kv[1])).replace("_", chr(92) + "_") or MISSING)
        m(prefix + "CCounts", ", ".join(f"$C={float(k):g}$ {v}" + chr(92) + "texttimes" for k, v in sorted(cc.items(), key=lambda kv: -kv[1])) or MISSING)
        secs = nl.get("seconds_total", nl.get("seconds_total_new_candidates"))
        m(prefix + "SecondsTotal", f"{secs / 60:.0f}" if secs is not None else MISSING)
        m(prefix + "ChangedFolds", nl.get("chosen_changed_vs_r2_folds", MISSING)); m(prefix + "LenFolds", nl.get("chosen_len_block_folds", MISSING))
        m(prefix + "NNew", nl.get("n_candidates_new", MISSING))
        rc = nl.get("reproduction_check")
        m(prefix + "ReproMaxDiff", f"{max(v['max_abs_diff'] for v in rc.values()):.1e}" if rc else MISSING)

    def emit_selection(prefix: str, ls1: dict | None) -> None:
        if not ls1:
            for k in ("IncumbentName", "PoolWinnerName", "ShippedName", "ShippedIsIncumbent", "IncBal", "PwBal", "IncValAcc", "PwValAcc", "SelDeltaBal", "SelDeltaValAcc",
                      "SelPairedDBal", "SelPairedDBalCI", "SelPairedDAcc", "SelPairedDAccCI", "SelPairedP", "SelPoolN", "PwIsIncumbent"):
                m(prefix + k, MISSING)
            return
        m(prefix + "IncumbentName", tt(ls1["incumbent"])); m(prefix + "PoolWinnerName", tt(ls1.get("pool_winner")) if ls1.get("pool_winner") else MISSING)
        m(prefix + "ShippedName", tt(ls1["shipped"])); m(prefix + "ShippedIsIncumbent", "yes" if ls1["shipped"] == ls1["incumbent"] else "no")
        m(prefix + "PwIsIncumbent", "yes" if ls1.get("pool_winner_is_incumbent") else "no"); m(prefix + "SelPoolN", ls1.get("n_pool", MISSING))
        m(prefix + "IncBal", pct(ls1.get("incumbent_bal"))); m(prefix + "PwBal", pct(ls1.get("pool_winner_bal")))
        m(prefix + "IncValAcc", pct(ls1.get("incumbent_val_acc"))); m(prefix + "PwValAcc", pct(ls1.get("pool_winner_val_acc")))
        m(prefix + "SelDeltaBal", plus(ls1["delta_bal"]) if "delta_bal" in ls1 else MISSING)
        m(prefix + "SelDeltaValAcc", plus(ls1["delta_val_acc"]) if "delta_val_acc" in ls1 else MISSING)
        pc1 = ls1.get("paired_pool_winner_minus_incumbent")
        m(prefix + "SelPairedDBal", plus(pc1["delta_balanced_accuracy"]) if pc1 else MISSING)
        m(prefix + "SelPairedDBalCI", pci(pc1, "delta_balanced_accuracy") if pc1 else MISSING)
        m(prefix + "SelPairedDAcc", plus(pc1["delta_accuracy"]) if pc1 else MISSING)
        m(prefix + "SelPairedDAccCI", pci(pc1, "delta_accuracy") if pc1 else MISSING)
        m(prefix + "SelPairedP", num(pc1["mcnemar_exact_p"], 2) if pc1 else MISSING)

    emit_pool("Pool", (an or {}).get("pool"))
    emit_pool("PoolRTwo", (an or {}).get("pool_r2"))
    emit_nested_l1("NestedLOne", (an or {}).get("nested_l1"))
    emit_nested_l1("NestedLOneRTwo", (an or {}).get("nested_l1_r2"))
    emit_selection("LOne", (an or {}).get("l1_selection"))
    emit_selection("LOneRTwo", (an or {}).get("l1_selection_r2"))

    # ---------------- round 3 (2026-10-23): explicit length block, true-token diagnostic, MATH->AIMO transfer probe
    b3 = (an or {}).get("best", {})
    for key, short in (("L1_len_only", "LOneLenOnly"), ("L1_len_tfidf", "LOneLenTfidf"), ("L1_r2_shipped", "LOneIncRThree")):
        v = b3.get(key)
        metrics(short, v); m(short + "Name", tt(v["name"]) if v else MISSING)
        vo = (v or {}).get("val_oof")
        m(short + "ValAcc", pct(vo["accuracy"]) if vo else MISSING); m(short + "ValAccCI", ci(vo, "accuracy") if vo else MISSING)
        m(short + "ValBal", pct(vo["balanced_accuracy"]) if vo else MISSING); m(short + "ValAuc", pct(vo["auroc"]) if vo else MISSING)
        m(short + "ValFracRobust", pct(vo["frac_pred_robust"]) if vo else MISSING)
    lv2 = (an or {}).get("length_vs_r2_shipped") or {}
    for key, short in (("L1_len_only", "LenOnlyVsRTwo"), ("L1_len_tfidf", "LenTfidfVsRTwo")):
        p = lv2.get(key)
        m(short + "DBal", plus(p["delta_balanced_accuracy"]) if p else MISSING); m(short + "DBalCI", pci(p, "delta_balanced_accuracy") if p else MISSING)
        m(short + "DAcc", plus(p["delta_accuracy"]) if p else MISSING); m(short + "DAccCI", pci(p, "delta_accuracy") if p else MISSING)
        m(short + "P", num(p["mcnemar_exact_p"], 2) if p else MISSING); m(short + "NAB", f"{p['mcnemar_a_right_b_wrong']}/{p['mcnemar_a_wrong_b_right']}" if p else MISSING)
    ld = (an or {}).get("length_diag")
    if ld:
        m("LenDiagNPairs", ld["n_pairs"]); m("LenDiagMeanDBal", plus(ld["mean_delta_bal_tok_minus_proxy"])); m("LenDiagMaxAbsDBal", pct(ld["max_abs_delta_bal"]))
        m("LenDiagMeanDAuc", plus(ld["mean_delta_auc_tok_minus_proxy"])); m("LenDiagMaxAbsDAuc", pct(ld["max_abs_delta_auc"]))
        m("LenDiagBestBalTok", pct(ld["best_bal_tok"])); m("LenDiagBestBalProxy", pct(ld["best_bal_proxy"]))
        m("LenDiagBestAucTok", pct(ld["best_auc_tok"])); m("LenDiagBestAucProxy", pct(ld["best_auc_proxy"]))
    else:
        for k in ("LenDiagNPairs", "LenDiagMeanDBal", "LenDiagMaxAbsDBal", "LenDiagMeanDAuc", "LenDiagMaxAbsDAuc", "LenDiagBestBalTok", "LenDiagBestBalProxy", "LenDiagBestAucTok", "LenDiagBestAucProxy"):
            m(k, MISSING)
    tp = (an or {}).get("transfer_probe") or safe_load("round3/transfer_probe.json")
    tests = (("T1_rows", "TOne"), ("T1b_rows_lofo_offsets", "TOneB"), ("T1c_problems", "TOneC"), ("T1d_deepseek_rows", "TOneD"), ("T2_val_rows", "TTwo"), ("T3_sf_rows", "TThree"))
    if tp:
        m("TpNMath", tp["n_math"]); m("TpNMathRobust", tp["n_math_robust"]); m("TpNTOneRows", tp["n_T1_rows"]); m("TpNTTwoRows", tp["n_T2_rows"]); m("TpNTThreeRows", tp["n_T3_rows"])
        for enc, short in (("deepseek", "Ds"), ("qwen35", "Qw")):
            e = tp["encoders"][enc]
            m(f"Tp{short}Layer", e["chosen_layer"]); m(f"Tp{short}PcaK", e["pca_k"]); m(f"Tp{short}Hidden", e["hidden_size"])
            m(f"Tp{short}MathLopoAuc", pct(e["math_lopo_auroc_by_layer"][str(e["chosen_layer"])]))
            m(f"Tp{short}MathHiddenPlusLenAuc", pct(e["math_lopo_auroc_hidden_plus_length"]))
            m(f"Tp{short}SpearmanLenAimo", num(e["spearman_probe_vs_log_tokens_aimo"], 2)); m(f"Tp{short}SpearmanLenAll", num(e["spearman_probe_vs_log_tokens_all178"], 2))
            for key, tshort in tests:
                metrics(f"Tp{short}{tshort}", e[key])
            for key, dshort in (("paired_T1_probe_minus_length_tokens", "VsLen"), ("paired_T1_probe_minus_level1", "VsLOne")):
                p = e[key]
                m(f"Tp{short}DAuc{dshort}", plus(p["delta_auroc"])); m(f"Tp{short}DAuc{dshort}CI", pci(p, "delta_auroc"))
                m(f"Tp{short}DBal{dshort}", plus(p["delta_balanced_accuracy"])); m(f"Tp{short}DBal{dshort}CI", pci(p, "delta_balanced_accuracy"))
            sens = e["sensitivity_by_layer"]
            cand = [str(L) for L in e["candidate_layers"]]
            m(f"Tp{short}SensTOneAucMin", pct(min(v["T1_auroc"] for v in sens.values()))); m(f"Tp{short}SensTOneAucMax", pct(max(v["T1_auroc"] for v in sens.values())))
            m(f"Tp{short}SensTTwoAucMin", pct(min(v["T2_auroc"] for v in sens.values()))); m(f"Tp{short}SensTTwoAucMax", pct(max(v["T2_auroc"] for v in sens.values())))
            m(f"Tp{short}SensMathAucMin", pct(min(sens[L]["math_lopo_auroc"] for L in cand))); m(f"Tp{short}SensMathAucMax", pct(max(sens[L]["math_lopo_auroc"] for L in cand)))
            m(f"Tp{short}SensNLayers", len(sens)); m(f"Tp{short}CandLayers", ", ".join(cand))
            best_t1 = max(sens.items(), key=lambda kv: kv[1]["T1_auroc"])
            m(f"Tp{short}SensBestTOneLayer", best_t1[0]); m(f"Tp{short}SensBestTOneAuc", pct(best_t1[1]["T1_auroc"]))
        for key, short in (("length_tokens", "TpLenTok"), ("length_proxy", "TpLenProxy"), ("length_block3", "TpLenBlock")):
            bsl = tp["baselines"][key]
            m(short + "MathLopoAuc", pct(bsl["math_lopo_auroc"]))
            for tkey, tshort in tests:
                metrics(f"{short}{tshort}", bsl[tkey])
        l1b = next(v for k, v in tp["baselines"].items() if k.startswith("level1_"))
        m("TpLOneName", tt(next(k for k in tp["baselines"] if k.startswith("level1_"))[len("level1_"):]))
        metrics("TpLOneTOne", l1b["T1_rows"]); metrics("TpLOneTTwo", l1b["T2_val_rows"])
        g = tp["gate"]
        m("TpGatePass", "yes" if g["pass"] else "no"); m("TpGateI", "yes" if g["i_probe_auroc_gt_level1"] else "no")
        m("TpGateII", "yes" if g["ii_probe_auroc_gt_length_ci_excludes_zero"] else "no"); m("TpGateIII", "yes" if g["iii_val_acc_not_below_level1"] else "no")
        rt = tp["runtime_estimate"]
        m("TpMacForwardMedian", num(rt["mac_forward_seconds_median"], 2)); m("TpMacForwardPNinety", num(rt["mac_forward_seconds_p90"], 2))
        m("TpMacForwardN", rt["n_forward"]); m("TpWorkerEstimate", num(rt["worker_estimate_30_problems_seconds"], 0)); m("TpMacLoadSeconds", num(rt["mac_load_seconds_reported"], 1))
        m("TpSecondsTotal", num(tp["seconds_total"] / 60, 0))
    # round of the last pool comparison and whether the transferred probe ships (from the round-3 records, so that
    # the bundle does not have to be retrained just to refresh final_selection.json)
    m("LOneRound", ((an or {}).get("l1_selection") or {}).get("round", MISSING))
    m("ProbeShipped", ("yes" if tp["gate"]["pass"] else "no") if tp else MISSING)

    # ---------------- round 3 decision record (results/round3/decision.json)
    r3 = safe_load("round3/decision.json")
    if r3:
        A = r3["A_ship_rule"]
        m("RThreeChanged", "yes" if A["changed"] else "no"); m("RThreeBundleRebuilt", "yes" if r3["bundle"]["rebuilt"] else "no")
        m("RThreeCheckStrict", "yes" if A["checks"]["strictly_better_on_at_least_one"] else "no")
        tr, va = A["pool_winner_vs_incumbent_train"], A["pool_winner_vs_incumbent_val"]
        m("RThreePwDecDiffer", tr["n_decisions_differ"]); m("RThreePwNRows", tr["n_rows"]); m("RThreePwSpearman", num(tr["spearman_scores"], 2))
        m("RThreePwValDecDiffer", va["n_decisions_differ"]); m("RThreePwValNRows", va["n_rows"]); m("RThreePwValDAuc", plus(va["delta_auroc"]))
        m("RThreePwDAuc", plus(tr["paired_auroc"]["delta_auroc"])); m("RThreePwDAucCI", pci(tr["paired_auroc"], "delta_auroc"))
        m("RThreePwNAB", f"{tr['paired']['mcnemar_a_right_b_wrong']}/{tr['paired']['mcnemar_a_wrong_b_right']}")
        pn = r3["A_nested"]["paired_r3_minus_r2"]
        m("RThreeNestedDBal", plus(pn["delta_balanced_accuracy"])); m("RThreeNestedDBalCI", pci(pn, "delta_balanced_accuracy"))
        m("RThreeNestedDAcc", plus(pn["delta_accuracy"])); m("RThreeNestedDAccCI", pci(pn, "delta_accuracy"))
        m("RThreeNestedDAuc", plus(pn["delta_auroc"])); m("RThreeNestedDAucCI", pci(pn, "delta_auroc"))
        m("RThreeNestedP", num(pn["mcnemar_exact_p"], 2)); m("RThreeNestedNAB", f"{pn['mcnemar_a_right_b_wrong']}/{pn['mcnemar_a_wrong_b_right']}")
        m("RThreeNestedRowsDiffer", r3["A_nested"]["n_rows_decisions_differ"]); m("RThreeNestedFamsChanged", r3["A_nested"]["n_families_prediction_changed"])
        m("RThreeRuleIdentical", "yes" if r3["A_decision_rule"]["identical_to_round2_file"] else "no")
        lp = r3.get("A_length_proxy_check", {})
        for key, short in (("deepseek", "Ds"), ("qwen35", "Qw")):
            v = lp.get(key)
            m(f"LenProxy{short}PearsonLog", num(v["pearson_log"], 3) if v else MISSING); m(f"LenProxy{short}PearsonRaw", num(v["pearson_raw"], 3) if v else MISSING)
            m(f"LenProxy{short}ResidSd", num(v["residual_sd_tokens"], 1) if v else MISSING); m(f"LenProxy{short}N", v["n"] if v else MISSING)
        mg = r3.get("C_mac_generation", {})
        m("MacGenTokensM", f"{mg['generated_tokens_total'] / 1e6:.1f}" if mg else MISSING)
        m("MacFailedProblems", mg.get("failed_problems_total", MISSING))
        for key, short in (("deepseek", "Ds"), ("qwen35", "Qw"), ("skywork", "Sk"), ("olmo", "Ol")):
            v = mg.get("per_model", {}).get(key)
            m(f"Mac{short}AimoHitCap", v["aimo_hit_cap"] if v else MISSING); m(f"Mac{short}NAimo", v["n_aimo"] if v else MISSING)
        mnt = next((v["max_new_tokens"] for v in mg.get("per_model", {}).values() if v.get("max_new_tokens")), None)
        m("MacMaxNewTokens", f"{mnt:,}".replace(",", "{,}") if mnt else MISSING)
        le3 = r3.get("local_eval", {})
        for tag, short in (("r3_val_sample", "Val"), ("r3_train_cases", "Train"), ("r3_val_sample_small", "ValSmall")):
            v = le3.get(tag)
            m(f"RThreeLocal{short}Acc", pct(v["scores"]["accuracy"]) if v else MISSING)
            m(f"RThreeLocal{short}Coverage", num(v["scores"]["coverage"], 1) if v else MISSING)
            m(f"RThreeLocal{short}Invalid", v["scores"]["invalid_predictions"] if v else MISSING)
            m(f"RThreeLocal{short}Identical", ("yes" if v["predictions_identical_to_round2"] else "no") if v else MISSING)
        m("RThreeLocalDeterministic", "identical" if all((le3.get(t) or {}).get("deterministic") for t in ("r3_val_sample", "r3_train_cases")) else MISSING)
        m("RThreeBundleShaMain", r3["bundle"]["aimo_main_sha256"][:12])
    else:
        for k in ("RThreeChanged", "RThreePwDecDiffer", "RThreeNestedDBal", "RThreeNestedDBalCI", "MacGenTokensM", "RThreeLocalValAcc", "LenProxyDsPearsonLog"):
            m(k, MISSING)

    # ---------------- round 4 (2026-10-23..25): perturbation consistency under budget forcing (results/round4/)
    # Closed E1-only on 2026-10-25: E2 / runtime-projection / panel macros are emitted ONLY when their inputs exist
    # (no ?? placeholders); the paper text references only macros that have values.
    r4 = safe_load("round4/r4_eval.json")
    r4d = safe_load("round4/decision.json")
    r4rt = safe_load("round4/runtime.json")
    r4ld = safe_load("round4/r4_e1_length_diag.json")
    arm_tag = {"length": "Len", "text_in_domain": "Text", "text_shipped": "Text", "S1_c512_agree": "SOne",
               "S1_c0_agree": "SOneZero", "S1_c128_agree": "SOneMid", "CONS": "Cons", "CONS0": "ConsZero",
               "COMBINED": "Comb", "CONS_MATH_zero_shot": "ConsMath"}
    pair_tag = {"CONS_minus_length": "ConsMinusLen", "CONS_minus_text": "ConsMinusText", "COMBINED_minus_text": "CombMinusText",
                "CONS0_minus_length": "ConsZeroMinusLen", "CONS_MATH_minus_text": "ConsMathMinusText"}

    def emit_paired(prefix: str, v: dict) -> None:
        for key, short in (("delta_auroc", "DAuc"), ("delta_balanced_accuracy", "DBal"), ("delta_accuracy", "DAcc")):
            m(prefix + short, plus(v[key]))
            m(prefix + short + "CI", pci(v, key))
        m(prefix + "P", num(v["mcnemar_exact_p"], 2))
        m(prefix + "NAB", f"{v['mcnemar_a_right_b_wrong']}/{v['mcnemar_a_wrong_b_right']}")

    arms_of = {"E1_math_deepseek": ("length", "text_in_domain", "S1_c512_agree", "S1_c0_agree", "S1_c128_agree", "CONS", "CONS0", "COMBINED"),
               "E2_aimo_small": ("text_shipped", "S1_c512_agree", "S1_c0_agree", "S1_c128_agree", "CONS", "CONS0", "COMBINED", "CONS_MATH_zero_shot")}
    pairs_of = {"E1_math_deepseek": ("CONS_minus_length", "CONS_minus_text", "COMBINED_minus_text", "CONS0_minus_length"),
                "E2_aimo_small": ("COMBINED_minus_text", "CONS_minus_text", "CONS_MATH_minus_text")}
    tert_name = {"0": "Short", "1": "Mid", "2": "Long"}
    for ekey, eprefix in (("E1_math_deepseek", "RFourEOne"), ("E2_aimo_small", "RFourETwo")):
        e = (r4 or {}).get(ekey)
        if not e:
            continue
        for arm in arms_of[ekey]:
            if arm in e["arms"]:
                metrics(eprefix + arm_tag[arm], e["arms"][arm])
        for pk in pairs_of[ekey]:
            if pk in e["paired"]:
                emit_paired(eprefix + pair_tag[pk], e["paired"][pk])
        m(eprefix + "N", e["n"]); m(eprefix + "NRobust", e["n_robust"])
        ld = e.get("length_diagnostic_descriptive")
        if ld is None and ekey == "E1_math_deepseek" and r4ld:
            ld = r4ld["length_diagnostic_descriptive"]      # laptop recomputation (r4_length_diag.py) from the same raw records
        if ld:
            m(eprefix + "LenLogCharsAuc", pct(ld["auroc_length_logchars"]))
            for fk in ("c0_agree", "c512_agree", "c512_lp_orig", "c512_dlp", "c0_lp_orig"):
                tag = latex_name(fk.replace("_", " "))
                m(eprefix + "Sp" + tag, num(ld[f"spearman_{fk}_loglen"], 2))
                tert = ld.get(f"tertiles_{fk}", {})
                aucs = [tert[k]["auroc"] for k in sorted(tert)]
                m(eprefix + "Tert" + tag, ", ".join(f"{100 * a:.0f}" for a in aucs))
                m(eprefix + "TertN" + tag, len(aucs))
            for k, v in ld.get("tertiles_c512_agree", {}).items():
                tn = tert_name.get(k, k)
                m(eprefix + "Tert" + tn + "N", v["n"]); m(eprefix + "Tert" + tn + "NRobust", v["n_robust"])
                m(eprefix + "Tert" + tn + "AucAgree", pct(v["auroc"], 0))
        sf = e.get("single_feature_auroc_descriptive", {})
        for fk in ("c0_agree", "c128_agree", "c512_agree", "c512_maj_share", "c512_lp_orig", "c512_dlp", "c0_lp_orig",
                   "c512_ent0_orig", "c512_pair_agree", "c512_finished", "c0_dlp", "c128_dlp", "c128_lp_orig", "c512_p0_orig", "c0_ent0_orig"):
            if fk in sf:
                m(eprefix + "Feat" + latex_name(fk.replace("_", " ")), pct(sf[fk]))
        if "seconds" in e:
            m(eprefix + "Seconds", f"{e['seconds']:.0f}")
    if r4ld:
        m("RFourLdCheckSf", num(r4ld["check_single_feature_auroc_vs_mac"]["max_abs_diff"], 3))
        m("RFourLdCheckOof", num(r4ld["check_oof_auroc_vs_mac"]["max_abs_diff"], 3))
        m("RFourLdCheckNFeat", r4ld["check_single_feature_auroc_vs_mac"]["n_features"])
    e2 = (r4 or {}).get("E2_aimo_small")
    if e2:
        m("RFourETwoNFam", e2["n_families"])
        for mid, short in (("Qwen/Qwen3.5-4B", "Qw"), ("Skywork/Skywork-OR1-Math-7B", "Sk"), ("allenai/Olmo-3-7B-Think", "Ol"),
                           ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "Ds")):
            m("RFourETwoRows" + short, e2["rows_per_model"].get(mid, 0))
        r80 = e2["rows80"]
        metrics("RFourEightyText", r80["text_shipped"]); metrics("RFourEightyComb", r80["COMBINED_small_text_gptoss"])
        emit_paired("RFourEightyCombMinusText", r80["paired"])
        m("RFourETwoTextRecomputeDiff", num(e2["max_abs_text_recompute_diff"], 3))
        for mid, short in (("Qwen/Qwen3.5-4B", "Qw"), ("Skywork/Skywork-OR1-Math-7B", "Sk"), ("allenai/Olmo-3-7B-Think", "Ol"),
                           ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "Ds")):
            pmv = e2.get("per_model_descriptive", {}).get(mid)
            if pmv:
                m("RFourETwoPm" + short + "N", pmv["n"])
                for k, t in (("auroc_text", "Text"), ("auroc_COMBINED", "Comb"), ("auroc_CONS", "Cons"), ("auroc_S1", "SOne")):
                    m("RFourETwoPm" + short + t + "Auc", pct(pmv[k], 0))
    # E2 post-hoc descriptive follow-ups (round4/r4_e2_posthoc.py; not pre-registered)
    ph = safe_load("round4/r4_e2_posthoc.json")
    if ph:
        cm = ph["cons_math_fit"]
        m("RFourPhMathCoefAllNeg", "yes" if all(v < 0 for v in cm["standardised_coef"].values()) else "no")
        m("RFourPhMathCoefMax", num(max(cm["standardised_coef"].values()), 2))
        m("RFourPhMathCoefMin", num(min(cm["standardised_coef"].values()), 2))
        ad = ph["e2_agree_vs_drop"]
        m("RFourPhAgreeDropSp", num(ad["spearman_c512_agree_max_drop"], 2)); m("RFourPhAgreeDropP", num(ad["spearman_p"], 2))
        m("RFourPhMeanAgreeRobust", num(ad["mean_c512_agree_robust"], 2)); m("RFourPhMeanAgreeNonrobust", num(ad["mean_c512_agree_nonrobust"], 2))
        m("RFourPhModelsBelowHalf", ph["e2_per_model_below_half"]); m("RFourPhNModels", ph["e2_n_models"])
        pa = [v["auroc_c512_agree"] for v in ph["e2_per_model_c512_agree"].values()]
        m("RFourPhModelAgreeMin", pct(min(pa), 0)); m("RFourPhModelAgreeMax", pct(max(pa), 0))
    mfd = safe_load("round4/math_family_drops.json")
    if mfd:
        m("RFourMathN", mfd["n_problems"]); m("RFourMathNNonrobust", mfd["n_nonrobust"]); m("RFourMathDomainOnly", mfd["nonrobust_only_domain_ge_025"])
        for fam, v in mfd["nonrobust_with_family_drop_ge_025"].items():
            m("RFourMathGe" + latex_name(fam), v)
        for fam, v in mfd["argmax_family_among_nonrobust"].items():
            m("RFourMathArgmax" + latex_name(fam), v)
        bt = mfd["by_length_tertile"]
        m("RFourMathShortNonrobust", bt["0"]["n_nonrobust"]); m("RFourMathShortN", bt["0"]["n"])
        m("RFourMathShortDomainDrop", pct(bt["0"]["mean_drop_by_family"]["domain"], 0))
        m("RFourMathLongDistractDrop", pct(bt["2"]["mean_drop_by_family"]["distract"], 0))
        m("RFourMathLongDomainDrop", pct(bt["2"]["mean_drop_by_family"]["domain"], 0))
        m("RFourMathBaseAccOne", pct(mfd["base_accuracy_frac_1"], 0))
        m("RFourMathMaxSmallDrop", pct(max(max(bt[k]["mean_drop_by_family"][f] for f in ("rename", "rephrase", "typos")) for k in bt), 0))
    sfd = safe_load("round4/sf_family_drops.json")
    if sfd:
        m("RFourSfNPairs", sfd["n_pairs"]); m("RFourSfNNonrobust", sfd["n_core_nonrobust"]); m("RFourSfDomainOnly", sfd["nonrobust_only_domain_ge_025"])
        for fam, v in sfd["nonrobust_with_family_drop_ge_025"].items():
            m("RFourSfGe" + latex_name(fam), v)
    ps = (r4 or {}).get("perturbation_stats") or {}
    for src, short in (("math", "Math"), ("train", "Aimo")):
        v = ps.get(src)
        if not v:
            continue
        for fam in ("rename", "distract_pre", "distract_mid", "typos", "rephrase", "format"):
            m("RFourNoop" + latex_name(fam.replace("_", " ")) + short, pct(v["noop_frac"][fam], 0))
        m("RFourRenameVar" + short, pct(v["rename_variable_frac"], 0))
        m("RFourNProblems" + short, v["n_problems"])
    pg = (r4 or {}).get("panel_gptoss_diagnostic") or {}
    if "auroc_panel_c512_agree" in pg:
        m("RFourPanelN", pg["n"]); m("RFourPanelAuc", pct(pg["auroc_panel_c512_agree"])); m("RFourPanelAucZero", pct(pg["auroc_panel_c0_agree"]))
    if r4d:
        m("RFourShip", "yes" if r4d["ship"] else "no")
        m("RFourETwoEvaluated", "yes" if r4d.get("e2_evaluated", "E2_summary" in r4d) else "no")
        if r4d.get("branch_1_ci_excludes_zero") is not None:
            m("RFourShipBranchOne", "yes" if r4d["branch_1_ci_excludes_zero"] else "no")
        b = r4d["bundle"]
        m("RFourBundleRebuilt", "yes" if b["rebuilt"] else "no")
        m("RFourBundleUnchanged", "yes" if b.get("unchanged_vs_bundle_info") else "no")
        m("RFourBundleShaMain", b["aimo_main_sha256"][:12]); m("RFourBundleShaSmall", b["aimo_small_sha256"][:12])
        m("RFourDecided", r4d.get("decided", MISSING))
        for k, v in r4d.get("counts", {}).items():
            if v is not None:
                m("RFourCount" + latex_name(k.replace("_", " ")), v)
        obs = r4d.get("e2_last_observed_generation") or {}
        if obs:
            done = [k for k, v in obs.items() if v["records"] >= v["problems"]]
            part = [v for v in obs.values() if v["records"] < v["problems"]]
            m("RFourETwoObsNDone", len(done)); m("RFourETwoObsNModels", len(obs))
            if part:
                m("RFourETwoObsPartRecords", part[0]["records"]); m("RFourETwoObsPartProblems", part[0]["problems"])
        pr = r4d.get("e2_prereg_rows") or {}
        if pr:
            m("RFourETwoPreregRows", pr["labelled_rows"]); m("RFourETwoPreregPairs", pr["pairs"])
        gen = r4d.get("e2_generation_final") or {}
        for mid, short in (("Qwen/Qwen3.5-4B", "Qw"), ("Skywork/Skywork-OR1-Math-7B", "Sk"), ("allenai/Olmo-3-7B-Think", "Ol"),
                           ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "Ds")):
            v = gen.get(mid)
            if v:
                m("RFourETwoGen" + short + "Records", v["records"]); m("RFourETwoGen" + short + "Problems", v["problems"])
                m("RFourETwoGen" + short + "Labelled", v["labelled_rows"]); m("RFourETwoGen" + short + "LabelledFeat", v["labelled_rows_with_features"])
        if "e2_missing_labelled_rows" in r4d:
            m("RFourETwoNMissing", len(r4d["e2_missing_labelled_rows"]))
        if "e2_rows_evaluated" in r4d:
            m("RFourETwoRowsEvaluated", r4d["e2_rows_evaluated"])
        rc = r4d.get("E1_reproduction_check") or {}
        if "identical_to_r4_eval_e1_excluding_seconds" in rc:
            m("RFourEOneReproIdentical", "yes" if rc["identical_to_r4_eval_e1_excluding_seconds"] else "no")
        if "length_diag_max_abs_diff_vs_laptop" in rc:
            m("RFourEOneReproLdDiff", num(rc["length_diag_max_abs_diff_vs_laptop"], 3))
    if r4rt:
        for k, v in r4rt["macros"].items():
            m("RFourRt" + latex_name(k.replace("_", " ")), v)
        asm = r4rt.get("assumptions") or {}
        if asm:
            m("RFourRtSpeedPess", f"{asm['speedups_over_mac']['pessimistic']:.0f}"); m("RFourRtSpeedBw", f"{asm['speedups_over_mac']['bandwidth']:.0f}")
            m("RFourRtNTest", asm["n_test_problems_per_model"]); m("RFourRtBudgetS", f"{asm['budget_s']:,.0f}".replace(",", "{,}"))
        for k, v in r4rt.get("per_model_set", {}).items():
            m("RFourRt" + latex_name(k.replace("_", " ")) + "BatchSeqs", v["gen_batch_seqs"])
            m("RFourRt" + latex_name(k.replace("_", " ")) + "NProblems", v["n_problems"])
    for tag, short in (("mock", "Mock"), ("nocuda", "NoCuda")):
        ct = safe_load(f"round4/contract_tests/local_eval_r4_{tag}_contract.json")
        if ct:
            m(f"RFourContract{short}Coverage", num(ct["scores"]["coverage"], 1))
            m(f"RFourContract{short}Invalid", ct["scores"]["invalid_predictions"])
            if short == "Mock":
                m("RFourContractNCases", ct["n_cases"])

    # ---------------- Mac generation-feature evaluation (experiments/mac_features, DeepSeek-R1-0528-Qwen3-8B on MATH)
    MACDIR = RESULTS.parent / "mac_features"
    mcv = load_json(MACDIR / "cv_results.json") if (MACDIR / "cv_results.json").exists() else None
    mcv6 = load_json(MACDIR / "cv_results_0601.json") if (MACDIR / "cv_results_0601.json").exists() else None
    mlc = load_json(MACDIR / "length_control.json") if (MACDIR / "length_control.json").exists() else None

    def mac_metrics(prefix: str, v: dict | None) -> None:
        for key, short in (("acc", "Acc"), ("bal_acc", "Bal"), ("auroc", "Auc")):
            m(prefix + short, pct(v[key]) if v and key in v else MISSING)
            m(prefix + short + "CI", (f"[{100 * v[key + '_ci'][0]:.1f}, {100 * v[key + '_ci'][1]:.1f}]") if v and key + "_ci" in v else MISSING)

    ds_key = "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B"
    gm = (mcv or {}).get("models", {}).get(ds_key, {}).get("generation_math") if mcv else None
    for key, short in (("lr_org14", "MacOrgLr"), ("rf_org14", "MacOrgRf"), ("lr_extras", "MacExtras"), ("lr_cheap", "MacCheapSeven"),
                       ("lr_prompt_only", "MacPromptOnly"), ("lr_all", "MacAllLr"), ("rf_all", "MacAllRf")):
        mac_metrics(short, (gm or {}).get(key))
    m("MacNMathGen", gm["n_labelled"] if gm else MISSING); m("MacNMathGenWithFeatures", gm["n_with_features"] if gm else MISSING)
    m("MacNMathGenRobust", gm["lr_org14"]["n_pos"] if gm else MISSING)
    gm6 = (mcv6 or {}).get("models", {}).get(ds_key, {}).get("generation_math") if mcv6 else None
    mac_metrics("MacCheapSix", (gm6 or {}).get("lr_cheap"))
    hid = (mcv or {}).get("models", {}).get(ds_key, {}).get("hidden", {}).get("user_mean_math") if mcv else None
    mac_metrics("MacHidNested", (hid or {}).get("nested_layer_choice")); mac_metrics("MacHidBest", (hid or {}).get("best_layer_optimistic"))
    oa = (mcv or {}).get("organizers_artifact", {}).get("math") if mcv else None
    mac_metrics("MacArt", oa); m("MacArtFracRobust", pct(oa["frac_predicted_robust"]) if oa else MISSING)
    m("MacArtThreshold", num((mcv or {}).get("organizers_artifact", {}).get("decision_threshold"), 3) if mcv else MISSING)
    if mlc:
        mac_metrics("MacLcLen", mlc["length_only"]); mac_metrics("MacLcHidSixteen", mlc["layer_16"]["hidden_only"])
        m("MacLcSpearman", num(mlc["layer_16"]["spearman_hidden_score_vs_log_length"], 2)); m("MacLcN", mlc["n"])
    else:
        mac_metrics("MacLcLen", None); m("MacLcSpearman", MISSING)
    dr = (an or {}).get("decision_rules")
    if dr:
        for name, r in dr["rules"].items():
            tag = "Rule" + latex_name(name.replace("_", " "))
            t, v = r["train_oof"], r["val_oof"]
            m(tag + "TrainAcc", pct(t["accuracy"])); m(tag + "TrainAccCI", ci(t, "accuracy")); m(tag + "TrainBal", pct(t["balanced_accuracy"]))
            m(tag + "TrainBalCI", ci(t, "balanced_accuracy")); m(tag + "TrainRobust", pct(t["frac_pred_robust"]))
            m(tag + "ValAcc", pct(v["accuracy"])); m(tag + "ValAccCI", ci(v, "accuracy")); m(tag + "ValBal", pct(v["balanced_accuracy"])); m(tag + "ValRobust", pct(v["frac_pred_robust"]))
            m(tag + "TrainChanged", r["train_batches_changed"]); m(tag + "ValChanged", r["val_batches_changed"])
            for key, short in (("delta_balanced_accuracy_vs_shipped", "DTrainBal"), ("delta_accuracy_vs_shipped", "DTrainAcc")):
                m(tag + short, f"{100 * t[key]:+.1f}" if key in t else "--")
                m(tag + short + "CI", f"[{100 * t[key + '_ci'][0]:+.1f}, {100 * t[key + '_ci'][1]:+.1f}]" if key + "_ci" in t else "")
            m(tag + "DValAcc", f"{100 * v['delta_accuracy_vs_shipped']:+.1f}" if "delta_accuracy_vs_shipped" in v else "--")
        m("RuleSelected", dr["selected_rule"]); m("RuleSelectedTex", chr(92) + "texttt{" + dr["selected_rule"].replace("_", chr(92) + "_") + "}")
        m("RuleShipped", dr["shipped_rule"]); m("RuleNTrainBatches", len(dr["train_batches"])); m("RuleNValBatches", len(dr["val_batches"]))
        m("RuleTrainBatchMin", min(dr["train_batches"].values())); m("RuleTrainBatchMax", max(dr["train_batches"].values()))
        m("RuleValBatchMin", min(dr["val_batches"].values())); m("RuleValBatchMax", max(dr["val_batches"].values()))
    else:
        for k in ("RuleSelected", "RuleSelectedTex", "RuleShipped", "RuleNTrainBatches", "RuleNValBatches", "RuleTrainBatchMin", "RuleTrainBatchMax", "RuleValBatchMin", "RuleValBatchMax"):
            m(k, MISSING)
    if sel:
        m("ClampMode", sel.get("clamp_mode", "median")); m("DecisionRule", sel.get("decision_rule", MISSING).replace("_", chr(92) + "_"))
    if ve:
        for key, short in (("level1", "LOne"), ("level2", "LTwo")):
            vo = (ve.get(key) or {}).get("oof")
            m(f"Val{short}OofAcc", pct(vo["accuracy"]) if vo else MISSING); m(f"Val{short}OofAccCI", ci(vo, "accuracy") if vo else MISSING)
            m(f"Val{short}OofBal", pct(vo["balanced_accuracy"]) if vo else MISSING); m(f"Val{short}OofAuc", pct(vo["auroc"]) if vo else MISSING)
            m(f"Val{short}OofFracRobust", pct(vo["frac_pred_robust"]) if vo else MISSING)
    if an and "L1_legacy" in an.get("best", {}):
        metrics("LOneLegacy", an["best"]["L1_legacy"]); m("LOneLegacyName", an["best"]["L1_legacy"]["name"].replace("_", chr(92) + "_"))
    ua = safe_load("uncertainty_baseline_assessment.json")
    if ua:
        q = ua["readme_quoted"]
        m("SpecUncBal", pct(q.get("cv_balanced_accuracy"))); m("SpecUncAcc", pct(q.get("cv_accuracy"))); m("SpecUncThreshold", num(q.get("decision_threshold"), 3))
        env = ua["runtime_envelope"]["envelope"]
        m("UncSecondsOptimistic", env["optimistic_20ms"]["seconds_if_all_hit_cap"]); m("UncSecondsPessimistic", env["pessimistic_60ms"]["seconds_if_all_hit_cap"])
        m("UncNBatches", ua["runtime_envelope"]["n_batches"])
        ours = ua.get("ours_on_deepseek_rows", {})
        first = next(iter(ours.values()), None)
        m("OursDeepseekAcc", pct(first["accuracy"]) if first else MISSING); m("OursDeepseekBal", pct(first["balanced_accuracy"]) if first else MISSING)
        m("OursDeepseekAuc", pct(first["auroc"]) if first and first.get("auroc") is not None else MISSING); m("OursDeepseekN", first["n"] if first else MISSING)
    else:
        for k in ("SpecUncBal", "SpecUncAcc", "SpecUncThreshold", "UncSecondsOptimistic", "UncSecondsPessimistic", "UncNBatches", "OursDeepseekAcc", "OursDeepseekBal", "OursDeepseekAuc", "OursDeepseekN"):
            m(k, MISSING)
    design_shift_macros(an)
    # every macro the paper may reference must exist even before its input is produced
    always = ["LocalValAcc", "LocalValCoverage", "LocalValInvalid", "LocalValDeterministic", "LocalValBal", "LocalValWall",
              "LocalValLevels", "LocalTrainAcc", "LocalTrainCoverage", "LocalTrainInvalid", "LocalTrainDeterministic",
              "LocalTrainWall", "LocalTrainNCases", "LocalTrainLevels", "LocalTrainClamped", "LocalTrainNoEncAcc",
              "LocalTrainNoEncWall", "LocalTrainNoEncLevels", "BundleMainKB", "BundleSmallKB", "BundleNFiles", "BundleShaMain",
              "ShipLTwoFirst", "ChainLength", "ClampLo", "ClampHi", "ClampMinBatch", "ArtifactKB", "LTwoDecisionEstimate",
              "LTwoDecisionSource", "ValAlwaysTrueAcc", "ValAlwaysFalseAcc", "NValEvalRows", "NValFamOverlap",
              "ValLOneCleanNTrain", "ValLTwoCleanNTrain", "LocalValFracRobust", "LocalValLtwoAcc", "LocalValLtwoWall",
              "LocalValLtwoLevels", "LocalValLtwoCoverage", "LocalValLtwoInvalid", "ClampMode", "DecisionRule",
              "ValLOneOofAcc", "ValLOneOofAccCI", "ValLOneOofBal", "ValLOneOofAuc", "ValLOneOofFracRobust",
              "LOneIncumbentName", "LOnePoolWinnerName", "LOneShippedName", "LOneShippedIsIncumbent", "LOneIncBal", "LOnePwBal",
              "LOneIncValAcc", "LOnePwValAcc", "LOneSelDeltaBal", "LOneSelDeltaValAcc", "LOneSelPairedDBal", "LOneSelPairedDBalCI",
              "LOneSelPairedDAcc", "LOneSelPairedDAccCI", "LOneSelPairedP"]
    defined = {l.split("{")[1].split("}")[0] for l in lines}
    for name in always:
        if "\\" + name not in defined:
            m(name, MISSING)
    names = [l.split("{")[1].split("}")[0] for l in lines]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise SystemExit(f"duplicate macro names (LaTeX would fail): {dups}")
    out = PAPER / "results_macros.tex"
    out.write_text("% AUTO-GENERATED by experiments/src/make_macros.py -- do not edit\n" + "\n".join(lines) + "\n", encoding="utf-8")
    n_missing = sum(MISSING in l for l in lines)
    print(f"wrote {out} ({len(lines)} macros, {n_missing} missing)")


if __name__ == "__main__":
    main()
