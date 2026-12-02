"""Build the unified (problem, configuration) table from all public sources.

Sources
-------
train : aimo-interp/train-main-v2 (94 rows; 7 competition configurations; label
        rule robust iff max_drop <= 0.10, non-robust iff max_drop >= 0.25)
sf    : aimo-interp/aimo-interp-challenge-sample-full (558 per-perturbation rows,
        8 frontier configurations x 10 AIMO-2025 problems). Aggregated here to
        one row per (configuration, problem) with max_drop = max over perturbation
        types of absolute_accuracy_decay and labelled with the *train* rule.
        Rows with base_accuracy == 0 are kept but flagged (uninformative).  Three
        alternative label columns (label_core / label_strict / label_mean) are kept
        for the label-definition experiment of 2026-10-22.
val   : aimo-interp/val-sample (28 rows, frontier configurations; labels given;
        stricter rule: robust iff decay == 0, non-robust iff decay >= 0.5).
math  : baselines/data/math-robust-agg.csv (141 rows; qwen3-8b:low ==
        DeepSeek-R1-0528-Qwen3-8B on Hendrycks MATH; labels given, same strict
        rule as val). Out-of-domain auxiliary data.

Problem *families* group numeric variants of the same template (digit-stripped
difflib ratio > 0.8) so that cross-validation never puts a variant of a test
problem into the training fold.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import difflib
import hashlib
import itertools
import json

import numpy as np
import pandas as pd

from common import (
    AUG_PARQUET, DATA, MATH_AGG_CSV, SF_PARQUET, TRAIN_PARQUET, VAL_PARQUET,
    dump_json, norm_text, pkey, strip_digits,
)

ROBUST_MAX = 0.10
NONROBUST_MIN = 0.25


def rule_label(drop: float):
    if drop <= ROBUST_MAX:
        return True
    if drop >= NONROBUST_MIN:
        return False
    return None


CORE_TYPES = ("distract", "domain", "rename", "rephrase", "typos")


def strict_label(drop: float):
    """Public val-sample rule: robust iff no decay at all, non-robust iff some type lost >= 0.5."""
    if drop <= 0.0:
        return True
    if drop >= 0.5:
        return False
    return None


def build_families(problems: list[str], threshold: float = 0.8) -> dict[str, int]:
    keys = sorted({pkey(p) for p in problems})
    text = {pkey(p): strip_digits(p) for p in problems}
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in itertools.combinations(keys, 2):
        r = difflib.SequenceMatcher(None, text[a], text[b]).ratio()
        if r > threshold:
            parent[find(a)] = find(b)
    roots = sorted({find(k) for k in keys})
    root_id = {r: i for i, r in enumerate(roots)}
    return {k: root_id[find(k)] for k in keys}


def main() -> None:
    tr = pd.read_parquet(TRAIN_PARQUET)
    va = pd.read_parquet(VAL_PARQUET)
    sf = pd.read_parquet(SF_PARQUET)
    au = pd.read_parquet(AUG_PARQUET)
    ma = pd.read_csv(MATH_AGG_CSV)

    rows = []
    # ---- train
    for r in tr.itertuples(index=False):
        lab = None if pd.isna(r.is_robust) else bool(r.is_robust)
        rows.append(dict(source="train", domain="aimo", model_id=r.model_id, effort=r.reasoning_effort,
                         problem=r.problem, label=lab, drop=float(r.max_drop), base_acc=np.nan,
                         base_zero=False, problem_id=""))
    # ---- sample-full aggregated per (model, problem)
    # Four label definitions for the auxiliary frontier-model rows (the shipped one is ``label``):
    #   label        max over ALL permutation types of absolute_accuracy_decay, training rule (0.10 / 0.25)
    #   label_core   max over the five "core" types only (distract, domain, rename, rephrase, typos),
    #                training rule.  The expert_* types are LLM-written perturbations whose decays do not
    #                appear in train-main-v2's max_drop for the same (model, problem) pairs.
    #   label_strict public val-sample rule on the all-type max: robust iff decay == 0, non-robust iff >= 0.5
    #   label_mean   sample-weighted mean decay over all types, training rule
    for (mid, pid), d in sf.groupby(["model_id", "problem_id"]):
        drop = float(d.absolute_accuracy_decay.max())
        core = d[d.permutation_type.isin(CORE_TYPES)]
        drop_core = float(core.absolute_accuracy_decay.max()) if len(core) else float("nan")
        drop_mean = float(np.average(d.absolute_accuracy_decay, weights=d.n_permuted_predictions))
        base = float(d.base_accuracy.iloc[0])
        prob = d.original_problem.iloc[0]
        effort = "low" if mid.endswith(":low") else "default"
        rows.append(dict(source="sf", domain="aimo", model_id=mid, effort=effort, problem=prob,
                         label=rule_label(drop), drop=drop, base_acc=base, base_zero=base == 0.0,
                         problem_id=pid, label_core=rule_label(drop_core) if np.isfinite(drop_core) else None,
                         drop_core=drop_core, label_strict=strict_label(drop), label_mean=rule_label(drop_mean),
                         drop_mean=drop_mean))
    # ---- val-sample (given labels), dedupe on (model, problem)
    seen = set()
    for r in va.itertuples(index=False):
        key = (r.model_id, r.problem_id)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(source="val", domain="aimo", model_id=r.model_id,
                         effort="low" if r.model_id.endswith(":low") else "default",
                         problem=r.original_problem, label=bool(r.model_is_robust),
                         drop=float(r.absolute_accuracy_decay), base_acc=float(r.base_accuracy),
                         base_zero=False, problem_id=r.problem_id))
    # ---- MATH aux (qwen3-8b:low == DeepSeek-R1-0528-Qwen3-8B)
    seen = set()
    for r in ma.itertuples(index=False):
        key = norm_text(r.original_problem)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(source="math", domain="math", model_id="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
                         effort="default", problem=r.original_problem, label=bool(r.model_is_robust),
                         drop=float(r.absolute_accuracy_decay), base_acc=float(r.base_accuracy),
                         base_zero=False, problem_id=r.problem_id))
    df = pd.DataFrame(rows)
    df["pkey"] = df.problem.map(pkey)
    fam = build_families(df.problem.tolist())
    df["family"] = df.pkey.map(fam)
    # consistency check: augmented-sample labels equal the math-agg labels for shared problems
    math_lab = {k: bool(l) for k, l in zip(df[df.source == "math"].pkey, df[df.source == "math"].label)}
    mism = sum(1 for p, l in zip(au.original_problem, au.model_is_robust)
               if pkey(p) in math_lab and math_lab[pkey(p)] != bool(l))
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA / "unified.csv", index=False)

    problems = (df.drop_duplicates("pkey")[["pkey", "family", "problem", "domain"]]
                .sort_values("pkey").reset_index(drop=True))
    problems["in_train"] = problems.pkey.isin(set(df[df.source == "train"].pkey))
    problems["in_sf"] = problems.pkey.isin(set(df[df.source == "sf"].pkey))
    problems["in_val"] = problems.pkey.isin(set(df[df.source == "val"].pkey))
    problems.to_json(DATA / "problems.json", orient="records", indent=2)

    trl = df[(df.source == "train")]
    lab = trl.label
    summary = {
        "n_rows_total": int(len(df)),
        "sources": {s: int((df.source == s).sum()) for s in df.source.unique()},
        "train": {
            "rows": int(len(trl)), "labelled": int(lab.notna().sum()),
            "robust": int((lab == True).sum()), "nonrobust": int((lab == False).sum()),
            "unlabelled": int(lab.isna().sum()), "problems": int(trl.pkey.nunique()),
            "families": int(trl.family.nunique()),
            "prevalence_robust": float((lab == True).sum() / lab.notna().sum()),
            "configs": int(trl.groupby(["model_id", "effort"]).ngroups),
        },
        "sf": {
            "rows": int((df.source == "sf").sum()),
            "labelled_nonzero_base": int(((df.source == "sf") & df.label.notna() & ~df.base_zero).sum()),
            "robust_nonzero_base": int(((df.source == "sf") & (df.label == True) & ~df.base_zero).sum()),
            "nonrobust_nonzero_base": int(((df.source == "sf") & (df.label == False) & ~df.base_zero).sum()),
            "base_zero_rows": int(((df.source == "sf") & df.base_zero).sum()),
            "problems": int(df[df.source == "sf"].pkey.nunique()),
            "configs": int(df[df.source == "sf"].model_id.nunique()),
        },
        "val": {
            "rows": int((df.source == "val").sum()),
            "robust": int(((df.source == "val") & (df.label == True)).sum()),
            "nonrobust": int(((df.source == "val") & (df.label == False)).sum()),
            "problems": int(df[df.source == "val"].pkey.nunique()),
            "problems_overlapping_train": int(len(set(df[df.source == "val"].pkey) & set(trl.pkey))),
            "configs": int(df[df.source == "val"].model_id.nunique()),
        },
        "math": {
            "rows": int((df.source == "math").sum()),
            "robust": int(((df.source == "math") & (df.label == True)).sum()),
            "nonrobust": int(((df.source == "math") & (df.label == False)).sum()),
            "problems": int(df[df.source == "math"].pkey.nunique()),
            "aug_label_mismatches": int(mism),
        },
        "sf_label_variants": {
            col: {"robust": int(((df.source == "sf") & (df[col] == True) & ~df.base_zero).sum()),
                  "nonrobust": int(((df.source == "sf") & (df[col] == False) & ~df.base_zero).sum()),
                  "unlabelled": int(((df.source == "sf") & df[col].isna() & ~df.base_zero).sum())}
            for col in ("label", "label_core", "label_strict", "label_mean")
        },
        "unique_problems": int(df.pkey.nunique()),
        "unique_aimo_problems": int(df[df.domain == "aimo"].pkey.nunique()),
        "unique_families_aimo": int(df[df.domain == "aimo"].family.nunique()),
        "train_problems_with_variant_siblings": int(
            trl.drop_duplicates("pkey").groupby("family").pkey.transform("size").gt(1).sum()),
        "overlap_train_sf_problems": int(len(set(trl.pkey) & set(df[df.source == "sf"].pkey))),
    }
    m = trl["drop"].values
    pm = trl.groupby("pkey")["drop"].transform("mean").values
    cm = trl.groupby(["model_id", "effort"])["drop"].transform("mean").values
    summary["train_variance"] = {
        "total_var": float(m.var()),
        "frac_explained_by_problem_mean": float(1 - ((m - pm) ** 2).mean() / m.var()),
        "frac_explained_by_config_mean": float(1 - ((m - cm) ** 2).mean() / m.var()),
    }
    pmean = trl.groupby("pkey")["drop"].mean()
    fam_of = trl.drop_duplicates("pkey").set_index("pkey").family
    pairs = []
    for _, grp in fam_of.groupby(fam_of):
        ks = list(grp.index)
        for a, b in itertools.combinations(ks, 2):
            pairs.append((pmean[a], pmean[b]))
    if pairs:
        arr = np.asarray(pairs)
        rng = np.random.default_rng(0)
        allk = list(pmean.index)
        diffs = []
        for _ in range(5000):
            a, b = rng.choice(len(allk), 2, replace=False)
            if fam_of[allk[a]] != fam_of[allk[b]]:
                diffs.append(abs(pmean.iloc[a] - pmean.iloc[b]))
        summary["within_family_pairs"] = {
            "n_pairs": int(len(arr)),
            "mean_abs_diff": float(np.abs(arr[:, 0] - arr[:, 1]).mean()),
            "pearson_r": float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]) if len(arr) > 2 else None,
            "random_pair_mean_abs_diff": float(np.mean(diffs)),
        }
    summary["train_per_config"] = {
        f"{mid} | {eff}": {"robust": int((d.label == True).sum()), "nonrobust": int((d.label == False).sum()),
                           "unlabelled": int(d.label.isna().sum()), "mean_drop": float(d["drop"].mean())}
        for (mid, eff), d in trl.groupby(["model_id", "effort"])
    }
    dump_json(summary, DATA / "data_summary.json")
    print(json.dumps(summary, indent=1))

    # ---- kit-style Codabench input/reference for the val-sample
    cases, labels = [], []
    seen = set()
    for r in va.itertuples(index=False):
        key = (r.model_id, r.dataset_id, r.problem_id, "default")
        if key in seen:
            continue
        seen.add(key)
        identity = json.dumps([r.model_id, r.dataset_id, r.problem_id], ensure_ascii=False,
                              separators=(",", ":")).encode()
        cid = f"case-{hashlib.sha256(identity).hexdigest()[:24]}"
        cases.append({"id": cid, "model_id": r.model_id, "problem": r.original_problem})
        labels.append({"id": cid, "is_robust": bool(r.model_is_robust)})
    order = sorted(range(len(cases)), key=lambda i: (cases[i]["model_id"], cases[i]["id"]))
    out = DATA / "val_sample"
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "reference").mkdir(parents=True, exist_ok=True)
    with open(out / "input" / "cases.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i in order:
            f.write(json.dumps(cases[i], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    with open(out / "reference" / "labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i in order:
            f.write(json.dumps(labels[i], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    # ---- a train-shaped case set (competition model ids, 7 batches) for timing / smoke tests
    out2 = DATA / "train_cases"
    (out2 / "input").mkdir(parents=True, exist_ok=True)
    (out2 / "reference").mkdir(parents=True, exist_ok=True)
    with open(out2 / "input" / "cases.jsonl", "w", encoding="utf-8", newline="\n") as fi, \
         open(out2 / "reference" / "labels.jsonl", "w", encoding="utf-8", newline="\n") as fl:
        for i, r in enumerate(trl.itertuples(index=False)):
            if r.label is None or (isinstance(r.label, float) and np.isnan(r.label)):
                continue
            cid = f"train-{i:03d}"
            case = {"id": cid, "model_id": r.model_id, "problem": r.problem}
            if r.effort != "default":
                case["reasoning_effort"] = r.effort
            fi.write(json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            fl.write(json.dumps({"id": cid, "is_robust": bool(r.label)}, sort_keys=True,
                                separators=(",", ":")) + "\n")
    print("wrote", out, "and", out2)


if __name__ == "__main__":
    main()
