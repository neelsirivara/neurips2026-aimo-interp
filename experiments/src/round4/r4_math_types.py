"""Descriptive: which perturbation family produces the max accuracy drop of the MATH labels
(DeepSeek-R1-0528-Qwen3-8B, ``qwen3-8b:low``), split by problem length.

Reads the organisers' per-family file ``math-robust-final.csv`` and the aggregate labels
``math-robust-agg.csv``.  Usage: python r4_math_types.py <dir with both csv> <out.json>
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd


def main() -> None:
    d, out = sys.argv[1], sys.argv[2]
    f = pd.read_csv(f"{d}/math-robust-final.csv")
    a = pd.read_csv(f"{d}/math-robust-agg.csv").drop_duplicates("problem_id").set_index("problem_id")
    f = f[f.permutation_type != "OVERALL"]
    g = f.groupby(["problem_id", "permutation_type"]).absolute_accuracy_decay.max().unstack()
    g = g.loc[g.index.intersection(a.index)]
    lab = a.loc[g.index, "model_is_robust"].astype(bool)
    L = np.log1p(a.loc[g.index, "original_problem"].str.len().values)
    tert = pd.qcut(L, 3, labels=False)
    res = {"n_problems": int(len(g)), "n_nonrobust": int((~lab).sum()), "families": sorted(g.columns.tolist())}
    nr = g[~lab.values]
    res["argmax_family_among_nonrobust"] = nr.idxmax(axis=1).value_counts().to_dict()
    res["nonrobust_with_family_drop_ge_025"] = {c: int((nr[c] >= 0.25).sum()) for c in g.columns}
    others = [c for c in g.columns if c != "domain"]
    res["nonrobust_only_domain_ge_025"] = int(((nr.get("domain", 0) >= 0.25) & ~(nr[others] >= 0.25).any(axis=1)).sum())
    res["by_length_tertile"] = {}
    for k in range(3):
        sel = tert == k
        gg, ll = g[sel], lab.values[sel]
        res["by_length_tertile"][str(k)] = {
            "n": int(sel.sum()), "n_nonrobust": int((~ll).sum()),
            "mean_drop_by_family": {c: float(np.nanmean(gg[c])) for c in g.columns},
            "nonrobust_only_domain_ge_025": int(((gg.get("domain", 0) >= 0.25) & ~(gg[others] >= 0.25).any(axis=1) & ~ll).sum()),
        }
    res["base_accuracy_mean"] = float(a.loc[g.index, "base_accuracy"].mean())
    res["base_accuracy_frac_1"] = float((a.loc[g.index, "base_accuracy"] >= 0.999).mean())
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
