"""Descriptive: which core perturbation family produces drops >= 0.25 on the AIMO-style
``aimo-interp-challenge-sample-full`` rows (frontier models, per-family decays published).
Pairs with zero base accuracy are excluded.  Output ``results/round4/sf_family_drops.json``.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

import pandas as pd

from common import RESULTS, SF_PARQUET, dump_json

CORE = ["distract", "domain", "rename", "rephrase", "typos"]


def main() -> None:
    f = pd.read_parquet(SF_PARQUET)
    f = f[f.base_accuracy > 0]
    g = f[f.permutation_type.isin(CORE)].groupby(["model_id", "problem_id", "permutation_type"]) \
        .absolute_accuracy_decay.max().unstack()
    nr = g[(g >= 0.25).any(axis=1)]
    out = {"n_pairs": int(len(g)), "n_core_nonrobust": int(len(nr)),
           "argmax_family_among_nonrobust": nr.idxmax(axis=1).value_counts().to_dict(),
           "nonrobust_with_family_drop_ge_025": {c: int((nr[c] >= 0.25).sum()) for c in g.columns},
           "nonrobust_only_domain_ge_025": int(((nr["domain"] >= 0.25) & ~(nr[[c for c in CORE if c != "domain"]] >= 0.25).any(axis=1)).sum()),
           "mean_decay_by_family": {c: float(g[c].mean()) for c in g.columns}}
    dump_json(out, RESULTS / "round4" / "sf_family_drops.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
