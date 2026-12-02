"""Round 4, E1 only: length diagnostic (descriptive) and a consistency check of the Mac evaluation.

The Mac evaluation that produced ``results/round4/r4_eval_e1.json`` ran at 22:01 PDT on 2026-10-23,
before ``r4_eval.length_diagnostic`` was added (22:03), so that file has no length diagnostic.  This
script computes it on the laptop from the synced raw records (``results/round4/raw/``), with the same
functions and row selection as ``r4_eval.run_e1``; no model is loaded and nothing is fitted.  It also
re-derives, as a check, (a) the single-feature AUROCs of the Mac file from the same records and (b) the
arm AUROCs of the Mac file from ``oof_e1_math.csv``.

Output: ``results/round4/r4_e1_length_diag.json``.
Usage: OMP_NUM_THREADS=1 python -I r4_length_diag.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import cv as cvmod
import r4_eval as R
from common import dump_json, load_json

OOF_COLS = {"s_len": "length", "s_text": "text_in_domain", "s_cons": "CONS", "s_cons0": "CONS0",
            "s_combined": "COMBINED", "s1_c512_agree": "S1_c512_agree"}


def main() -> None:
    df = cvmod.load_rows()
    F, _ = R.load_features(512)
    m = df[(df.source == "math") & df.y.notna()].copy()
    fd = F[F.model_id == R.DEEPSEEK].set_index("pkey")
    m = m[m.pkey.isin(fd.index)].reset_index(drop=True)
    y = m.y.values.astype(int)
    ld = R.length_diagnostic(m.problem.tolist(), fd.loc[m.pkey], y)

    mac = load_json(R.R4 / "r4_eval_e1.json")["E1_math_deepseek"]
    sf_local = R.single_feature_aurocs(fd.loc[m.pkey].drop(columns=["model_id"]), y)
    sf_mac = mac["single_feature_auroc_descriptive"]
    common_keys = sorted(set(sf_local) & set(sf_mac))
    sf_diff = max(abs(sf_local[k] - sf_mac[k]) for k in common_keys) if common_keys else float("nan")

    oof = pd.read_csv(R.R4 / "oof_e1_math.csv")
    oof_auc = {arm: float(roc_auc_score(oof.y.values, oof[col].values)) for col, arm in OOF_COLS.items()}
    oof_diff = max(abs(oof_auc[a] - mac["arms"][a]["auroc"]) for a in oof_auc)

    out = {
        "source": "results/round4/raw/*__t512.jsonl (DeepSeek-R1-0528-Qwen3-8B, MATH); laptop, descriptive, no fitting",
        "n": int(len(y)), "n_robust": int(y.sum()),
        "length_diagnostic_descriptive": ld,
        "check_single_feature_auroc_vs_mac": {"n_features": len(common_keys), "max_abs_diff": float(sf_diff)},
        "check_oof_auroc_vs_mac": {"auroc_from_oof_csv": oof_auc, "max_abs_diff": float(oof_diff)},
    }
    dump_json(out, R.R4 / "r4_e1_length_diag.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
