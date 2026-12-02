"""Round 4, E2 descriptive follow-ups (post hoc, NOT pre-registered; nothing here enters the ship rule).

Written 2026-10-26 after the E2 result was known.  Two questions raised by ``r4_eval.json``:

  1. CONS fitted on DeepSeek's MATH labels (E1 data) scores the competition rows zero-shot at AUROC > 0.5 although
     every agreement feature is reversed on E2: which way does it weight the features?  Same estimator as
     ``r4_eval.py`` (median impute -> standardise -> L2 logistic, C = 0.1, balanced); coefficients are on the
     standardised scale (positive = pushes towards "robust").
  2. Is agreement related to the measured worst-case drop on the 42 E2 rows (Spearman), and to the label within
     each small model (per-model S1 AUROCs are in ``r4_eval.json``; repeated here with n and robust counts)?

Reads ``results/round4/raw`` (via ``r4_eval.load_features``) and ``results/round4/oof_e2_aimo.csv``; writes
``results/round4/r4_e2_posthoc.json``.  Single thread, no model, seconds.

Usage: python -I r4_e2_posthoc.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import cv as cvmod
from common import RESULTS, dump_json
from r4_eval import CONS6, DEEPSEEK, LR, load_features

R4 = RESULTS / "round4"


def main() -> None:
    df = cvmod.load_rows()
    F, _ = load_features(512)
    # 1. MATH-fitted CONS weights (exactly the e1_fit of r4_eval.main)
    fd = F[F.model_id == DEEPSEEK].set_index("pkey")
    mm = df[(df.source == "math") & df.y.notna() & df.pkey.isin(fd.index)]
    lr = LR(0.1).fit(fd.loc[mm.pkey, CONS6].values.astype(float), mm.y.values.astype(int))
    coef = dict(zip(CONS6, [float(c) for c in lr.lr.coef_.ravel()]))
    # 2. agreement vs measured drop, and per-model label AUROC of agreement, on the E2 rows
    o = pd.read_csv(R4 / "oof_e2_aimo.csv")
    rows = df.loc[o.idx]
    drop = rows["drop"].values.astype(float)
    agree = o.s1_c512_agree.values.astype(float)
    per_model = {}
    for mid, g in o.groupby("model_id"):
        if g.y.nunique() == 2:
            per_model[mid] = {"n": int(len(g)), "n_robust": int(g.y.sum()),
                              "auroc_c512_agree": float(roc_auc_score(g.y, g.s1_c512_agree))}
    out = {
        "note": "post hoc, descriptive, not pre-registered; written after the E2 result was known",
        "cons_math_fit": {"n": int(len(mm)), "n_robust": int(mm.y.sum()), "standardised_coef": coef,
                          "intercept": float(lr.lr.intercept_[0]),
                          "agreement_coefs_all_negative": bool(all(coef[k] < 0 for k in ("c0_agree", "c128_agree", "c512_agree")))},
        "e2_agree_vs_drop": {"n": int(len(o)), "spearman_c512_agree_max_drop": float(spearmanr(agree, drop)[0]),
                             "spearman_p": float(spearmanr(agree, drop)[1]),
                             "mean_c512_agree_robust": float(agree[o.y.values == 1].mean()),
                             "mean_c512_agree_nonrobust": float(agree[o.y.values == 0].mean())},
        "e2_per_model_c512_agree": per_model,
        "e2_per_model_below_half": int(sum(v["auroc_c512_agree"] < 0.5 for v in per_model.values())),
        "e2_n_models": int(len(per_model)),
    }
    dump_json(out, R4 / "r4_e2_posthoc.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
