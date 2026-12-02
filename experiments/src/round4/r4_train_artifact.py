"""Export ``artifacts/consistency.json`` (the COMBINED stacker) -- run ONLY if round4/decision.json ships.

Training rows: the labelled small-model competition rows with consistency features; inputs
[shipped text model's leave-one-family-out logit, the 6 pre-registered CONS features]; the same
LR(C = 0.1, balanced) with median imputation and standardisation as in ``r4_eval.py``.  The
artifact is plain JSON (no pickles) and is read by ``aimo_robust/cons_stage.py``.

Usage: python -I r4_train_artifact.py [--force]   (refuses unless decision.json says ship)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse

import numpy as np
import pandas as pd

import cv as cvmod
from common import RESULTS, SUBMISSION, dump_json, load_json
from r4_eval import CONS6, SHIPPED, SMALL, LR, load_features

R4 = RESULTS / "round4"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="export even if the ship rule failed (for contract tests only)")
    ap.add_argument("--out", default=str(SUBMISSION / "bundle" / "artifacts" / "consistency.json"))
    args = ap.parse_args()
    dec = load_json(R4 / "decision.json")
    if not dec["ship"] and not args.force:
        raise SystemExit("decision.json: ship = false -> no consistency artifact is exported")
    df = cvmod.load_rows()
    F, _ = load_features(512)
    ev = df[df.source.eq("train") & df.y.notna() & df.model_id.isin(SMALL)].copy()
    oof = pd.read_csv(cvmod.oof_file(cvmod.OOF_DIR, SHIPPED)).set_index("idx")
    fk = F.set_index(["model_id", "pkey"])
    keep = [(mid, k) in fk.index for mid, k in zip(ev.model_id, ev.pkey)]
    ev = ev[keep]
    X = np.column_stack([oof.loc[ev.index, "score"].values,
                         np.stack([fk.loc[(mid, k), CONS6].values.astype(float) for mid, k in zip(ev.model_id, ev.pkey)])])
    y = ev.y.values.astype(int)
    lr = LR(0.1).fit(X, y)
    art = {"name": "COMBINED_text+cons6", "features": CONS6, "inputs": ["text_logit"] + CONS6,
           "mu": lr.mu.tolist(), "sd": lr.sd.tolist(), "coef": lr.lr.coef_.ravel().tolist(),
           "intercept": float(lr.lr.intercept_[0]), "medians": lr.med[1:].tolist(),
           "models": list(SMALL), "t_max": 512, "checkpoints": [0, 128, 512], "gen_batch": 70, "force_batch": 70,
           "budget_s": 3600, "reserve_s": 900, "per_model_cap_s": 600, "unit_time_guess_s": 60,
           "n_train_rows": int(len(y)), "n_train_robust": int(y.sum()), "prereg": "results/round4/PREREG.md"}
    # cons_stage applies medians to the feature columns only; the text logit is never missing
    art["mu"], art["sd"] = [float(v) for v in lr.mu], [float(v) for v in lr.sd]
    dump_json(art, _Path(args.out))
    print(f"wrote {args.out}: n={len(y)}, coef={np.round(art['coef'], 3).tolist()}")


if __name__ == "__main__":
    main()
