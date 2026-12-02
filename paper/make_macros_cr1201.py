"""Camera-ready macros (2026-12-01) for the few numbers that the camera-ready revision adds; writes
paper/results_macros_cr1201.tex. No experiment is run and no model is loaded: every value is computed from stored records.

    python -I paper/make_macros_cr1201.py

1. Sequential two-way fit of max_drop on the training rows (the same 94 rows with a drop that make_macros.variance_split
   and make_macros_rv2.py use): problem factor first, then the configuration (model, effort) factor; the share of the total
   sum of squares that the configuration adds once the problem is in the model, the F test of that addition, and the share
   that the problem adds once the configuration is in the model.
2. Paired family-level bootstrap of the nested hidden-state estimate minus the nested text-model estimates, from the stored
   out-of-fold predictions of the three nested procedures (results/oof/L2_nested_selection.csv,
   L1_nested_selection_r2.csv, L1_nested_selection.csv), with cv.paired_compare (2000 family resamples, the project seed).
   The intervals resample fixed out-of-fold predictions; they are conditional on the fitted cross-validation procedure.
3. Corrected counts for Appendix B and D (overlap of the frontier-model sample and of the validation sample with training).
4. Position of our Small-track score on the validation-phase board snapshot (scores only, no names).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAPER = Path(__file__).resolve().parent
AIMO = PAPER.parent
SRC = AIMO / "experiments" / "src"
RES = AIMO / "experiments" / "results"
OUT = PAPER / "results_macros_cr1201.tex"
sys.path.insert(0, str(SRC))
import cv  # noqa: E402  (project code: paired_compare, N_BOOT, SEED)


def two_way(df: pd.DataFrame) -> dict:
    tr = df[(df.source == "train") & (df["drop"] != "")].copy()
    y = tr["drop"].astype(float).to_numpy()
    tr["cfg"] = tr["model_id"] + "|" + tr["effort"]

    def design(cols):
        X = [np.ones(len(tr))]
        for c in cols:
            for lv in sorted(tr[c].unique())[1:]:
                X.append((tr[c] == lv).astype(float).to_numpy())
        return np.column_stack(X)

    def fit(cols):
        X = design(cols)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        return float(r @ r), int(np.linalg.matrix_rank(X))

    sst = float(((y - y.mean()) ** 2).sum())
    sse_p, rk_p = fit(["pkey"])
    sse_c, rk_c = fit(["cfg"])
    sse_f, rk_f = fit(["pkey", "cfg"])
    df_cfg, df_res, df_prob = rk_f - rk_p, len(y) - rk_f, rk_f - rk_c
    F = ((sse_p - sse_f) / df_cfg) / (sse_f / df_res)
    return {"n": len(y), "n_problems": int(tr.pkey.nunique()), "n_configs": int(tr.cfg.nunique()),
            "r2_problem": 1 - sse_p / sst, "r2_config": 1 - sse_c / sst, "r2_full": 1 - sse_f / sst,
            "config_after_problem": (sse_p - sse_f) / sst, "problem_after_config": (sse_c - sse_f) / sst,
            "F": F, "df_config": df_cfg, "df_resid": df_res, "df_problem": df_prob, "p": float(stats.f.sf(F, df_cfg, df_res))}


def nested_paired() -> dict:
    oof = RES / "oof"
    hid = pd.read_csv(oof / "L2_nested_selection.csv")
    out = {}
    for tag, f in (("r2", "L1_nested_selection_r2.csv"), ("r3", "L1_nested_selection.csv")):
        txt = pd.read_csv(oof / f)
        assert (hid.idx.to_numpy() == txt.idx.to_numpy()).all() and (hid.y.to_numpy() == txt.y.to_numpy()).all()
        assert ((hid.score >= 0).astype(float) == hid.pred).all() and ((txt.score >= 0).astype(float) == txt.pred).all()
        out[tag] = cv.paired_compare(hid, txt, 0.0, 0.0)
        out[tag]["n_rows"] = int(len(hid))
        out[tag]["n_families"] = int(hid.family.nunique())
    from sklearn.metrics import balanced_accuracy_score as bas
    out["check_balanced_accuracy"] = {
        "hidden": float(bas(hid.y, hid.pred)),
        "text_r2": float(bas(pd.read_csv(oof / "L1_nested_selection_r2.csv").y, pd.read_csv(oof / "L1_nested_selection_r2.csv").pred)),
        "text_r3": float(bas(pd.read_csv(oof / "L1_nested_selection.csv").y, pd.read_csv(oof / "L1_nested_selection.csv").pred))}
    stored = {"hidden": json.loads((RES / "cv_nested_selection.json").read_text())["balanced_accuracy"],
              "text_r2": json.loads((RES / "cv_nested_level1_r2.json").read_text())["balanced_accuracy"],
              "text_r3": json.loads((RES / "cv_nested_level1.json").read_text())["balanced_accuracy"]}
    for k, v in stored.items():
        assert abs(out["check_balanced_accuracy"][k] - v) < 1e-12, (k, out["check_balanced_accuracy"][k], v)
    return out


def counts(df: pd.DataFrame) -> dict:
    trp = set(df[df.source == "train"].pkey)
    sf = df[df.source == "sf"]
    ov = set(sf.pkey) & trp
    ds = df[(df.source == "train") & df.model_id.str.contains("DeepSeek-R1-0528-Qwen3-8B") & df.pkey.isin(ov) & (df.label != "")]
    va = df[df.source == "val"]
    vov = set(va.pkey) & trp
    all_rob = 0
    for p in vov:
        lab = df[(df.source == "train") & (df.pkey == p) & (df.label != "")].label
        all_rob += int(len(lab) > 0 and (lab == "True").all())
    return {"sf_problems": int(sf.pkey.nunique()), "sf_train_overlap": len(ov), "sf_train_overlap_ds_labelled": int(ds.pkey.nunique()),
            "val_problems": int(va.pkey.nunique()), "val_train_overlap": len(vov), "val_train_all_robust": all_rob}


def board() -> dict:
    lb = json.loads((RES / "public_leaderboard.json").read_text(encoding="utf-8"))
    out = {}
    for t in ("main", "small"):
        tr = lb["tracks"][t]
        fs = sorted(tr["field_scores"])
        out[t] = {"n": len(fs), "min": fs[0], "n_at_min": fs.count(fs[0])}
    return out


def main() -> int:
    df = pd.read_csv(RES / "data" / "unified.csv", dtype=str, keep_default_na=False)
    tw = two_way(df)
    npd = nested_paired()
    ct = counts(df)
    bd = board()
    lbm = {}
    for line in (PAPER / "leaderboard_macros.tex").read_text(encoding="utf-8").splitlines():
        if line.startswith("\\newcommand"):
            k = line.split("{\\", 1)[1].split("}", 1)[0]
            lbm[k] = line.rsplit("{", 1)[1].rstrip("}")
    small_board = float(lbm["LBSmallBoard"])

    def pts(x):
        return f"{100 * x:+.1f}"

    def ci(v):
        return f"[{100 * v[0]:+.1f}, {100 * v[1]:+.1f}]"

    m = {
        "CrTwoWayN": str(tw["n"]),
        "CrTwoWayConfigPct": f"{100 * tw['config_after_problem']:.1f}",
        "CrTwoWayProblemPct": f"{100 * tw['problem_after_config']:.1f}",
        "CrTwoWayFullPct": f"{100 * tw['r2_full']:.1f}",
        "CrTwoWayF": f"{tw['F']:.2f}",
        "CrTwoWayDfConfig": str(tw["df_config"]),
        "CrTwoWayDfResid": str(tw["df_resid"]),
        "CrTwoWayP": f"{tw['p']:.2f}",
        "CrNestHidMinusTextRTwoDBal": pts(npd["r2"]["delta_balanced_accuracy"]),
        "CrNestHidMinusTextRTwoDBalCI": ci(npd["r2"]["delta_balanced_accuracy_ci"]),
        "CrNestHidMinusTextRThreeDBal": pts(npd["r3"]["delta_balanced_accuracy"]),
        "CrNestHidMinusTextRThreeDBalCI": ci(npd["r3"]["delta_balanced_accuracy_ci"]),
        "CrSfTrainOverlap": str(ct["sf_train_overlap"]),
        "CrSfTrainOverlapDs": str(ct["sf_train_overlap_ds_labelled"]),
        "CrValTrainOverlap": str(ct["val_train_overlap"]),
        "CrValTrainAllRobust": str(ct["val_train_all_robust"]),
        "CrSmallNAtMin": str(bd["small"]["n_at_min"]),
        "CrSmallBoardIsMin": "yes" if abs(small_board - bd["small"]["min"]) < 1e-9 else "no",
        # added after the independent check (2026-12-01): magnitudes for "scores X points below", board medians in %
        "CrNestHidBelowTextRTwo": f"{abs(100 * npd['r2']['delta_balanced_accuracy']):.1f}",
        "CrNestHidBelowTextRThree": f"{abs(100 * npd['r3']['delta_balanced_accuracy']):.1f}",
        "CrMainMedianPct": f"{100 * float(np.median(json.loads((RES / 'public_leaderboard.json').read_text(encoding='utf-8'))['tracks']['main']['field_scores'])):.0f}",
        "CrSmallMedianPct": f"{100 * float(np.median(json.loads((RES / 'public_leaderboard.json').read_text(encoding='utf-8'))['tracks']['small']['field_scores'])):.0f}",
    }
    rec = {"two_way": tw, "nested_paired": npd, "counts": ct, "board": bd, "macros": m}
    (RES / "cr1201_macros_record.json").write_text(json.dumps(rec, indent=2, default=float), encoding="utf-8")
    OUT.write_text("% generated by paper/make_macros_cr1201.py from stored records; do not edit\n" +
                   "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()), encoding="utf-8")
    for k, v in m.items():
        print(k, v)
    print(json.dumps({"two_way": tw, "counts": ct, "board": bd}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
