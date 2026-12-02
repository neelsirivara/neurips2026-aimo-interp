"""Round 4 evaluation: perturbation-consistency features vs the shipped text model.

Pre-registered in ``results/round4/PREREG.md``.  Reads the raw Mac records synced into
``results/round4/raw/*.jsonl`` (one line per (model, problem)), turns them into features with
``aimo_robust.consistency.problem_features`` and evaluates

  E1  DeepSeek-R1-0528-Qwen3-8B on the 137 MATH problems (leave-one-problem-out),
  E2  the 43 labelled small-model competition rows (leave-one-family-out, nested stacking),

with 95% cluster-bootstrap CIs (2000 resamples, SEED) and paired differences.

Usage: python -I r4_eval.py [--t-max 512]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold

import cv as cvmod
from aimo_robust.consistency import problem_features
from aimo_robust.model import standardise_fit
from aimo_robust.textfeat import CharNgramTfidf, length_feature_matrix
from common import RESULTS, SEED, dump_json

warnings.filterwarnings("ignore")

R4 = RESULTS / "round4"
RAW = R4 / "raw"
SMALL = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
DEEPSEEK = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
CONS6 = ["c0_agree", "c128_agree", "c512_agree", "c512_maj_share", "c512_lp_orig", "c512_dlp"]
CONS0 = ["c0_agree", "c0_maj_share", "c0_lp_orig", "c0_dlp"]
SHIPPED = "L1c_tfidf4000_train+sf_C30"
SHIPPED_SPEC = cvmod.Spec(SHIPPED, ("tfidf",), aux=("sf",), intercepts=False, grid=(30.0,), tfidf_max_features=4000)
N_BOOT = 2000


# ----------------------------------------------------------------------------- data
def load_features(t_max: int) -> pd.DataFrame:
    rows = {}
    meta = {}
    for f in sorted(RAW.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(d["settings"]["t_max"]) != t_max:
                continue
            feats = problem_features(d["record"])
            key = (d["model_id"], d["pkey"])
            rows[key] = dict(model_id=d["model_id"], pkey=d["pkey"], **feats)
            meta[key] = dict(seconds_unit=d["record"]["seconds_unit"], seconds_gen=d["record"]["seconds_gen"],
                             gen_tokens_unit=d["record"]["gen_tokens_unit"],
                             n_problems_unit=d["record"]["n_problems_unit"])
    F = pd.DataFrame(list(rows.values()))
    M = pd.DataFrame([dict(model_id=k[0], pkey=k[1], **v) for k, v in meta.items()])
    return F, M


class LR:
    """median-impute -> standardise -> L2 logistic (balanced); scores are logits (higher = robust)."""

    def __init__(self, C: float = 0.1):
        self.C = C

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        X = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = standardise_fit(X)
        self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000, solver="lbfgs")
        self.lr.fit((X - self.mu) / self.sd, y)
        return self

    def decision(self, X):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isnan(X), self.med, X)
        return self.lr.decision_function((X - self.mu) / self.sd)


def text_fit_score(train_texts, y_train, test_texts, C=30.0):
    tf = CharNgramTfidf(2, 4, 2, 4000).fit(sorted(set(train_texts)))
    Xa, Xb = tf.transform(train_texts), tf.transform(test_texts)
    mu, sd = standardise_fit(Xa)
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="lbfgs").fit((Xa - mu) / sd, y_train)
    return lr.decision_function((Xb - mu) / sd)


# --------------------------------------------------------------------------- metrics
def ev(scores, y, fam, thr=0.0):
    r = cvmod.evaluate(np.asarray(scores, float), np.asarray(y, float), np.asarray(fam), thr, n_boot=N_BOOT)
    return r


def paired(sa, sb, y, fam, thr_a=0.0, thr_b=0.0):
    sa, sb, y, fam = map(np.asarray, (sa, sb, y, fam))
    rng = np.random.default_rng(SEED)
    fams = np.unique(fam)
    idx_by = {f: np.where(fam == f)[0] for f in fams}
    pa, pb = (sa >= thr_a).astype(float), (sb >= thr_b).astype(float)
    ca, cb = pa == y, pb == y
    d_auc, d_bal, d_acc = [], [], []
    for _ in range(N_BOOT):
        pick = rng.choice(fams, size=len(fams), replace=True)
        idx = np.concatenate([idx_by[f] for f in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        d_auc.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
        d_bal.append(balanced_accuracy_score(y[idx], pa[idx]) - balanced_accuracy_score(y[idx], pb[idx]))
        d_acc.append(ca[idx].mean() - cb[idx].mean())
    from math import comb
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n) if n > 0 else 1.0
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"delta_auroc": float(roc_auc_score(y, sa) - roc_auc_score(y, sb)), "delta_auroc_ci": ci(d_auc),
            "delta_balanced_accuracy": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "delta_balanced_accuracy_ci": ci(d_bal),
            "delta_accuracy": float(ca.mean() - cb.mean()), "delta_accuracy_ci": ci(d_acc),
            "mcnemar_a_right_b_wrong": n01, "mcnemar_a_wrong_b_right": n10, "mcnemar_exact_p": float(p),
            "n": int(len(y)), "n_families": int(len(fams))}


def single_feature_aurocs(F: pd.DataFrame, y: np.ndarray) -> dict:
    out = {}
    for c in F.columns:
        v = F[c].values.astype(float)
        m = ~np.isnan(v)
        if m.sum() > 5 and len(np.unique(y[m])) == 2 and np.nanstd(v) > 0:
            out[c] = float(roc_auc_score(y[m], v[m]))
    return out


# ------------------------------------------------------------------------------- E1
def run_e1(df: pd.DataFrame, F: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    m = df[(df.source == "math") & df.y.notna()].copy()
    fd = F[F.model_id == DEEPSEEK].set_index("pkey")
    m = m[m.pkey.isin(fd.index)].reset_index(drop=True)
    n = len(m)
    y = m.y.values.astype(int)
    fam = m.pkey.values
    X6 = fd.loc[m.pkey, CONS6].values.astype(float)
    X0 = fd.loc[m.pkey, CONS0].values.astype(float)
    L = length_feature_matrix(m.problem.tolist())
    texts = m.problem.tolist()
    s = {k: np.zeros(n) for k in ("len", "text", "cons", "cons0", "combined")}
    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
    t0 = time.time()
    for i in range(n):
        tr = np.array([j for j in range(n) if j != i])
        s["len"][i] = LR(C=0.1).fit(L[tr], y[tr]).decision(L[[i]])[0]
        s["text"][i] = text_fit_score([texts[j] for j in tr], y[tr], [texts[i]])[0]
        s["cons"][i] = LR(0.1).fit(X6[tr], y[tr]).decision(X6[[i]])[0]
        s["cons0"][i] = LR(0.1).fit(X0[tr], y[tr]).decision(X0[[i]])[0]
        # stacked: inner 10-fold text logits for the training rows
        inner = np.zeros(len(tr))
        for a, b in kf.split(tr):
            inner[b] = text_fit_score([texts[tr[j]] for j in a], y[tr[a]], [texts[tr[j]] for j in b])
        Z = np.column_stack([inner, X6[tr]])
        s["combined"][i] = LR(0.1).fit(Z, y[tr]).decision(np.column_stack([[s["text"][i]], X6[[i]]]))[0]
    s1 = fd.loc[m.pkey, "c512_agree"].values.astype(float)
    res = {"n": n, "n_robust": int(y.sum()), "seconds": round(time.time() - t0, 1),
           "arms": {"length": ev(s["len"], y, fam), "text_in_domain": ev(s["text"], y, fam),
                    "S1_c512_agree": ev(s1, y, fam, 0.5), "S1_c0_agree": ev(fd.loc[m.pkey, "c0_agree"].values, y, fam, 0.5),
                    "S1_c128_agree": ev(fd.loc[m.pkey, "c128_agree"].values, y, fam, 0.5),
                    "CONS": ev(s["cons"], y, fam), "CONS0": ev(s["cons0"], y, fam),
                    "COMBINED": ev(s["combined"], y, fam)},
           "paired": {"CONS_minus_length": paired(s["cons"], s["len"], y, fam),
                      "CONS_minus_text": paired(s["cons"], s["text"], y, fam),
                      "COMBINED_minus_text": paired(s["combined"], s["text"], y, fam),
                      "CONS0_minus_length": paired(s["cons0"], s["len"], y, fam)},
           "single_feature_auroc_descriptive": single_feature_aurocs(fd.loc[m.pkey].drop(columns=["model_id"]), y)}
    res["length_diagnostic_descriptive"] = length_diagnostic(m.problem.tolist(), fd.loc[m.pkey], y)
    oof = pd.DataFrame({"pkey": m.pkey, "y": y, **{f"s_{k}": v for k, v in s.items()}, "s1_c512_agree": s1})
    return res, oof


# ------------------------------------------------------------------------------- E2
def run_e2(df: pd.DataFrame, F: pd.DataFrame, e1_fit: tuple[np.ndarray, np.ndarray] | None) -> tuple[dict, pd.DataFrame]:
    ev_all = df[df.source.eq("train") & df.y.notna()].copy()
    oof_txt = pd.read_csv(cvmod.oof_file(cvmod.OOF_DIR, SHIPPED)).set_index("idx")
    ev_all["s_text"] = oof_txt.loc[ev_all.index, "score"].values
    fk = F.set_index(["model_id", "pkey"])
    has = [(mid, k) in fk.index for mid, k in zip(ev_all.model_id, ev_all.pkey)]
    ev_all["has_cons"] = has
    sm = ev_all[ev_all.model_id.isin(SMALL) & ev_all.has_cons].copy()
    X6 = np.stack([fk.loc[(mid, k), CONS6].values.astype(float) for mid, k in zip(sm.model_id, sm.pkey)])
    X0 = np.stack([fk.loc[(mid, k), CONS0].values.astype(float) for mid, k in zip(sm.model_id, sm.pkey)])
    y = sm.y.values.astype(int)
    fam = sm.family.values
    n = len(sm)
    feats = cvmod.Features(df)
    tr_all = cvmod.training_rows(df, SHIPPED_SPEC)

    def text_scores(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        Xa, Xb, _ = cvmod.build_design(train, test, SHIPPED_SPEC, feats)
        est = cvmod.make_estimator(SHIPPED_SPEC, 30.0).fit(Xa, cvmod.target(train, SHIPPED_SPEC))
        return cvmod.scores_from(est, Xb, SHIPPED_SPEC)

    s_cons, s_cons0, s_comb, s_text_re = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    t0 = time.time()
    for Fo in sorted(np.unique(fam)):
        te = np.where(fam == Fo)[0]
        trn = np.where(fam != Fo)[0]
        s_cons[te] = LR(0.1).fit(X6[trn], y[trn]).decision(X6[te])
        s_cons0[te] = LR(0.1).fit(X0[trn], y[trn]).decision(X0[te])
        # nested text logits for the stacker's training rows
        tr_out = tr_all[tr_all.family != Fo]
        inner = np.zeros(len(trn))
        for G in sorted(np.unique(fam[trn])):
            pos = np.where(fam[trn] == G)[0]
            inner[pos] = text_scores(tr_out[tr_out.family != G], sm.iloc[trn[pos]])
        s_text_re[te] = text_scores(tr_out, sm.iloc[te])
        Z = np.column_stack([inner, X6[trn]])
        s_comb[te] = LR(0.1).fit(Z, y[trn]).decision(np.column_stack([s_text_re[te], X6[te]]))
    s_text = sm.s_text.values
    s1 = X6[:, CONS6.index("c512_agree")]
    res = {"n": n, "n_robust": int(y.sum()), "n_families": int(len(np.unique(fam))),
           "rows_per_model": sm.model_id.value_counts().to_dict(), "seconds": round(time.time() - t0, 1),
           "max_abs_text_recompute_diff": float(np.max(np.abs(s_text_re - s_text))),
           "arms": {"text_shipped": ev(s_text, y, fam), "S1_c512_agree": ev(s1, y, fam, 0.5),
                    "S1_c0_agree": ev(X6[:, 0], y, fam, 0.5), "S1_c128_agree": ev(X6[:, 1], y, fam, 0.5),
                    "CONS": ev(s_cons, y, fam), "CONS0": ev(s_cons0, y, fam), "COMBINED": ev(s_comb, y, fam)},
           "paired": {"COMBINED_minus_text": paired(s_comb, s_text, y, fam),
                      "CONS_minus_text": paired(s_cons, s_text, y, fam)},
           "single_feature_auroc_descriptive": single_feature_aurocs(
               pd.DataFrame(np.stack([fk.loc[(mid, k)].values.astype(float) for mid, k in zip(sm.model_id, sm.pkey)]),
                            columns=fk.columns), y)}
    if e1_fit is not None:
        Xm, ym = e1_fit
        s_cm = LR(0.1).fit(Xm, ym).decision(X6)
        res["arms"]["CONS_MATH_zero_shot"] = ev(s_cm, y, fam)
        res["paired"]["CONS_MATH_minus_text"] = paired(s_cm, s_text, y, fam)
    else:
        s_cm = np.full(n, np.nan)
    per_model = {}
    for mid in SMALL:
        mm = sm.model_id.values == mid
        if mm.sum() >= 4 and len(np.unique(y[mm])) == 2:
            per_model[mid] = {"n": int(mm.sum()), "auroc_text": float(roc_auc_score(y[mm], s_text[mm])),
                              "auroc_S1": float(roc_auc_score(y[mm], s1[mm])),
                              "auroc_CONS": float(roc_auc_score(y[mm], s_cons[mm])),
                              "auroc_COMBINED": float(roc_auc_score(y[mm], s_comb[mm]))}
    res["per_model_descriptive"] = per_model
    Fsm = pd.DataFrame(np.stack([fk.loc[(mid, k)].values.astype(float) for mid, k in zip(sm.model_id, sm.pkey)]),
                       columns=fk.columns)
    res["length_diagnostic_descriptive"] = length_diagnostic(sm.problem.tolist(), Fsm, y)
    # 80-row view: gpt-oss (and any row without features) keep the text score in both arms
    full = ev_all.copy()
    full["s_comb80"] = full.s_text
    full.loc[sm.index, "s_comb80"] = s_comb
    res["rows80"] = {"text_shipped": ev(full.s_text.values, full.y.values, full.family.values),
                     "COMBINED_small_text_gptoss": ev(full.s_comb80.values, full.y.values, full.family.values),
                     "paired": paired(full.s_comb80.values, full.s_text.values, full.y.values, full.family.values)}
    oof = pd.DataFrame({"idx": sm.index, "model_id": sm.model_id.values, "pkey": sm.pkey.values, "family": fam, "y": y,
                        "s_text": s_text, "s1_c512_agree": s1, "s_cons": s_cons, "s_cons0": s_cons0,
                        "s_combined": s_comb, "s_cons_math": s_cm})
    return res, oof


def panel_diagnostic(df: pd.DataFrame, F: pd.DataFrame) -> dict:
    """gpt-oss rows: mean over the small models' c512_agree on the same problem (never shipped)."""
    evr = df[df.source.eq("train") & df.y.notna() & df.model_id.eq("openai/gpt-oss-120b")]
    pan = F[F.model_id.isin(SMALL)].groupby("pkey")[["c0_agree", "c512_agree"]].mean()
    evr = evr[evr.pkey.isin(pan.index)]
    if len(evr) < 8 or evr.y.nunique() < 2:
        return {"n": int(len(evr)), "note": "too few rows"}
    out = {"n": int(len(evr))}
    for c in ("c0_agree", "c512_agree"):
        out[f"auroc_panel_{c}"] = float(roc_auc_score(evr.y.values, pan.loc[evr.pkey, c].values))
    out["n_models_per_problem_mean"] = float(F[F.model_id.isin(SMALL)].groupby("pkey").size().loc[evr.pkey].mean())
    return out


def length_diagnostic(problems: list[str], F: pd.DataFrame, y: np.ndarray) -> dict:
    """Descriptive: how much of each consistency feature is problem length (log chars), and its AUROC within
    length tertiles (tertiles with a single class are skipped)."""
    from scipy.stats import spearmanr
    L = np.log1p(np.asarray([len(p) for p in problems], dtype=float))
    out = {"auroc_length_logchars": float(roc_auc_score(y, L))}
    t = pd.qcut(L, 3, labels=False, duplicates="drop")
    for c in ("c0_agree", "c512_agree", "c512_lp_orig", "c512_dlp", "c0_lp_orig"):
        v = F[c].values.astype(float)
        out[f"spearman_{c}_loglen"] = float(spearmanr(v, L, nan_policy="omit")[0])
        tert = {}
        for k in sorted(np.unique(t)):
            sel = t == k
            if 0 < y[sel].sum() < sel.sum():
                tert[str(int(k))] = {"n": int(sel.sum()), "n_robust": int(y[sel].sum()),
                                     "auroc": float(roc_auc_score(y[sel], v[sel]))}
        out[f"tertiles_{c}"] = tert
    return out


def perturbation_stats(df: pd.DataFrame) -> dict:
    """How often each family leaves the text unchanged (such variants are dropped), per problem source."""
    from aimo_robust.perturb import FAMILIES, make_variants
    out = {}
    for src in ("math", "train"):
        probs = df[df.source == src].drop_duplicates("pkey").problem.tolist()
        noop = {f: 0 for f in FAMILIES}
        var_rename = 0
        for p in probs:
            for v in make_variants(p)[1:]:
                noop[v["name"]] += int(v["text"] == p)
                var_rename += int(v["name"] == "rename" and bool(v["var_map"]))
        out[src] = {"n_problems": len(probs), "noop_frac": {f: noop[f] / len(probs) for f in FAMILIES},
                    "rename_variable_frac": var_rename / len(probs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-max", type=int, default=512)
    ap.add_argument("--skip-e1", action="store_true")
    ap.add_argument("--skip-e2", action="store_true")
    ap.add_argument("--out", default="r4_eval.json")
    args = ap.parse_args()
    df = cvmod.load_rows()
    F, M = load_features(args.t_max)
    out = {"prereg": "results/round4/PREREG.md", "t_max": args.t_max, "n_feature_rows": int(len(F)),
           "feature_rows_per_model": F.model_id.value_counts().to_dict() if len(F) else {}}
    out["perturbation_stats"] = perturbation_stats(df)
    e1_fit = None
    if not args.skip_e1 and (F.model_id == DEEPSEEK).any():
        r1, oof1 = run_e1(df, F)
        out["E1_math_deepseek"] = r1
        oof1.to_csv(R4 / "oof_e1_math.csv", index=False)
        fd = F[F.model_id == DEEPSEEK].set_index("pkey")
        mm = df[(df.source == "math") & df.y.notna() & df.pkey.isin(fd.index)]
        e1_fit = (fd.loc[mm.pkey, CONS6].values.astype(float), mm.y.values.astype(int))
    if not args.skip_e2 and F.model_id.isin(SMALL).any():
        r2, oof2 = run_e2(df, F, e1_fit)
        out["E2_aimo_small"] = r2
        oof2.to_csv(R4 / "oof_e2_aimo.csv", index=False)
        out["panel_gptoss_diagnostic"] = panel_diagnostic(df, F)
    if len(M):
        M.to_csv(R4 / "timing_units.csv", index=False)
    dump_json(out, R4 / args.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("E1_math_deepseek", "E2_aimo_small")}, indent=1))


if __name__ == "__main__":
    main()
