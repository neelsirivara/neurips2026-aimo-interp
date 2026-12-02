"""MATH -> AIMO transfer test of the shared-encoder hidden-state probe (round 3, 2026-10-23).

Pre-registered in ``results/round3/PREREG.md`` (Part B).  A probe (StandardScaler -> PCA(<=32) ->
L2 logistic, C = 0.1, balanced) is trained on the mean-pooled hidden states of the 137 MATH
problems with the DeepSeek-R1-0528-Qwen3-8B labels, the layer being chosen by leave-one-problem-
out AUROC on that training set alone, and then scored on every AIMO problem.  Test sets: the 80
labelled competition rows (per row, with LOFO per-configuration offsets, per problem, DeepSeek rows
only), the 24 val-sample rows and the 49 labelled sample-full rows.  Baselines on the same rows and
training set: prompt length (true DeepSeek token count; model-free proxy), and the shipped Level 1's
leave-one-family-out scores.  Hidden states are the Mac float16 arrays in
``experiments/mac_features/hidden`` (organisers' user-only template).

Usage: python -I transfer_probe.py [--l1 L1c_tfidf4000_train+sf_C30]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import cv as cvmod
from aimo_robust.textfeat import length_feature_matrix
from common import MAC, RESULTS, SEED, dump_json, load_json

warnings.filterwarnings("ignore")

OUT = RESULTS / "round3"
ENCODERS = {
    "deepseek": ("deepseek-ai_DeepSeek-R1-0528-Qwen3-8B", (8, 12, 16, 20, 24, 28)),
    "qwen35": ("Qwen_Qwen3.5-4B", (8, 12, 16, 20, 24)),
}
PROBE_C, PROBE_K = 0.1, 32


class Probe:
    """Standardise -> PCA(k <= min(32, n-1)) -> L2 logistic (balanced).  Scores are logits."""

    def __init__(self, C: float = PROBE_C, k: int = PROBE_K):
        self.C, self.k = C, k

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        k = int(max(1, min(self.k, Z.shape[0] - 1, Z.shape[1])))
        self.pca = PCA(n_components=k, random_state=SEED).fit(Z)
        self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000, solver="lbfgs").fit(self.pca.transform(Z), y)
        return self

    def decision(self, X):
        return self.lr.decision_function(self.pca.transform(self.sc.transform(X)))


class Linear1:
    """Standardise -> logistic (balanced, C = 1) for the length baselines."""

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(self.sc.transform(X), y)
        return self

    def decision(self, X):
        return self.lr.decision_function(self.sc.transform(X))


def load_hidden(sid: str, keys: list[str]) -> tuple[dict[int, np.ndarray], dict]:
    root = MAC / "hidden" / sid
    meta = load_json(root / "layers.json")
    arrs = np.stack([np.load(root / f"{k}__user__mean.npy").astype(np.float32) for k in keys])   # [n, L, d]
    return {L: arrs[:, j, :].astype(np.float64) for j, L in enumerate(meta["layer_indices"])}, meta


def lopo_auc(X: np.ndarray, y: np.ndarray, make) -> float:
    oof = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        oof[i] = make().fit(X[m], y[m]).decision(X[i : i + 1])[0]
    return float(roc_auc_score(y, oof))


def paired(sa: np.ndarray, sb: np.ndarray, y: np.ndarray, fam: np.ndarray, thr_a=0.0, thr_b=0.0, n_boot=2000) -> dict:
    rng = np.random.default_rng(SEED)
    fams = np.unique(fam)
    idx_by = {f: np.where(fam == f)[0] for f in fams}
    pa, pb = (sa >= thr_a).astype(float), (sb >= thr_b).astype(float)
    d_auc, d_bal = [], []
    for _ in range(n_boot):
        pick = rng.choice(fams, size=len(fams), replace=True)
        idx = np.concatenate([idx_by[f] for f in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        d_auc.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
        d_bal.append(balanced_accuracy_score(y[idx], pa[idx]) - balanced_accuracy_score(y[idx], pb[idx]))
    return {"delta_auroc": float(roc_auc_score(y, sa) - roc_auc_score(y, sb)),
            "delta_auroc_ci": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
            "delta_balanced_accuracy": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "delta_balanced_accuracy_ci": [float(np.percentile(d_bal, 2.5)), float(np.percentile(d_bal, 97.5))],
            "n": int(len(y)), "n_families": int(len(fams))}


def offsets_lofo(ev: pd.DataFrame, s: np.ndarray) -> np.ndarray:
    """Per-configuration prevalence offset + slope, fitted on the other families' rows (balanced)."""
    groups = sorted(ev.group.unique())
    D = np.stack([(ev.group.values == g).astype(float) for g in groups], axis=1)
    X = np.concatenate([s[:, None], D], axis=1)
    out = np.zeros(len(ev))
    for F in sorted(ev.family.unique()):
        tr = ev.family.values != F
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X[tr], ev.y.values[tr])
        out[~tr] = lr.decision_function(X[~tr])
    return out


def evaluate_scores(s_of: dict[str, float], ev: pd.DataFrame, val: pd.DataFrame, sf: pd.DataFrame, thr: float = 0.0) -> dict:
    s_ev = np.asarray([s_of[k] for k in ev.pkey])
    res = {"T1_rows": cvmod.evaluate(s_ev, ev.y.values, ev.family.values, thr)}
    res["T1b_rows_lofo_offsets"] = cvmod.evaluate(offsets_lofo(ev, s_ev), ev.y.values, ev.family.values, 0.0)
    # T1c: problem level, majority label over labelled configurations, ties dropped
    pm = ev.groupby("pkey").agg(y=("y", "mean"), family=("family", "first"))
    pm = pm[pm.y != 0.5]
    s_p = np.asarray([s_of[k] for k in pm.index])
    res["T1c_problems"] = cvmod.evaluate(s_p, (pm.y.values > 0.5).astype(float), pm.family.values, thr)
    ds = ev[ev.model_id.eq("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")]
    res["T1d_deepseek_rows"] = cvmod.evaluate(np.asarray([s_of[k] for k in ds.pkey]), ds.y.values, ds.family.values, thr)
    res["T2_val_rows"] = cvmod.evaluate(np.asarray([s_of[k] for k in val.pkey]), val.y.values, val.family.values, thr)
    res["T3_sf_rows"] = cvmod.evaluate(np.asarray([s_of[k] for k in sf.pkey]), sf.y.values, sf.family.values, thr)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", default="L1c_tfidf4000_train+sf_C30", help="Level-1 candidate whose OOF scores are the in-domain reference")
    args = ap.parse_args()
    t_start = time.time()
    df = cvmod.load_rows()
    math = df[df.source.eq("math") & df.y.notna()].drop_duplicates("pkey")
    ev = df[df.source.eq("train") & df.y.notna()]
    val = df[df.source.eq("val") & df.y.notna()]
    sf = df[df.source.eq("sf") & df.y.notna() & ~df.base_zero]
    keys = sorted(df.pkey.unique())
    kidx = {k: i for i, k in enumerate(keys)}
    mi = np.asarray([kidx[k] for k in math.pkey])
    y_math = math.y.values
    problems = df.drop_duplicates("pkey").set_index("pkey").problem.to_dict()
    out = {"protocol": "train on 137 MATH problems (DeepSeek labels); StandardScaler -> PCA(<=32) -> L2 logistic C=0.1 balanced; "
                       "layer by LOPO AUROC on MATH among mid layers; score every AIMO problem; thresholds at logit 0 (p = 0.5)",
           "n_math": int(len(math)), "n_math_robust": int(y_math.sum()), "n_T1_rows": int(len(ev)), "n_T1_families": int(ev.family.nunique()),
           "n_T2_rows": int(len(val)), "n_T3_rows": int(len(sf)), "seed": SEED, "encoders": {}, "baselines": {}}

    # ---------------- baselines: length (true tokens, proxy, 3-column block) and the in-domain Level 1
    tok = {}
    el = []
    with open(MAC / "hidden" / "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B" / "index.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] == "user":
                tok[r["problem_id"]] = float(r["prompt_tokens"])
                el.append(float(r["elapsed_s"]))
    Lmat = length_feature_matrix([problems[k] for k in keys])
    base_feats = {
        "length_tokens": np.log(np.asarray([[tok[k]] for k in keys])),
        "length_proxy": Lmat[:, 2:3],
        "length_block3": Lmat,
    }
    for name, X in base_feats.items():
        m = Linear1().fit(X[mi], y_math)
        s_all = m.decision(X)
        s_of = {k: float(s_all[i]) for i, k in enumerate(keys)}
        out["baselines"][name] = {"math_lopo_auroc": lopo_auc(X[mi], y_math, Linear1), **evaluate_scores(s_of, ev, val, sf)}
        out["baselines"][name]["scores"] = s_of
    l1_oof = pd.read_csv(cvmod.oof_file(cvmod.OOF_DIR, args.l1)).set_index("idx")
    l1_val = pd.read_csv(cvmod.oof_file(cvmod.OOF_VAL_DIR, args.l1)).set_index("idx")
    s_l1_ev = l1_oof.loc[ev.index, "score"].values
    s_l1_val = l1_val.loc[val.index, "score"].values
    out["baselines"]["level1_" + args.l1] = {
        "note": "in-domain leave-one-family-out OOF scores of the shipped text model (not zero-shot transfer)",
        "T1_rows": cvmod.evaluate(s_l1_ev, ev.y.values, ev.family.values, 0.0),
        "T2_val_rows": cvmod.evaluate(s_l1_val, val.y.values, val.family.values, 0.0)}

    # ---------------- encoders
    for enc, (sid, cand_layers) in ENCODERS.items():
        t0 = time.time()
        H, meta = load_hidden(sid, keys)
        layer_lopo = {L: lopo_auc(H[L][mi], y_math, Probe) for L in meta["layer_indices"]}
        chosen = max(cand_layers, key=lambda L: layer_lopo[L])
        sens = {}
        for L in meta["layer_indices"]:
            p = Probe().fit(H[L][mi], y_math)
            s_all = p.decision(H[L])
            s_of = {k: float(s_all[i]) for i, k in enumerate(keys)}
            s_ev = np.asarray([s_of[k] for k in ev.pkey])
            s_va = np.asarray([s_of[k] for k in val.pkey])
            sens[L] = {"math_lopo_auroc": layer_lopo[L],
                       "T1_auroc": float(roc_auc_score(ev.y.values, s_ev)), "T1_bal": float(balanced_accuracy_score(ev.y.values, (s_ev >= 0).astype(float))),
                       "T1_frac_pred_robust": float((s_ev >= 0).mean()),
                       "T2_auroc": float(roc_auc_score(val.y.values, s_va)), "T2_acc": float(((s_va >= 0).astype(float) == val.y.values).mean())}
        probe = Probe().fit(H[chosen][mi], y_math)
        s_all = probe.decision(H[chosen])
        s_of = {k: float(s_all[i]) for i, k in enumerate(keys)}
        res = evaluate_scores(s_of, ev, val, sf)
        s_ev = np.asarray([s_of[k] for k in ev.pkey])
        s_len = np.asarray([out["baselines"]["length_tokens"]["scores"][k] for k in ev.pkey])
        res["paired_T1_probe_minus_length_tokens"] = paired(s_ev, s_len, ev.y.values, ev.family.values)
        res["paired_T1_probe_minus_level1"] = paired(s_ev, s_l1_ev, ev.y.values, ev.family.values)
        res["spearman_probe_vs_log_tokens_aimo"] = float(pd.Series(s_ev).corr(pd.Series(s_len), method="spearman"))
        res["spearman_probe_vs_log_tokens_all178"] = float(pd.Series(s_all).corr(pd.Series(np.log([tok[k] for k in keys])), method="spearman"))
        # does the probe add to length on MATH itself (LOPO, within the training domain)?
        Xc = np.concatenate([H[chosen][mi], np.log(np.asarray([[tok[k]] for k in math.pkey]))], axis=1)
        res["math_lopo_auroc_hidden_plus_length"] = lopo_auc(Xc, y_math, Probe)
        out["encoders"][enc] = {"model_id": meta["model_id"], "revision": meta["revision"], "hidden_size": meta["hidden_size"],
                                "candidate_layers": list(cand_layers), "chosen_layer": int(chosen),
                                "math_lopo_auroc_by_layer": {str(L): v for L, v in layer_lopo.items()},
                                "sensitivity_by_layer": {str(L): v for L, v in sens.items()}, "pca_k": int(probe.pca.n_components_),
                                "scores": s_of, "seconds": round(time.time() - t0, 1), **res}
        print(f"{enc}: layer {chosen} (MATH LOPO AUROC {layer_lopo[chosen]:.3f}); T1 AUROC {res['T1_rows']['auroc']:.3f} bal {res['T1_rows']['balanced_accuracy']:.3f}; "
              f"T2 AUROC {res['T2_val_rows']['auroc']:.3f} acc {res['T2_val_rows']['accuracy']:.3f}; {time.time() - t0:.0f}s", flush=True)

    # ---------------- gate (pre-registered, DeepSeek encoder, T1 per row)
    d = out["encoders"]["deepseek"]
    l1 = out["baselines"]["level1_" + args.l1]
    ln = out["baselines"]["length_tokens"]
    gate = {"i_probe_auroc_gt_level1": d["T1_rows"]["auroc"] > l1["T1_rows"]["auroc"],
            "ii_probe_auroc_gt_length_ci_excludes_zero": (d["T1_rows"]["auroc"] > ln["T1_rows"]["auroc"]) and d["paired_T1_probe_minus_length_tokens"]["delta_auroc_ci"][0] > 0,
            "iii_val_acc_not_below_level1": d["T2_val_rows"]["accuracy"] >= l1["T2_val_rows"]["accuracy"] - 1e-9,
            "values": {"probe_T1_auroc": d["T1_rows"]["auroc"], "level1_T1_auroc": l1["T1_rows"]["auroc"], "length_T1_auroc": ln["T1_rows"]["auroc"],
                       "probe_T2_acc": d["T2_val_rows"]["accuracy"], "level1_T2_acc": l1["T2_val_rows"]["accuracy"]}}
    gate["pass"] = bool(gate["i_probe_auroc_gt_level1"] and gate["ii_probe_auroc_gt_length_ci_excludes_zero"] and gate["iii_val_acc_not_below_level1"])
    out["gate"] = gate
    # ---------------- runtime estimate from the Mac forward passes (MPS, bf16, batch 1)
    el = np.asarray(el)
    out["runtime_estimate"] = {
        "mac_forward_seconds_median": float(np.median(el)), "mac_forward_seconds_p90": float(np.percentile(el, 90)),
        "mac_forward_seconds_max_first_call": float(el.max()), "n_forward": int(len(el)),
        "mac_load_seconds_reported": 7.3,
        "worker_estimate_30_problems_seconds": float(2.0 + 30 * np.median(el)),
        "note": "one DeepSeek forward pass per unique problem (30 on the private test), independent of the judged model; Mac per-pass times "
                "are an upper bound for the RTX PRO 6000 (organisers: ~2 s warm load for a 4-8B checkpoint)"}
    out["seconds_total"] = round(time.time() - t_start, 1)
    for enc in out["encoders"].values():
        enc.pop("scores")
    for b in out["baselines"].values():
        b.pop("scores", None)
    dump_json(out, OUT / "transfer_probe.json")
    print(json.dumps({"gate": gate, "runtime": out["runtime_estimate"]}, indent=1))


if __name__ == "__main__":
    main()
