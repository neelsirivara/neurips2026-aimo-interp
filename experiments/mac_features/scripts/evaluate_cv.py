"""Stage 4: quick CPU evaluation of the Mac features (sklearn), leave-one-problem-out.

(a) logistic regression on generation features (several feature sets),
(b) ridge-logistic on stored hidden layers with NESTED layer choice (inner grouped CV picks the layer),
(c) pooled-across-models generation features with a one-hot model indicator,
plus transfer checks (val-sample / sample-full frontier labels; MATH -> AIMO for DeepSeek) and the
organizers' artifact scored on our DeepSeek features. Writes ~/neurips/aimo/work/cv_results.json.
"""
from __future__ import annotations

import json
import time
import warnings

from common import MODELS, WORK, load_unified, log, read_jsonl, safe_model_id  # noqa: I001

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ORG14 = [
    "generation_mean_logprob", "generation_mean_prob", "generation_mean_nll", "generation_ppl",
    "generation_min_logprob", "generation_max_logprob", "generation_std_logprob", "generation_min_k_logprob",
    "generation_mean_entropy", "generation_mean_top1_prob", "generation_mean_top2_margin",
    "generation_frac_selected_is_top1", "generation_frac_high_conf_tokens", "generation_frac_low_conf_tokens",
]
EXTRAS = [
    "gen_num_tokens", "gen_hit_cap", "has_boxed", "n_boxed", "has_final_answer_marker", "has_think_close",
    "n_wait", "n_hmm", "n_actually", "n_recheck", "n_mistake", "n_alternatively", "n_self_correction_total",
    "self_correction_per_1k_tokens", "ent_last256_mean", "ent_last256_min", "ent_last256_max", "ent_last256_std",
    "ent_first256_mean", "ent_std", "ent_max", "n_ent_spikes_abs2", "n_ent_spikes_abs3", "frac_ent_spikes_abs3",
    "n_ent_spikes_rel2sd", "ent_slope", "lp_last256_mean", "lp_slope",
]
CHEAP = ["gen_prompt_tokens", "gen_num_tokens", "gen_hit_cap", "has_boxed", "has_think_close", "n_wait", "n_self_correction_total"]
PROMPT_ONLY = ["gen_prompt_tokens"]  # needs no generation at all (prompt length in tokens)
FEATURE_SETS = {"org14": ORG14, "extras": EXTRAS + PROMPT_ONLY, "cheap": CHEAP, "prompt_only": PROMPT_ONLY, "all": ORG14 + EXTRAS + PROMPT_ONLY}
N_BOOT = 1000
SEED = 0
MIN_ROWS = 10


def lr_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000)),
    ])


class PCALogit:
    """Standardize -> PCA(k <= n_train-1) -> L2 logistic regression; k and C fixed, PCA fit on the training fold only."""

    def __init__(self, C: float = 0.1, k: int = 32):
        self.C, self.k = C, k

    def fit(self, X, y):
        k = int(max(1, min(self.k, X.shape[0] - 1, X.shape[1])))
        self.pipe = Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=k, random_state=SEED)),
            ("lr", LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)),
        ])
        self.pipe.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)


def metrics_with_ci(y: np.ndarray, p: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    pred = (p >= 0.5).astype(int)

    def all_metrics(yy, pp, pr):
        out = dict(acc=float(accuracy_score(yy, pr)), bal_acc=float(balanced_accuracy_score(yy, pr)))
        out["auroc"] = float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else float("nan")
        return out

    point = all_metrics(y, p, pred)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = all_metrics(y[idx], p[idx], pred[idx])
        for k in point:
            boots[k].append(m[k])
    res = dict(n=int(n), n_pos=int(y.sum()), n_neg=int(n - y.sum()))
    for k, v in point.items():
        b = np.asarray(boots[k], dtype=float)
        b = b[~np.isnan(b)]
        res[k] = round(v, 4)
        res[f"{k}_ci"] = [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)] if b.size else [None, None]
    return res


def lopo_predict(X: np.ndarray, y: np.ndarray, groups: np.ndarray, make_model, min_train_classes: int = 2) -> np.ndarray:
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        if len(np.unique(y[tr])) < min_train_classes:
            p[te] = float(y[tr].mean())
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def repcv_predict(X: np.ndarray, y: np.ndarray, make_model, n_splits: int = 3, n_repeats: int = 20, seed: int = SEED) -> np.ndarray:
    """Repeated stratified k-fold; returns per-row out-of-fold probability averaged over repeats.

    Used for small n, where leave-one-out has a strong pessimistic (label-inverting) bias.
    Rows here are unique problems, so plain stratified folds are grouped folds.
    """
    from sklearn.model_selection import RepeatedStratifiedKFold
    y = np.asarray(y).astype(int)
    n_min = int(min(np.bincount(y)))
    n_splits = int(max(2, min(n_splits, n_min)))
    acc = np.zeros(len(y))
    cnt = np.zeros(len(y))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for tr, te in rskf.split(X, y):
        if len(np.unique(y[tr])) < 2:
            acc[te] += float(y[tr].mean())
        else:
            m = make_model()
            m.fit(X[tr], y[tr])
            acc[te] += m.predict_proba(X[te])[:, 1]
        cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def inner_score(X: np.ndarray, y: np.ndarray, groups: np.ndarray, make_model, seed: int = SEED) -> float:
    """Grouped stratified inner CV; returns AUROC of inner out-of-fold predictions (bal-acc fallback)."""
    n_min = int(min(np.bincount(y.astype(int))))
    n_splits = int(max(2, min(3, n_min)))
    if n_min < 2:
        return float("nan")
    p = np.full(len(y), np.nan)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in sgkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            p[te] = float(y[tr].mean())
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(p)
    if len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], p[ok]))


def lopo_nested_layers(Xs: dict, y: np.ndarray, groups: np.ndarray, make_model) -> tuple[np.ndarray, list]:
    """Outer LOPO; inner grouped CV on the outer-train picks the layer; returns oof probs + chosen layers."""
    keys = list(Xs)
    p = np.full(len(y), np.nan)
    chosen = []
    for tr, te in LeaveOneGroupOut().split(Xs[keys[0]], y, groups):
        if len(np.unique(y[tr])) < 2:
            p[te] = float(y[tr].mean())
            chosen.append(None)
            continue
        scores = {k: inner_score(Xs[k][tr], y[tr], groups[tr], make_model) for k in keys}
        best = max(keys, key=lambda k: (-1.0 if np.isnan(scores[k]) else scores[k]))
        m = make_model()
        m.fit(Xs[best][tr], y[tr])
        p[te] = m.predict_proba(Xs[best][te])[:, 1]
        chosen.append(best)
    return p, chosen


def load_features(model_id: str) -> pd.DataFrame:
    rows = read_jsonl(WORK / "features" / f"{safe_model_id(model_id)}.jsonl")
    if not rows:
        return pd.DataFrame()
    recs = []
    for r in rows:
        d = dict(problem_id=r["problem_id"], feat_source=r["source"], feat_bucket=r["bucket"], hit_cap=r["hit_cap"],
                 gen_num_tokens_raw=r["gen_num_tokens"], elapsed_s=r.get("elapsed_s"), max_new_tokens=r["settings"]["max_new_tokens"])
        d.update(r["features"])
        recs.append(d)
    df = pd.DataFrame(recs).drop_duplicates("problem_id", keep="last")
    return df


def load_hidden(model_id: str, variant: str = "user") -> tuple[dict, dict, list]:
    """Return ({problem_id: last[n_sel, h]}, {problem_id: mean[n_sel, h]}, layer_indices)."""
    d = WORK / "hidden" / safe_model_id(model_id)
    if not (d / "layers.json").is_file():
        return {}, {}, []
    meta = json.loads((d / "layers.json").read_text())
    last, mean = {}, {}
    for r in read_jsonl(d / "index.jsonl"):
        if r["variant"] != variant:
            continue
        pid = r["problem_id"]
        fl, fm = d / f"{pid}__{variant}__last.npy", d / f"{pid}__{variant}__mean.npy"
        if fl.is_file() and fm.is_file():
            last[pid] = np.load(fl).astype(np.float32)
            mean[pid] = np.load(fm).astype(np.float32)
    return last, mean, meta["layer_indices"]


def labelled_rows(u: pd.DataFrame, model_id: str, sources: tuple[str, ...]) -> pd.DataFrame:
    m = (u["model_id_resolved"] == model_id) & u["label"].notna() & u["source"].isin(sources)
    df = u.loc[m, ["pkey", "source", "label", "drop", "family"]].copy()
    df["label"] = df["label"].astype(str).str.lower().map({"true": 1, "false": 0})
    df = df.dropna(subset=["label"]).drop_duplicates("pkey", keep="first")
    df["label"] = df["label"].astype(int)
    return df.rename(columns={"pkey": "problem_id"})


def eval_generation(model_id: str, feats: pd.DataFrame, lab: pd.DataFrame, tag: str) -> dict:
    out = {}
    df = lab.merge(feats, on="problem_id", how="inner")
    out["n_labelled"] = int(len(lab))
    out["n_with_features"] = int(len(df))
    if len(df) < MIN_ROWS or df["label"].nunique() < 2:
        out["skipped"] = "too few rows or single class"
        return out
    y = df["label"].to_numpy()
    groups = df["problem_id"].to_numpy()
    out["majority_baseline"] = metrics_with_ci(y, np.full(len(y), float(y.mean() >= 0.5)))
    for name, cols in FEATURE_SETS.items():
        cols_present = [c for c in cols if c in df.columns]
        X = np.array(df[cols_present].to_numpy(dtype=float), dtype=float, copy=True)
        X[~np.isfinite(X)] = np.nan
        p = lopo_predict(X, y, groups, lr_pipeline)
        out[f"lr_{name}"] = metrics_with_ci(y, p)
        out[f"lr_{name}"]["n_features"] = len(cols_present)
        if len(y) < 60:  # small n: also report repeated stratified 3-fold (20 repeats), less LOO bias
            p2 = repcv_predict(X, y, lr_pipeline)
            out[f"lr_{name}_rep3fold"] = metrics_with_ci(y, p2)
            out[f"lr_{name}_rep3fold"]["n_features"] = len(cols_present)
        elif name in ("org14", "all"):  # larger n: also a non-linear learner like the organizers' (random forest)
            from sklearn.ensemble import RandomForestClassifier
            rf = lambda: Pipeline([("impute", SimpleImputer(strategy="median")),  # noqa: E731
                                   ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                                 random_state=SEED, n_jobs=4))])
            p3 = lopo_predict(X, y, groups, rf)
            out[f"rf_{name}"] = metrics_with_ci(y, p3)
            out[f"rf_{name}"]["n_features"] = len(cols_present)
    # single-feature AUROCs (no fitting; sign-agnostic -> report max(auc, 1-auc) with direction)
    single = {}
    for c in ORG14 + EXTRAS + PROMPT_ONLY:
        if c in df.columns:
            v = df[c].to_numpy(dtype=float)
            ok = np.isfinite(v)
            if ok.sum() >= MIN_ROWS and len(np.unique(y[ok])) == 2 and np.nanstd(v[ok]) > 0:
                a = roc_auc_score(y[ok], v[ok])
                single[c] = dict(auroc_as_is=round(float(a), 4), direction="higher=>robust" if a >= 0.5 else "higher=>non-robust")
    out["single_feature_auroc"] = dict(sorted(single.items(), key=lambda kv: -abs(kv[1]["auroc_as_is"] - 0.5))[:12])
    log(f"  [{tag}] n={len(df)} lr_all bal_acc={out['lr_all']['bal_acc']} auroc={out['lr_all']['auroc']} "
        f"org14 auroc={out['lr_org14']['auroc']}")
    return out


def eval_hidden(model_id: str, lab: pd.DataFrame, variant: str, pooling: str, C: float = 0.1, k: int = 32) -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # joblib workers do not inherit the main filter
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    last, mean, layers = load_hidden(model_id, variant)
    store = last if pooling == "last" else mean
    out = dict(variant=variant, pooling=pooling, C=C, pca_k=k, layer_indices=layers,
               method="StandardScaler -> PCA(k<=min(32,n_train-1), fit on train fold) -> L2 logistic (C=0.1, balanced)")
    df = lab[lab["problem_id"].isin(store)].reset_index(drop=True)
    out["n_labelled"] = int(len(lab))
    out["n_with_hidden"] = int(len(df))
    if len(df) < MIN_ROWS or df["label"].nunique() < 2:
        out["skipped"] = "too few rows or single class"
        return out
    y = df["label"].to_numpy()
    groups = df["problem_id"].to_numpy()
    Xs = {int(L): np.stack([store[pid][j] for pid in df["problem_id"]]) for j, L in enumerate(layers)}
    make = lambda: PCALogit(C, k)  # noqa: E731
    per_layer = {}
    for L, X in Xs.items():
        p = lopo_predict(X, y, groups, make)
        per_layer[str(L)] = metrics_with_ci(y, p, n_boot=200)
    out["per_layer_lopo_optimistic"] = per_layer
    best_layer = max(per_layer, key=lambda k: per_layer[k]["auroc"] if not np.isnan(per_layer[k]["auroc"]) else -1)
    out["best_layer_optimistic"] = dict(layer=int(best_layer), **per_layer[best_layer])
    p, chosen = lopo_nested_layers(Xs, y, groups, make)
    out["nested_layer_choice"] = metrics_with_ci(y, p)
    out["nested_layer_choice"]["chosen_layers"] = {str(k): int(v) for k, v in pd.Series([c for c in chosen if c is not None]).value_counts().items()}
    log(f"  [hidden {safe_model_id(model_id)} {variant}/{pooling}] n={len(df)} nested auroc={out['nested_layer_choice']['auroc']} "
        f"bal_acc={out['nested_layer_choice']['bal_acc']} | best single layer {best_layer} auroc={per_layer[best_layer]['auroc']}")
    return out


def eval_transfer(train_df: pd.DataFrame, feats_by_model: dict, test_rows: pd.DataFrame, cols: list, tag: str) -> dict:
    """Train LR on train_df (problem_id,label,+features) and score test_rows (problem_id,label, model_id)."""
    out = dict(n_train=int(len(train_df)), n_test=int(len(test_rows)))
    if len(train_df) < MIN_ROWS or train_df["label"].nunique() < 2 or len(test_rows) == 0:
        out["skipped"] = "too few rows"
        return out
    Xtr = np.array(train_df[cols].to_numpy(dtype=float), dtype=float, copy=True)
    Xtr[~np.isfinite(Xtr)] = np.nan
    m = lr_pipeline()
    m.fit(Xtr, train_df["label"].to_numpy())
    Xte = np.array(test_rows[cols].to_numpy(dtype=float), dtype=float, copy=True)
    Xte[~np.isfinite(Xte)] = np.nan
    p = m.predict_proba(Xte)[:, 1]
    out["metrics"] = metrics_with_ci(test_rows["label"].to_numpy(), p)
    out["per_problem_pred"] = {pid: round(float(pp), 3) for pid, pp in zip(test_rows["problem_id"], p)}
    log(f"  [transfer {tag}] n_test={len(test_rows)} acc={out['metrics']['acc']} bal_acc={out['metrics']['bal_acc']} auroc={out['metrics']['auroc']}")
    return out


def organizers_artifact_eval(feats: pd.DataFrame, lab_train: pd.DataFrame, lab_math: pd.DataFrame) -> dict:
    out = {}
    try:
        from uncertainty_profile.artifact import load_artifact
        art = load_artifact("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
    except Exception as e:  # noqa: BLE001
        return dict(error=f"{type(e).__name__}: {e}")
    if art is None:
        return dict(error="artifact not found")
    out["decision_threshold"] = art.decision_threshold
    out["selected_params"] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in art.selected_params.items()}
    out["artifact_cv_balanced_accuracy"] = art.cv_results.get("balanced_accuracy") if isinstance(art.cv_results, dict) else None
    for name, lab in [("aimo_train", lab_train), ("math", lab_math)]:
        df = lab.merge(feats, on="problem_id", how="inner")
        if len(df) == 0:
            out[name] = dict(n=0)
            continue
        X = df[list(art.feature_names)]
        try:
            scores = np.asarray(art.estimator.predict(X), dtype=float)
        except Exception as e:  # noqa: BLE001
            out[name] = dict(error=f"{type(e).__name__}: {e}")
            continue
        pred_robust = scores < art.decision_threshold
        y = df["label"].to_numpy()
        # higher predicted decay => less robust, so AUROC uses -score
        r = metrics_with_ci(y, np.where(pred_robust, 0.75, 0.25))
        r["auroc"] = round(float(roc_auc_score(y, -scores)), 4) if len(np.unique(y)) == 2 else None
        r.pop("auroc_ci", None)
        r["mean_predicted_decay"] = round(float(scores.mean()), 4)
        r["frac_predicted_robust"] = round(float(pred_robust.mean()), 4)
        out[name] = r
        log(f"  [organizers artifact on {name}] n={len(df)} acc={r['acc']} bal_acc={r['bal_acc']} auroc={r['auroc']}")
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-hidden", action="store_true", help="skip the (slow) hidden-state probes")
    ap.add_argument("--out", default=str(WORK / "cv_results.json"))
    args = ap.parse_args()
    t0 = time.time()
    u = load_unified()
    results = dict(generated_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_boot=N_BOOT, seed=SEED,
                   protocol="leave-one-problem-out; LR(class_weight=balanced, C=1) on imputed+standardized features; "
                            "hidden: LR C=0.1 per layer, nested grouped inner CV picks the layer; threshold 0.5",
                   models={}, pooled={}, transfer={}, organizers_artifact={})
    feats_by_model = {m: load_features(m) for m in MODELS}
    for m, f in feats_by_model.items():
        log(f"{safe_model_id(m)}: {len(f)} feature rows")

    # ---- per model ----
    pooled_frames = []
    for m in MODELS:
        sid = safe_model_id(m)
        res = dict(n_feature_rows=int(len(feats_by_model[m])))
        lab_train = labelled_rows(u, m, ("train",))
        lab_math = labelled_rows(u, m, ("math",))
        lab_all = labelled_rows(u, m, ("train", "math"))
        res["labels"] = dict(train=int(len(lab_train)), math=int(len(lab_math)),
                             train_pos=int(lab_train["label"].sum()), math_pos=int(lab_math["label"].sum()))
        f = feats_by_model[m]
        if len(f):
            res["generation_train"] = eval_generation(m, f, lab_train, f"{sid} train")
            if len(lab_math):
                res["generation_math"] = eval_generation(m, f, lab_math, f"{sid} math")
                res["generation_train_plus_math"] = eval_generation(m, f, lab_all, f"{sid} train+math")
            pf = lab_all.merge(f, on="problem_id", how="inner")
            pf["model_id"] = m
            pooled_frames.append(pf)
        jobs = []
        for variant in (() if args.no_hidden else ("user", "system")):
            for pooling in ("last", "mean"):
                key = f"{variant}_{pooling}"
                jobs.append((f"{key}_train", lab_train, variant, pooling))
                if len(lab_math):
                    jobs.append((f"{key}_train_plus_math", lab_all, variant, pooling))
                    jobs.append((f"{key}_math", lab_math, variant, pooling))
        outs = Parallel(n_jobs=min(6, len(jobs)), prefer="processes")(
            delayed(eval_hidden)(m, lab, variant, pooling) for _, lab, variant, pooling in jobs) if jobs else []
        res["hidden"] = {key: o for (key, _, _, _), o in zip(jobs, outs)}
        for key, o in res["hidden"].items():
            if "nested_layer_choice" in o:
                log(f"  [hidden {sid} {key}] n={o['n_with_hidden']} nested auroc={o['nested_layer_choice']['auroc']} "
                    f"bal_acc={o['nested_layer_choice']['bal_acc']} | best single layer {o['best_layer_optimistic']['layer']} "
                    f"auroc={o['best_layer_optimistic']['auroc']}")
        results["models"][sid] = res

    # ---- pooled across models (generation features + one-hot model indicator) ----
    results["errors"] = []
    try:
        if pooled_frames:
            pooled_eval(pooled_frames, results)
    except Exception as e:  # noqa: BLE001
        import traceback
        results["errors"].append(f"pooled: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        log(f"ERROR in pooled section: {type(e).__name__}: {e}")

    # ---- transfer: frontier labels on val-sample / sample-full problems, predicted from small-model features ----
    try:
        transfer_and_artifact(u, feats_by_model, results)
    except Exception as e:  # noqa: BLE001
        import traceback
        results["errors"].append(f"transfer/artifact: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        log(f"ERROR in transfer/artifact section: {type(e).__name__}: {e}")

    results["elapsed_s"] = round(time.time() - t0, 1)
    from pathlib import Path
    Path(args.out).write_text(json.dumps(results, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else str(o)))
    log(f"CV_DONE wrote {args.out} in {results['elapsed_s']}s")


def pooled_eval(pooled_frames: list, results: dict) -> None:
    P = pd.concat(pooled_frames, ignore_index=True)
    onehot = pd.get_dummies(P["model_id"], prefix="m").astype(float)
    for name, cols in FEATURE_SETS.items():
        cols_present = [c for c in cols if c in P.columns]
        for scope, mask in [("train_only", (P["source"] == "train").to_numpy()), ("train_plus_math", np.ones(len(P), bool))]:
            sub = P[mask].reset_index(drop=True)
            if len(sub) < MIN_ROWS or sub["label"].nunique() < 2:
                continue
            X = np.array(np.hstack([sub[cols_present].to_numpy(dtype=float), onehot[mask].reset_index(drop=True).to_numpy()]), dtype=float, copy=True)
            X[~np.isfinite(X)] = np.nan
            y = sub["label"].to_numpy()
            p = lopo_predict(X, y, sub["problem_id"].to_numpy(), lr_pipeline)
            r = metrics_with_ci(y, p)
            r["n_models"] = int(sub["model_id"].nunique())
            r["per_model"] = {safe_model_id(mm): metrics_with_ci(y[(sub["model_id"] == mm).to_numpy()], p[(sub["model_id"] == mm).to_numpy()], n_boot=200)
                              for mm in sub["model_id"].unique() if (sub["model_id"] == mm).sum() >= 5}
            results["pooled"][f"lr_{name}_{scope}"] = r
            log(f"  [pooled {name} {scope}] n={len(sub)} bal_acc={r['bal_acc']} auroc={r['auroc']}")
    results["pooled"]["majority_baseline_train_only"] = metrics_with_ci(
        P.loc[P["source"] == "train", "label"].to_numpy(), np.full(int((P["source"] == "train").sum()), 1.0))


def transfer_and_artifact(u: pd.DataFrame, feats_by_model: dict, results: dict) -> None:
    for src in ("val", "sf"):
        # exclude base_zero rows (0% unperturbed accuracy => a "no drop" label is degenerate)
        bz = u["base_zero"].astype(str).str.lower().eq("true") if "base_zero" in u.columns else pd.Series(False, index=u.index)
        rows = u.loc[(u["source"] == src) & u["label"].notna() & ~bz, ["pkey", "model_id", "label"]].copy()
        rows["label"] = rows["label"].astype(str).str.lower().map({"true": 1, "false": 0})
        rows = rows.dropna(subset=["label"])
        rows["label"] = rows["label"].astype(int)
        rows = rows.rename(columns={"pkey": "problem_id"})
        test_pids = set(rows["problem_id"])
        for m in MODELS:
            f = feats_by_model[m]
            if not len(f):
                continue
            lab_train = labelled_rows(u, m, ("train",))
            train_df = lab_train[~lab_train["problem_id"].isin(test_pids)].merge(f, on="problem_id", how="inner")
            test_rows = rows.merge(f, on="problem_id", how="inner")
            for name in ("org14", "all", "cheap"):
                cols = [c for c in FEATURE_SETS[name] if c in f.columns]
                results["transfer"][f"{src}_from_{safe_model_id(m)}_{name}"] = eval_transfer(
                    train_df, feats_by_model, test_rows, cols, f"{src}<-{safe_model_id(m)} {name}")
        # problem-level consensus label (majority of frontier configs) as the target
        cons = rows.groupby("problem_id")["label"].mean().reset_index()
        cons["label"] = (cons["label"] >= 0.5).astype(int)
        results["transfer"][f"{src}_consensus_labels"] = {pid: int(l) for pid, l in zip(cons["problem_id"], cons["label"])}

    # ---- DeepSeek: MATH -> AIMO train transfer (mirrors the organizers' training domain) ----
    ds = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
    f = feats_by_model[ds]
    if len(f):
        lab_math = labelled_rows(u, ds, ("math",)).merge(f, on="problem_id", how="inner")
        lab_train = labelled_rows(u, ds, ("train",)).merge(f, on="problem_id", how="inner")
        lab_train["model_id"] = ds
        for name in ("org14", "all", "cheap"):
            cols = [c for c in FEATURE_SETS[name] if c in f.columns]
            results["transfer"][f"deepseek_math_to_aimo_train_{name}"] = eval_transfer(lab_math, feats_by_model, lab_train, cols, f"DS math->aimo {name}")
        results["organizers_artifact"] = organizers_artifact_eval(f, labelled_rows(u, ds, ("train",)), labelled_rows(u, ds, ("math",)))


if __name__ == "__main__":
    main()
