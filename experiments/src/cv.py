"""Leave-one-problem-family-out cross-validation for all method levels.

Evaluation unit: the 80 labelled rows of aimo-interp/train-main-v2 (36 problems in
28 families x 7 competition configurations). Every fold holds out one problem
family (all its configurations, all sources) and trains on the remaining rows of
the training source plus the requested auxiliary sources.

Metrics on out-of-fold scores: AUROC (threshold-free), balanced accuracy,
accuracy; 95% cluster-bootstrap CIs over families (2000 resamples).

Usage: python -I cv.py --suite baselines|level1|level1b|level1c|level1d|level1e|level1f|level2|level3 [--layers 0,4,8]
       (level1c = 75-candidate text pool with fixed C for the nested selection; level1d = label-rule variants;
        level1e = round-3 pool extension with the explicit length block; level1f = true-token-count diagnostic)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import dataclasses
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from aimo_robust.model import standardise_fit
from aimo_robust.textfeat import CharNgramTfidf, hand_feature_matrix, length_feature_matrix
from common import CACHE, DATA, MAC, RESULTS, SEED, dump_json

# DeepSeek-R1-0528-Qwen3-8B prompt-token counts (organisers' user-only template) measured on the Mac;
# used only by the ``lentok`` diagnostic block, never by a shipped artifact.
MAC_DEEPSEEK_INDEX = MAC / "hidden" / "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B" / "index.jsonl"

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DROP_THRESHOLD = 0.175      # midpoint of the unlabelled band (0.10, 0.25)
N_BOOT = 2000
OOF_DIR = RESULTS / "oof"
OOF_VAL_DIR = RESULTS / "oof_val"


def oof_file(directory, name: str):
    """Path of a candidate's out-of-fold CSV. Candidate names may contain ':' (label-rule suffix,
    e.g. 'train+sf:core'); on NTFS a ':' in a file name silently writes an alternate data stream
    onto a zero-length stub, which git and zip drop. Map ':' to '@' so every OOF file is a real file
    on every OS ('@' never occurs in a candidate name, so the mapping is one-to-one).
    Every writer and reader of oof/ and oof_val/ must go through this function."""
    assert "@" not in name, name
    return directory / f"{name.replace(':', '@')}.csv"
# label definition used for the auxiliary sample-full rows (see data.py); "max" is the shipped one
SF_LABEL_COLUMNS = {"max": "label", "core": "label_core", "strict": "label_strict", "mean": "label_mean"}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_rows() -> pd.DataFrame:
    df = pd.read_csv(DATA / "unified.csv")

    def to_label(v):
        if isinstance(v, (bool, np.bool_)):
            return float(bool(v))
        if isinstance(v, str):
            return {"True": 1.0, "False": 0.0}.get(v, np.nan)
        return np.nan

    df["y"] = df.label.map(to_label)
    for col in SF_LABEL_COLUMNS.values():
        df[f"y_{col}"] = df[col].map(to_label) if col in df.columns else df["y"]
    df["group"] = df.domain + "|" + df.model_id + "|" + df.effort
    df["base_zero"] = df.base_zero.astype(str).str.lower().eq("true")
    return df


class Features:
    def __init__(self, df: pd.DataFrame):
        self.problem = df.drop_duplicates("pkey").set_index("pkey").problem.to_dict()
        keys = sorted(self.problem)
        H = hand_feature_matrix([self.problem[k] for k in keys])
        self.hand = {k: H[i] for i, k in enumerate(keys)}
        L = length_feature_matrix([self.problem[k] for k in keys])
        self.len = {k: L[i] for i, k in enumerate(keys)}
        self._tok: dict[str, float] | None = None
        self._hidden_cache: dict[str, dict] = {}

    def deepseek_tokens(self, k: str) -> float:
        if self._tok is None:
            self._tok = {}
            with open(MAC_DEEPSEEK_INDEX, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["variant"] == "user":
                        self._tok[r["problem_id"]] = float(r["prompt_tokens"])
        return self._tok[k]

    def _npz(self, k: str):
        if k not in self._hidden_cache:
            self._hidden_cache[k] = dict(np.load(CACHE / "hidden" / f"{k}.npz"))
        return self._hidden_cache[k]

    def has_hidden(self, k: str) -> bool:
        return (CACHE / "hidden" / f"{k}.npz").exists()

    def block(self, name: str, keys: list[str], *, layer: int = -1, pooling: str = "last",
              tfidf: CharNgramTfidf | None = None) -> np.ndarray:
        if name == "hand":
            return np.stack([self.hand[k] for k in keys])
        if name == "len":
            return np.stack([self.len[k] for k in keys])
        if name == "lentok":      # diagnostic: len block + log true DeepSeek prompt-token count
            return np.concatenate([np.stack([self.len[k] for k in keys]),
                                   np.log1p(np.asarray([[self.deepseek_tokens(k)] for k in keys]))], axis=1)
        if name == "tfidf":
            assert tfidf is not None
            return tfidf.transform([self.problem[k] for k in keys])
        if name == "hidden":
            return np.stack([self._npz(k)[pooling][layer] for k in keys]).astype(np.float64)
        if name == "wb":
            return np.stack([self._npz(k)["wb"] for k in keys]).astype(np.float64)
        raise KeyError(name)


# --------------------------------------------------------------------------- #
# Specs and fitting
# --------------------------------------------------------------------------- #

@dataclasses.dataclass(frozen=True)
class Spec:
    name: str
    blocks: tuple[str, ...]
    layer: int = -1
    pooling: str = "last"
    aux: tuple[str, ...] = ()
    intercepts: bool = True
    model: str = "logreg"            # logreg | ridge
    pca: int = 0
    grid: tuple[float, ...] = (0.01, 0.1, 1.0)
    group_scale: float = 1.0
    tfidf_max_features: int = 4000
    tfidf_ngram: tuple[int, int] = (2, 4)
    sf_label: str = "max"            # key of SF_LABEL_COLUMNS: label rule for the sample-full rows

    def to_dict(self):
        return dataclasses.asdict(self)


def build_design(tr: pd.DataFrame, te: pd.DataFrame, spec: Spec, feats: Features):
    """Return X_tr, X_te (problem features standardised/PCA'd + group dummies) and fit state."""
    tfidf = None
    if "tfidf" in spec.blocks:
        tfidf = CharNgramTfidf(spec.tfidf_ngram[0], spec.tfidf_ngram[1], 2, spec.tfidf_max_features).fit(
            [feats.problem[k] for k in sorted(set(tr.pkey))])
    Ftr = np.concatenate([feats.block(b, tr.pkey.tolist(), layer=spec.layer, pooling=spec.pooling, tfidf=tfidf)
                          for b in spec.blocks], axis=1)
    Fte = np.concatenate([feats.block(b, te.pkey.tolist(), layer=spec.layer, pooling=spec.pooling, tfidf=tfidf)
                          for b in spec.blocks], axis=1)
    mu, sd = standardise_fit(Ftr)
    Ztr = (Ftr - mu) / sd
    Zte = (Fte - mu) / sd
    state = {"mu": mu, "sd": sd, "tfidf": tfidf, "pca": None}
    if spec.pca:
        k = min(spec.pca, Ztr.shape[0] - 1, Ztr.shape[1])
        pca = PCA(n_components=k, random_state=SEED).fit(Ztr)
        Ztr, Zte = pca.transform(Ztr), pca.transform(Zte)
        state["pca"] = pca
    groups = sorted(tr.group.unique()) if spec.intercepts else []
    state["groups"] = groups

    def dummies(d: pd.DataFrame) -> np.ndarray:
        D = np.zeros((len(d), len(groups)))
        for j, g in enumerate(groups):
            D[:, j] = (d.group.values == g) * spec.group_scale
        return D

    Xtr = np.concatenate([Ztr, dummies(tr)], axis=1)
    Xte = np.concatenate([Zte, dummies(te)], axis=1)
    return Xtr, Xte, state


def make_estimator(spec: Spec, c: float):
    if spec.model == "logreg":
        return LogisticRegression(C=c, class_weight="balanced", max_iter=5000, solver="lbfgs")
    if spec.model == "ridge":
        return Ridge(alpha=1.0 / c)
    raise ValueError(spec.model)


def target(tr: pd.DataFrame, spec: Spec) -> np.ndarray:
    return tr.y.values if spec.model == "logreg" else tr["drop"].values


def scores_from(est, X: np.ndarray, spec: Spec) -> np.ndarray:
    """Higher = more robust."""
    if spec.model == "logreg":
        return est.decision_function(X)
    return -est.predict(X)


def threshold_for(spec: Spec) -> float:
    return 0.0 if spec.model == "logreg" else -DROP_THRESHOLD


def training_rows(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    keep = df.source.eq("train")
    for a in spec.aux:
        keep |= df.source.eq(a) & ~df.base_zero
    tr = df[keep].copy()
    if spec.sf_label != "max" and "sf" in spec.aux:
        col = f"y_{SF_LABEL_COLUMNS[spec.sf_label]}"
        m = tr.source.eq("sf")
        tr.loc[m, "y"] = tr.loc[m, col].values
    if spec.model == "logreg":
        tr = tr[tr.y.notna()]
    else:
        tr = tr[tr["drop"].notna()]
    return tr


def select_c(tr: pd.DataFrame, spec: Spec, feats: Features) -> float:
    if len(spec.grid) == 1:
        return spec.grid[0]
    fam = tr.family.values
    n_splits = min(4, len(np.unique(fam)))
    gkf = GroupKFold(n_splits=n_splits)
    best_c, best_auc = spec.grid[0], -1.0
    folds = list(gkf.split(tr, groups=fam))
    designs = []
    for itr, ite in folds:
        a, b = tr.iloc[itr], tr.iloc[ite]
        Xa, Xb, _ = build_design(a, b, spec, feats)
        designs.append((Xa, Xb, target(a, spec), b.y.values))
    for c in spec.grid:
        s_all, y_all = [], []
        for Xa, Xb, ya, yb in designs:
            if spec.model == "logreg" and len(np.unique(ya)) < 2:
                continue
            est = make_estimator(spec, c).fit(Xa, ya)
            s_all.append(scores_from(est, Xb, spec))
            y_all.append(yb)
        s_all, y_all = np.concatenate(s_all), np.concatenate(y_all)
        m = ~np.isnan(y_all)
        auc = roc_auc_score(y_all[m], s_all[m]) if len(np.unique(y_all[m])) == 2 else 0.5
        if auc > best_auc + 1e-12:
            best_auc, best_c = auc, c
    return best_c


def run_spec(spec: Spec, df: pd.DataFrame, feats: Features, *, val_oof: bool = True) -> dict:
    t0 = time.time()
    ev = df[df.source.eq("train")]
    tr_all = training_rows(df, spec)
    oof = pd.Series(np.nan, index=ev.index)
    chosen_c, offsets = [], []
    for F in sorted(ev.family.unique()):
        tr = tr_all[tr_all.family != F]
        te = ev[ev.family == F]
        c = select_c(tr, spec, feats)
        chosen_c.append(c)
        Xtr, Xte, state = build_design(tr, te, spec, feats)
        est = make_estimator(spec, c).fit(Xtr, target(tr, spec))
        oof.loc[te.index] = scores_from(est, Xte, spec)
        if spec.intercepts:
            coef = est.coef_.ravel() if spec.model == "logreg" else est.coef_.ravel()
            offsets.append(coef[-len(state["groups"]):] if state["groups"] else np.zeros(0))
    res = evaluate(oof.values, ev.y.values, ev.family.values, threshold_for(spec))
    res.update({
        "spec": spec.to_dict(),
        "chosen_c": {str(c): int(sum(1 for x in chosen_c if x == c)) for c in sorted(set(chosen_c))},
        "seconds": round(time.time() - t0, 1),
        "n_train_rows_mean": float(np.mean([len(tr_all[tr_all.family != F]) for F in ev.family.unique()])),
    })
    if offsets and all(len(o) == len(offsets[0]) for o in offsets) and len(offsets[0]):
        res["group_offset_sd_mean"] = float(np.mean([o.std() for o in offsets]))
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"idx": ev.index, "pkey": ev.pkey.values, "family": ev.family.values, "group": ev.group.values,
                  "y": ev.y.values, "drop": ev["drop"].values, "score": oof.values,
                  "pred": (oof.values >= threshold_for(spec)).astype(float)}).to_csv(
        oof_file(OOF_DIR, spec.name), index=False)
    if val_oof:
        res["val_oof"] = run_spec_val_oof(spec, df, feats)
    return res


def run_spec_val_oof(spec: Spec, df: pd.DataFrame, feats: Features) -> dict:
    """Leave-one-val-family-out: every labelled val-sample row is predicted by a model fitted on all
    training rows (train + the spec's auxiliary sources) whose family differs from the held-out one.
    The val-sample's own rows are never used for training."""
    va = df[df.source.eq("val") & df.y.notna()]
    tr_all = training_rows(df, spec)
    oof = pd.Series(np.nan, index=va.index)
    for F in sorted(va.family.unique()):
        tr = tr_all[tr_all.family != F]
        te = va[va.family == F]
        c = select_c(tr, spec, feats)
        Xtr, Xte, _ = build_design(tr, te, spec, feats)
        est = make_estimator(spec, c).fit(Xtr, target(tr, spec))
        oof.loc[te.index] = scores_from(est, Xte, spec)
    res = evaluate(oof.values, va.y.values, va.family.values, threshold_for(spec))
    OOF_VAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"idx": va.index, "pkey": va.pkey.values, "family": va.family.values, "group": va.group.values,
                  "y": va.y.values, "drop": va["drop"].values, "score": oof.values,
                  "pred": (oof.values >= threshold_for(spec)).astype(float)}).to_csv(
        oof_file(OOF_VAL_DIR, spec.name), index=False)
    return res


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def _metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(float)
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "frac_pred_robust": float(pred.mean())}
    out["auroc"] = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")
    return out


def evaluate(scores: np.ndarray, y: np.ndarray, fam: np.ndarray, thr: float, n_boot: int = N_BOOT) -> dict:
    m = ~np.isnan(y) & ~np.isnan(scores)
    y, s, fam = y[m], scores[m], fam[m]
    res = _metrics(y, s, thr)
    rng = np.random.default_rng(SEED)
    fams = np.unique(fam)
    idx_by_fam = {f: np.where(fam == f)[0] for f in fams}
    boots = {"accuracy": [], "balanced_accuracy": [], "auroc": []}
    for _ in range(n_boot):
        pick = rng.choice(fams, size=len(fams), replace=True)
        idx = np.concatenate([idx_by_fam[f] for f in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        mm = _metrics(y[idx], s[idx], thr)
        for k in boots:
            boots[k].append(mm[k])
    for k, v in boots.items():
        v = np.asarray(v)
        res[f"{k}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res["n_families"] = int(len(fams))
    return res


def paired_compare(a: pd.DataFrame, b: pd.DataFrame, thr_a: float, thr_b: float, n_boot: int = N_BOOT) -> dict:
    """Paired cluster bootstrap (families) of metric differences a - b, plus exact McNemar."""
    m = a.y.notna().values
    y = a.y.values[m]
    fam = a.family.values[m]
    pa = (a.score.values[m] >= thr_a).astype(float)
    pb = (b.score.values[m] >= thr_b).astype(float)
    ca, cb = pa == y, pb == y
    rng = np.random.default_rng(SEED)
    fams = np.unique(fam)
    idx_by_fam = {f: np.where(fam == f)[0] for f in fams}
    d_acc, d_bal = [], []
    for _ in range(n_boot):
        pick = rng.choice(fams, size=len(fams), replace=True)
        idx = np.concatenate([idx_by_fam[f] for f in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        d_acc.append(ca[idx].mean() - cb[idx].mean())
        d_bal.append(balanced_accuracy_score(y[idx], pa[idx]) - balanced_accuracy_score(y[idx], pb[idx]))
    n01 = int((ca & ~cb).sum())
    n10 = int((~ca & cb).sum())
    from math import comb

    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n) if n > 0 else 1.0
    return {"delta_accuracy": float(ca.mean() - cb.mean()),
            "delta_accuracy_ci": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
            "delta_balanced_accuracy": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "delta_balanced_accuracy_ci": [float(np.percentile(d_bal, 2.5)), float(np.percentile(d_bal, 97.5))],
            "mcnemar_a_right_b_wrong": n01, "mcnemar_a_wrong_b_right": n10, "mcnemar_exact_p": float(p)}


# --------------------------------------------------------------------------- #
# Baselines without features
# --------------------------------------------------------------------------- #

def baseline_results(df: pd.DataFrame) -> dict:
    ev = df[df.source.eq("train") & df.y.notna()]
    y = ev.y.values
    fam = ev.family.values
    out = {}
    # always robust (train majority)
    out["always_true"] = evaluate(np.ones(len(ev)), y, fam, 0.5)
    # per-config prior from the other families (LOFO)
    s = np.zeros(len(ev))
    for i, (F, g) in enumerate(zip(ev.family.values, ev.group.values)):
        d = ev[(ev.family != F) & (ev.group == g)]
        s[i] = d.y.mean() if len(d) else 0.5
    out["config_prior"] = evaluate(s, y, fam, 0.5)
    # oracle: mean drop of the *other* configurations on the same problem (ceiling of
    # any problem-only predictor; uses test-time labels of other models, not shippable)
    tr = df[df.source.eq("train")]
    s = np.zeros(len(ev))
    for i, (k, g) in enumerate(zip(ev.pkey.values, ev.group.values)):
        d = tr[(tr.pkey == k) & (tr.group != g)]
        s[i] = -d["drop"].mean() if len(d) else -DROP_THRESHOLD
    out["oracle_other_configs_drop"] = evaluate(s, y, fam, -DROP_THRESHOLD)
    out["oracle_other_configs_drop"]["n_rows_with_other_configs"] = int(sum(
        len(tr[(tr.pkey == k) & (tr.group != g)]) > 0 for k, g in zip(ev.pkey.values, ev.group.values)))
    # oracle with majority vote of other configs' labels
    s = np.zeros(len(ev))
    for i, (k, g) in enumerate(zip(ev.pkey.values, ev.group.values)):
        d = tr[(tr.pkey == k) & (tr.group != g) & tr.y.notna()]
        s[i] = d.y.mean() if len(d) else 0.5
    out["oracle_other_configs_vote"] = evaluate(s, y, fam, 0.5)
    return out


# --------------------------------------------------------------------------- #
# Suites
# --------------------------------------------------------------------------- #

def level1_specs() -> list[Spec]:
    specs = []
    for aux_name, aux in (("train", ()), ("train+sf", ("sf",)), ("train+sf+math", ("sf", "math"))):
        for blocks in (("hand",), ("tfidf",), ("hand", "tfidf")):
            specs.append(Spec(f"L1_{'+'.join(blocks)}_{aux_name}", blocks, aux=aux,
                              grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)))
    specs.append(Spec("L1_hand_train_nointercepts", ("hand",), intercepts=False, grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)))
    specs.append(Spec("L1_hand_train+sf+math_nointercepts", ("hand",), aux=("sf", "math"), intercepts=False,
                      grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)))
    specs.append(Spec("L1_hand_train_ridge", ("hand",), model="ridge", grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)))
    specs.append(Spec("L1_hand+tfidf_train+sf+math_ridge", ("hand", "tfidf"), aux=("sf", "math"), model="ridge",
                      grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)))
    return specs


def level1b_specs() -> list[Spec]:
    """Intercept variants of the selected text model (run after level1/level3)."""
    g = (0.3, 1.0, 3.0, 10.0, 30.0)
    return [
        Spec("L1_hand+tfidf_train+sf_fine_nointercepts", ("hand", "tfidf"), aux=("sf",), intercepts=False, grid=g),
        Spec("L1_hand+tfidf_train+sf_fine_scale03", ("hand", "tfidf"), aux=("sf",), group_scale=0.3, grid=g),
        Spec("L1_hand+tfidf_train_fine_nointercepts", ("hand", "tfidf"), intercepts=False, grid=g),
    ]


L1C_C_GRID = (0.3, 3.0, 30.0)
L1C_FEATURES = (("hand",), ("tfidf", 1000), ("tfidf", 4000), ("hand+tfidf", 1000), ("hand+tfidf", 4000))
L1C_AUX = (("train", (), "max"), ("train+sf", ("sf",), "max"), ("train+sf", ("sf",), "core"),
           ("train+sf", ("sf",), "strict"), ("train+sf", ("sf",), "mean"))


def level1c_specs() -> list[Spec]:
    """The Level-1 candidate pool of the nested selection (2026-10-22): no per-configuration intercepts,
    C fixed per candidate so that (feature set, auxiliary rows, label rule, C) is one candidate."""
    specs = []
    for feat in L1C_FEATURES:
        blocks = tuple(feat[0].split("+"))
        mf = feat[1] if len(feat) > 1 else 4000
        ftag = feat[0] if len(feat) == 1 else f"{feat[0]}{mf}"
        for aux_name, aux, lab in L1C_AUX:
            if not aux and lab != "max":
                continue
            atag = aux_name if lab == "max" else f"{aux_name}:{lab}"
            for c in L1C_C_GRID:
                specs.append(Spec(f"L1c_{ftag}_{atag}_C{c:g}", blocks, aux=aux, intercepts=False, grid=(c,),
                                  tfidf_max_features=mf, sf_label=lab))
    return specs


L1E_FEATURES = (("len",), ("len+tfidf", 1000), ("len+tfidf", 4000))


def level1e_specs() -> list[Spec]:
    """Round-3 pool extension (2026-10-23, pre-registered in results/round3/PREREG.md): the explicit
    model-free length block alone or with TF-IDF, same training-row / label-rule / C grid as level1c.
    Named ``L1c_len*`` so that they join the candidate pool of ``analysis.py`` / ``nested_level1_r3.py``."""
    specs = []
    for feat in L1E_FEATURES:
        blocks = tuple(feat[0].split("+"))
        mf = feat[1] if len(feat) > 1 else 4000
        ftag = feat[0] if len(feat) == 1 else f"{feat[0]}{mf}"
        for aux_name, aux, lab in L1C_AUX:
            if not aux and lab != "max":
                continue
            atag = aux_name if lab == "max" else f"{aux_name}:{lab}"
            for c in L1C_C_GRID:
                specs.append(Spec(f"L1c_{ftag}_{atag}_C{c:g}", blocks, aux=aux, intercepts=False, grid=(c,),
                                  tfidf_max_features=mf, sf_label=lab))
    return specs


def level1f_specs() -> list[Spec]:
    """Round-3 diagnostic (never shipped): the length block with the TRUE DeepSeek prompt-token count as
    a fourth column (``lentok``), alone or with TF-IDF 4000.  Named ``L1t_*`` so they stay out of the pool."""
    specs = []
    for feat in (("lentok",), ("lentok+tfidf", 4000)):
        blocks = tuple(feat[0].split("+"))
        mf = feat[1] if len(feat) > 1 else 4000
        ftag = feat[0] if len(feat) == 1 else f"{feat[0]}{mf}"
        for aux_name, aux, lab in L1C_AUX:
            if not aux and lab != "max":
                continue
            atag = aux_name if lab == "max" else f"{aux_name}:{lab}"
            for c in L1C_C_GRID:
                specs.append(Spec(f"L1t_{ftag}_{atag}_C{c:g}", blocks, aux=aux, intercepts=False, grid=(c,),
                                  tfidf_max_features=mf, sf_label=lab))
    return specs


def level1d_specs() -> list[Spec]:
    """Label-definition experiment on the shipped specification (inner 4-fold C selection as shipped)."""
    g = (0.3, 1.0, 3.0, 10.0, 30.0)
    return [Spec(f"L1_hand+tfidf_train+sf:{lab}_fine_nointercepts", ("hand", "tfidf"), aux=("sf",),
                 intercepts=False, grid=g, sf_label=lab) for lab in ("core", "strict", "mean")]


def level2_specs(layers: list[int], poolings=("last", "mean"), auxes=(("train", ()), ("train+sf+math", ("sf", "math")))) -> list[Spec]:
    specs = []
    for aux_name, aux in auxes:
        for pooling in poolings:
            for L in layers:
                specs.append(Spec(f"L2_hidden_{pooling}_L{L:02d}_{aux_name}", ("hidden",), layer=L, pooling=pooling,
                                  aux=aux, grid=(0.001, 0.01, 0.1)))
    return specs


def level3_specs(best_layer: int, best_pooling: str, best_aux: tuple[str, ...]) -> list[Spec]:
    an = "train" if not best_aux else "train+" + "+".join(best_aux)
    g = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    gh = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1)
    extra = [
        Spec(f"L2_hidden_{best_pooling}_L{best_layer:02d}_{an}_finegrid", ("hidden",), layer=best_layer,
             pooling=best_pooling, aux=best_aux, grid=gh),
        Spec(f"L2_hidden_{best_pooling}_L{best_layer:02d}_train+sf", ("hidden",), layer=best_layer,
             pooling=best_pooling, aux=("sf",), grid=gh),
        Spec(f"L2_hidden_{best_pooling}_L{best_layer:02d}_train+sf_pca16", ("hidden",), layer=best_layer,
             pooling=best_pooling, aux=("sf",), pca=16, grid=(0.01, 0.1, 1.0)),
        Spec(f"L1_hand+tfidf_train+sf_fine", ("hand", "tfidf"), aux=("sf",), grid=(0.3, 1.0, 3.0, 10.0, 30.0)),
    ]
    return extra + [
        Spec(f"L3_wb_{an}", ("wb",), aux=best_aux, grid=g),
        Spec(f"L3_wb+hand_{an}", ("wb", "hand"), aux=best_aux, grid=g),
        Spec(f"L3_hidden+wb_{best_pooling}_L{best_layer:02d}_{an}", ("hidden", "wb"), layer=best_layer,
             pooling=best_pooling, aux=best_aux, grid=gh),
        Spec(f"L3_hidden+wb+hand_{best_pooling}_L{best_layer:02d}_{an}", ("hidden", "wb", "hand"), layer=best_layer,
             pooling=best_pooling, aux=best_aux, grid=gh),
        Spec(f"L2_hidden+hand_{best_pooling}_L{best_layer:02d}_{an}", ("hidden", "hand"), layer=best_layer,
             pooling=best_pooling, aux=best_aux, grid=gh),
        Spec(f"L2_hidden_{best_pooling}_L{best_layer:02d}_{an}_nointercepts", ("hidden",), layer=best_layer,
             pooling=best_pooling, aux=best_aux, intercepts=False, grid=gh),
        Spec(f"L2_hidden_{best_pooling}_L{best_layer:02d}_{an}_pca16", ("hidden",), layer=best_layer,
             pooling=best_pooling, aux=best_aux, pca=16, grid=(0.01, 0.1, 1.0)),
        Spec(f"L2_hidden_{best_pooling}_L{best_layer:02d}_{an}_ridge", ("hidden",), layer=best_layer,
             pooling=best_pooling, aux=best_aux, model="ridge", grid=(0.001, 0.01, 0.1)),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--best", default="", help="pooling:layer:aux for level3, e.g. last:16:sf+math")
    ap.add_argument("--out", default="", help="output name (default: suite name)")
    args = ap.parse_args()
    df = load_rows()
    feats = Features(df)
    out = {}
    if args.suite == "baselines":
        out = baseline_results(df)
    elif args.suite == "level1":
        for spec in level1_specs():
            out[spec.name] = run_spec(spec, df, feats)
            print(f"{spec.name:45s} auc={out[spec.name]['auroc']:.3f} bal={out[spec.name]['balanced_accuracy']:.3f} "
                  f"acc={out[spec.name]['accuracy']:.3f} C={out[spec.name]['chosen_c']}", flush=True)
    elif args.suite == "level1b":
        for spec in level1b_specs():
            out[spec.name] = run_spec(spec, df, feats)
            print(f"{spec.name:45s} auc={out[spec.name]['auroc']:.3f} bal={out[spec.name]['balanced_accuracy']:.3f} "
                  f"acc={out[spec.name]['accuracy']:.3f} C={out[spec.name]['chosen_c']}", flush=True)
    elif args.suite in ("level1c", "level1d", "level1e", "level1f"):
        suite_specs = {"level1c": level1c_specs, "level1d": level1d_specs, "level1e": level1e_specs, "level1f": level1f_specs}
        for spec in suite_specs[args.suite]():
            out[spec.name] = run_spec(spec, df, feats)
            v = out[spec.name].get("val_oof", {})
            print(f"{spec.name:55s} auc={out[spec.name]['auroc']:.3f} bal={out[spec.name]['balanced_accuracy']:.3f} "
                  f"acc={out[spec.name]['accuracy']:.3f} robust={out[spec.name]['frac_pred_robust']:.2f} | "
                  f"val acc={v.get('accuracy', float('nan')):.3f} bal={v.get('balanced_accuracy', float('nan')):.3f} "
                  f"auc={v.get('auroc', float('nan')):.3f}", flush=True)
    elif args.suite == "level2":
        layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(33))
        missing = [k for k in df[df.domain.eq("aimo")].pkey.unique() if not feats.has_hidden(k)]
        if missing:
            raise SystemExit(f"{len(missing)} aimo problems not encoded yet")
        for spec in level2_specs(layers):
            if spec.aux and any(not feats.has_hidden(k) for k in df[df.source.isin(spec.aux)].pkey.unique()):
                print("skip (aux not encoded)", spec.name)
                continue
            out[spec.name] = run_spec(spec, df, feats)
            print(f"{spec.name:45s} auc={out[spec.name]['auroc']:.3f} bal={out[spec.name]['balanced_accuracy']:.3f} "
                  f"acc={out[spec.name]['accuracy']:.3f} C={out[spec.name]['chosen_c']}", flush=True)
    elif args.suite == "level3":
        pooling, layer, aux = args.best.split(":")
        aux = tuple(a for a in aux.split("+") if a)
        for spec in level3_specs(int(layer), pooling, aux):
            out[spec.name] = run_spec(spec, df, feats)
            print(f"{spec.name:55s} auc={out[spec.name]['auroc']:.3f} bal={out[spec.name]['balanced_accuracy']:.3f} "
                  f"acc={out[spec.name]['accuracy']:.3f} C={out[spec.name]['chosen_c']}", flush=True)
    else:
        raise SystemExit(args.suite)
    name = args.out or args.suite
    dump_json(out, RESULTS / f"cv_{name}.json")
    print("wrote", RESULTS / f"cv_{name}.json")


if __name__ == "__main__":
    main()
