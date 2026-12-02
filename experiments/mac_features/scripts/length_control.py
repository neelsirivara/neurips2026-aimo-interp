"""Does the hidden-state probe add anything beyond prompt length? DeepSeek, MATH + AIMO-train labelled rows.

LOPO with the same PCA(<=32)+L2-logistic probe at a fixed layer, comparing: length only; hidden only; hidden + length;
and the hidden probe's out-of-fold score within prompt-length tertiles.
"""
from __future__ import annotations

import json

from common import WORK, load_unified, read_jsonl  # noqa: I001

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from evaluate_cv import PCALogit, labelled_rows, load_hidden, metrics_with_ci  # noqa: E402

ds = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
u = load_unified()
lab = labelled_rows(u, ds, ("train", "math"))
last, mean, layers = load_hidden(ds, "user")
idx = {r["problem_id"]: r["prompt_tokens"] for r in read_jsonl(WORK / "hidden" / "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B" / "index.jsonl") if r["variant"] == "user"}
df = lab[lab.problem_id.isin(mean) & lab.problem_id.isin(idx)].reset_index(drop=True)
y = df.label.to_numpy()
L = np.log(np.array([idx[p] for p in df.problem_id], dtype=float))[:, None]
out = {"n": int(len(df)), "n_pos": int(y.sum())}


def loo(X, make):
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneOut().split(X):
        m = make()
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


lr = lambda: Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(class_weight="balanced", max_iter=5000))])  # noqa: E731
p_len = loo(L, lr)
out["length_only"] = metrics_with_ci(y, p_len, n_boot=500)
for layer in (16, 24):
    j = layers.index(layer)
    H = np.stack([mean[p][j] for p in df.problem_id])
    p_h = loo(H, lambda: PCALogit(0.1, 32))
    p_hl = loo(np.hstack([H, L * 1.0]), lambda: PCALogit(0.1, 32))
    # hidden + length as two-stage: PCA-logit score of hidden (OOF) stacked with length in an LR (LOO again, nested-free approx)
    S = np.hstack([p_h[:, None], L])
    p_stack = loo(S, lr)
    r = {"hidden_only": metrics_with_ci(y, p_h, n_boot=500), "hidden_plus_length_in_pca": metrics_with_ci(y, p_hl, n_boot=500),
         "stack_hiddenscore_plus_length": metrics_with_ci(y, p_stack, n_boot=500)}
    # within length tertiles
    tert = np.asarray(pd.qcut(L[:, 0], 3, labels=["short", "mid", "long"]).astype(str))
    r["hidden_auroc_within_length_tertile"] = {}
    for t in ["short", "mid", "long"]:
        m = tert == t
        if len(np.unique(y[m])) == 2:
            r["hidden_auroc_within_length_tertile"][t] = dict(n=int(m.sum()), n_pos=int(y[m].sum()), auroc=round(float(roc_auc_score(y[m], p_h[m])), 3),
                                                             length_auroc=round(float(roc_auc_score(y[m], p_len[m])), 3))
    r["spearman_hidden_score_vs_log_length"] = round(float(pd.Series(p_h).corr(pd.Series(L[:, 0]), method="spearman")), 3)
    out[f"layer_{layer}"] = r
print(json.dumps(out, indent=1))
(WORK / "length_control.json").write_text(json.dumps(out, indent=1))
