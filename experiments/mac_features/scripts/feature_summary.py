"""Per-model summaries of the generation features (for the report): lengths, cap rate, key means by label."""
from __future__ import annotations

import numpy as np  # noqa: I001
import pandas as pd

from common import MODELS, WORK, load_unified, read_jsonl, safe_model_id

KEYS = ["generation_mean_entropy", "generation_mean_logprob", "generation_frac_high_conf_tokens", "generation_min_k_logprob",
        "ent_last256_mean", "ent_first256_mean", "n_ent_spikes_abs3", "n_wait", "n_self_correction_total", "ent_slope"]

u = load_unified()
lab = u[u["label"].notna()].copy()
lab["label"] = lab["label"].astype(str).str.lower().map({"true": 1, "false": 0})
lab = lab[["pkey", "model_id_resolved", "source", "label"]].rename(columns={"pkey": "problem_id"})

print("| model | rows | AIMO | MATH | hit cap | closed </think> | boxed | mean gen tokens | mean s/problem (batched) | mean entropy | mean logprob |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
frames = []
for m in MODELS:
    rows = read_jsonl(WORK / "features" / f"{safe_model_id(m)}.jsonl")
    if not rows:
        print(f"| {m} | 0 | | | | | | | | | |")
        continue
    df = pd.DataFrame([dict(problem_id=r["problem_id"], bucket=r["bucket"], hit_cap=int(r["hit_cap"]), elapsed_s=r["elapsed_s"],
                            **r["features"]) for r in rows]).drop_duplicates("problem_id", keep="last")
    df["model_id"] = m
    frames.append(df)
    print(f"| {m} | {len(df)} | {(df.bucket < 3).sum()} | {(df.bucket == 3).sum()} | {df.hit_cap.mean():.2f} | {df.has_think_close.mean():.2f} | "
          f"{df.has_boxed.mean():.2f} | {df.gen_num_tokens.mean():.0f} | {df.elapsed_s.mean():.0f} | {df.generation_mean_entropy.mean():.3f} | "
          f"{df.generation_mean_logprob.mean():.3f} |")

if frames:
    F = pd.concat(frames, ignore_index=True)
    FL = F.merge(lab, left_on=["problem_id", "model_id"], right_on=["problem_id", "model_id_resolved"], how="inner")
    print("\n### Key feature means by label (labelled rows only; AIMO train rows + MATH rows for DeepSeek)\n")
    print("| model | source | label | n | " + " | ".join(KEYS) + " |")
    print("|---|---|---|---|" + "---|" * len(KEYS))
    for (m, s, l), g in FL.groupby(["model_id", "source", "label"]):
        vals = " | ".join(f"{g[k].mean():.3f}" for k in KEYS)
        print(f"| {safe_model_id(m)} | {s} | {'robust' if l == 1 else 'non-robust'} | {len(g)} | {vals} |")
    # MATH-only single-feature AUROCs for DeepSeek
    from sklearn.metrics import roc_auc_score
    ds = FL[(FL.model_id == "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B") & (FL.source == "math")]
    if len(ds) >= 20 and ds.label.nunique() == 2:
        print(f"\n### DeepSeek MATH (n={len(ds)}): single-feature AUROC (as-is; <0.5 means higher value => non-robust)\n")
        res = []
        for k in [c for c in ds.columns if c not in ("problem_id", "bucket", "model_id", "model_id_resolved", "source", "label", "elapsed_s")]:
            v = ds[k].to_numpy(dtype=float)
            if np.isfinite(v).all() and np.std(v) > 0:
                res.append((k, roc_auc_score(ds.label, v)))
        res.sort(key=lambda kv: -abs(kv[1] - 0.5))
        print("| feature | AUROC |\n|---|---|")
        for k, a in res[:20]:
            print(f"| {k} | {a:.3f} |")
