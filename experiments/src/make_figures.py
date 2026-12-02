"""Figures for the report (PDF + PNG into paper/figures).

  layer_sweep.pdf      LOPO-CV AUROC and balanced accuracy per encoder layer (last / mean pooling)
  method_compare.pdf   OOF accuracy / balanced accuracy with 95% cluster-bootstrap CIs per method
  hand_coefficients.pdf  standardised Level-1 hand-feature coefficients of the shipped artifact
  l1_pool.pdf          candidate pool: train LOFO balanced accuracy vs val-sample OOF accuracy (75 + 45 length candidates)
  transfer_probe.pdf   round 3: MATH-trained hidden-state probes and length baselines scored on AIMO rows (AUROC, CIs)

Usage: python -I make_figures.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from aimo_robust.textfeat import HAND_FEATURE_NAMES, LENGTH_FEATURE_NAMES  # noqa: E402
from common import PAPER, RESULTS, SUBMISSION, load_json  # noqa: E402

FIG = PAPER / "figures"
FIG.mkdir(parents=True, exist_ok=True)
# pdf.fonttype 42 embeds TrueType (Type 42) fonts instead of Type 3 (camera-ready, 2026-12-01).
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
# Plain labels for the camera-ready (2026-12-01): no "LOPO-CV", no "Level n", no data-set file names.
AUX_LABEL = {"train": "competition rows", "train+sf+math": "with auxiliary rows", "train+sf": "with frontier rows"}
POOL_LABEL = {"train": "competition rows only", "train+sf:max": "+ frontier rows, max rule",
              "train+sf:core": "+ frontier rows, core rule", "train+sf:strict": "+ frontier rows, strict rule",
              "train+sf:mean": "+ frontier rows, mean rule"}
C_LAST, C_MEAN, C_L1, C_BASE = "#1f5fa8", "#d1495b", "#2a9d8f", "#8d99ae"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def layer_sweep(an):
    rows = an["layer_sweep"]
    auxes = sorted({r["aux"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    l1 = an["best"]["L1"]
    for ax, metric, lab in ((axes[0], "auroc", "AUROC"), (axes[1], "balanced_accuracy", "balanced accuracy")):
        for aux, ls in zip(auxes, ("-", "--", ":")):
            for pooling, col in (("last", C_LAST), ("mean", C_MEAN)):
                r = sorted([x for x in rows if x["aux"] == aux and x["pooling"] == pooling], key=lambda x: x["layer"])
                if len(r) < 4:      # single-point ablation specs are not a sweep
                    continue
                ax.plot([x["layer"] for x in r], [x[metric] for x in r], ls, color=col, marker="o", ms=2.5, lw=1.2,
                        label=f"{pooling} pooling, {AUX_LABEL.get(aux, aux)}" if ax is axes[0] else None)
        ax.axhline(l1[metric], color=C_L1, lw=1.2, ls="-.")
        ax.text(0.5, l1[metric] + 0.006, "text model (submitted)", color=C_L1, fontsize=7.5, va="bottom")
        ax.axhline(0.5, color=C_BASE, lw=0.8)
        ax.set_xlabel("Qwen3.5-4B layer (0 = embeddings)")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "layer_sweep")


def method_compare(an, base):
    items = [("always robust", base["always_true"], C_BASE),
             ("per-configuration prior", base["config_prior"], C_BASE),
             ("text model (submitted)", an["best"]["L1"], C_L1),
             ("hidden-state probe (best of sweep)", an["best"]["L2_hidden_only"], C_LAST)]
    if "L3_wb_only" in an["best"]:
        items.append(("logit statistics", an["best"]["L3_wb_only"], C_MEAN))
    if an["best"]["hidden_any"]["name"] != an["best"]["L2_hidden_only"]["name"]:
        items.append(("best hidden+text", an["best"]["hidden_any"], "#6a4c93"))
    items.append(("reference: other configurations' drops", base["oracle_other_configs_drop"], "#444444"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(items))[::-1]
    for ax, metric, lab in ((axes[0], "accuracy", "accuracy"), (axes[1], "balanced_accuracy", "balanced accuracy")):
        for yi, (name, d, col) in zip(y, items):
            lo, hi = d[f"{metric}_ci"]
            ax.errorbar(d[metric], yi, xerr=[[d[metric] - lo], [hi - d[metric]]], fmt="o", color=col, ms=4, capsize=2, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, _, _ in items])
        ax.axvline(0.5, color=C_BASE, lw=0.8, ls=":")
        ax.set_xlabel(lab)
        ax.set_xlim(0.3, 1.0)
    save(fig, "method_compare")


def hand_coefficients():
    art = json.load(open(SUBMISSION / "bundle" / "artifacts" / "level1.json", encoding="utf-8"))
    if "hand" not in art["blocks"]:
        return
    k = len(HAND_FEATURE_NAMES)
    off = 0
    for b in art["blocks"]:
        if b == "hand":
            break
        off += len(art["tfidf"]["ngrams"]) if b == "tfidf" else 0
    coef = np.asarray(art["coef"][off:off + k])
    order = np.argsort(coef)
    fig, ax = plt.subplots(figsize=(3.4, 4.4))
    cols = [C_L1 if c > 0 else C_MEAN for c in coef[order]]
    ax.barh(np.arange(k), coef[order], color=cols)
    ax.set_yticks(np.arange(k))
    ax.set_yticklabels([HAND_FEATURE_NAMES[i].replace("_", " ") for i in order], fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("standardised logistic coefficient\n(>0: predicts robust)")
    save(fig, "hand_coefficients")


def tfidf_ngrams(k: int = 14):
    art = json.load(open(SUBMISSION / "bundle" / "artifacts" / "level1.json", encoding="utf-8"))
    if "tfidf" not in art["blocks"]:
        return
    off = 0
    for b in art["blocks"]:
        if b == "tfidf":
            break
        off += len(HAND_FEATURE_NAMES) if b == "hand" else (len(LENGTH_FEATURE_NAMES) if b == "len" else 0)
    grams = art["tfidf"]["ngrams"]
    coef = np.asarray(art["coef"][off:off + len(grams)])
    order = np.argsort(coef)
    idx = np.concatenate([order[:k], order[-k:]])
    fig, ax = plt.subplots(figsize=(3.6, 4.6))
    cols = [C_L1 if coef[i] > 0 else C_MEAN for i in idx]
    ax.barh(np.arange(len(idx)), coef[idx], color=cols)
    ax.set_yticks(np.arange(len(idx)))
    ax.set_yticklabels([repr(grams[i]) for i in idx], fontsize=7, family="monospace")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("standardised logistic weight of character n-gram" + chr(10) + "(>0: predicts robust; digits mapped to 0)")
    save(fig, "tfidf_ngrams")


def l1_pool(an):
    pool = an.get("pool")
    if not pool:
        return
    rows = pool["table"]
    nl = an.get("nested_l1")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    cols = {"train": C_BASE, "train+sf:max": C_L1, "train+sf:core": C_LAST, "train+sf:strict": C_MEAN, "train+sf:mean": "#e9a03b"}
    marks = {"hand": "s", "tfidf1000": "^", "tfidf4000": "v", "hand+tfidf1000": "o", "hand+tfidf4000": "D",
             "len": "P", "len+tfidf1000": "<", "len+tfidf4000": ">"}
    seen = set()
    for r in rows:
        lab = POOL_LABEL.get(r["aux"], r["aux"]) if r["aux"] not in seen else None
        seen.add(r["aux"])
        ax.scatter(r["balanced_accuracy"], r["val_acc"], color=cols.get(r["aux"], "k"), marker=marks.get(r["features"], "o"),
                   s=22, alpha=0.85, edgecolors="none", label=lab)
    # length-block candidates get a thin outline so the two pool generations can be told apart
    for r in rows:
        if r["features"].startswith("len"):
            ax.scatter(r["balanced_accuracy"], r["val_acc"], facecolors="none", edgecolors="k", marker=marks.get(r["features"], "o"), s=30, lw=0.4)
    inc = an["l1_selection"]
    ax.axhline(0.625, color=C_BASE, lw=0.8, ls=":")
    ax.text(pool["bal_min"], 0.63, "always non-robust (validation sample)", fontsize=7, color=C_BASE, va="bottom")
    nl2 = an.get("nested_l1_r2")
    if nl2 and nl and nl2.get("n_candidates") != nl.get("n_candidates"):
        ax.axvline(nl2["balanced_accuracy"], color="k", lw=0.9, ls="--")
        ax.text(nl2["balanced_accuracy"] + 0.004, 0.34, f"nested, {nl2['n_candidates']} cand.", fontsize=7, rotation=90, va="bottom")
    if nl:
        ax.axvline(nl["balanced_accuracy"], color="k", lw=1.0, ls="-.")
        ax.text(nl["balanced_accuracy"] + 0.004, 0.34, f"nested, {nl.get('n_candidates', '')} cand.", fontsize=7, rotation=90, va="bottom")
    if inc.get("incumbent_bal") is not None:
        ax.scatter([inc["incumbent_bal"]], [inc["incumbent_val_acc"]], facecolors="none", edgecolors="k", s=90, lw=1.2, label="submitted model")
    ax.set_xlabel("balanced accuracy, training rows (80)")
    ax.set_ylabel("accuracy, validation sample (24 rows)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, "l1_pool")


def transfer_probe():
    p = RESULTS / "round3" / "transfer_probe.json"
    if not p.exists():
        return
    tp = load_json(p)
    l1key = next(k for k in tp["baselines"] if k.startswith("level1_"))
    items = [("prompt length (DeepSeek tokens)", tp["baselines"]["length_tokens"], C_BASE),
             ("prompt length (model-free proxy)", tp["baselines"]["length_proxy"], C_BASE),
             (f"probe: DeepSeek-R1-0528-Qwen3-8B, layer {tp['encoders']['deepseek']['chosen_layer']}", tp["encoders"]["deepseek"], C_LAST),
             (f"probe: Qwen3.5-4B, layer {tp['encoders']['qwen35']['chosen_layer']}", tp["encoders"]["qwen35"], C_MEAN),
             ("text model (in-domain, held-out families)", tp["baselines"][l1key], C_L1)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(items))[::-1]
    for ax, key, lab in ((axes[0], "T1_rows", f"AUROC, {tp['n_T1_rows']} competition rows"), (axes[1], "T2_val_rows", f"AUROC, {tp['n_T2_rows']} validation-sample rows")):
        for yi, (name, d, col) in zip(y, items):
            v = d[key]
            lo, hi = v["auroc_ci"]
            ax.errorbar(v["auroc"], yi, xerr=[[v["auroc"] - lo], [hi - v["auroc"]]], fmt="o", color=col, ms=4, capsize=2, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, _, _ in items])
        ax.axvline(0.5, color=C_BASE, lw=0.8, ls=":")
        ax.set_xlabel(lab)
        ax.set_xlim(0.0, 1.0)
    fig.suptitle(f"Probes and length baselines trained on {tp['n_math']} MATH problems, scored on AIMO problems", fontsize=8, y=1.02)
    save(fig, "transfer_probe")


def main():
    an = load_json(RESULTS / "analysis.json")
    base = load_json(RESULTS / "cv_baselines.json")
    layer_sweep(an)
    method_compare(an, base)
    hand_coefficients()
    tfidf_ngrams()
    l1_pool(an)
    transfer_probe()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
