"""Plain-numpy linear scorer shared by training (export) and inference (bundle).

A fitted model is a dictionary of numpy arrays / JSON scalars:

    kind            "logreg" | "ridge"
    blocks          list of feature-block names in order (e.g. ["hand", "hidden"])
    mu, sd          standardisation per feature column (concatenated blocks)
    pca_components  optional [k, d] projection applied after standardisation
    pca_mean        optional [d]
    coef            [k or d]  weights on the (projected) problem features
    intercept       float
    group_offsets   {group_name: float}   per-(model, effort) additive offsets
    default_offset  float                 offset for unseen groups
    threshold       float                 decision threshold on the score
    sign            +1 -> larger score = more robust

Scores are linear in the features; the decision is ``score >= threshold``.
"""

from __future__ import annotations

import numpy as np


def standardise_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def apply_transform(X: np.ndarray, m: dict) -> np.ndarray:
    Z = (X - m["mu"]) / m["sd"]
    if m.get("pca_components") is not None:
        Z = (Z - m["pca_mean"]) @ m["pca_components"].T
    return Z


def score(X: np.ndarray, groups: list[str], m: dict) -> np.ndarray:
    """Return robustness scores (higher = more robust) for rows of X."""
    Z = apply_transform(X, m)
    s = Z @ m["coef"] + float(m["intercept"])
    offs = np.asarray([m["group_offsets"].get(g, m["default_offset"]) for g in groups], dtype=np.float64)
    return float(m.get("sign", 1.0)) * (s + offs)


def decide(scores: np.ndarray, m: dict, *, batch_clamp: tuple[float, float] | None = None,
           min_batch: int = 8, clamp_mode: str = "median") -> np.ndarray:
    """Threshold scores; optionally clamp the fraction predicted robust in a batch.

    If ``batch_clamp=(lo, hi)`` and the batch has at least ``min_batch`` items, and the
    fraction of robust predictions falls outside [lo, hi], the threshold is replaced:

    * ``clamp_mode="median"``: by the batch median, so that about half of the batch is
      predicted robust (the organisers state that the evaluation split is close to balanced);
    * ``clamp_mode="edge"``: by the score quantile at the violated window edge, so that
      exactly ``lo`` (or ``hi``) of the batch is predicted robust.  With ``lo == hi == 0.5``
      this is the pure rank rule (top half of every batch predicted robust).
    """
    thr = float(m["threshold"])
    pred = scores >= thr
    if batch_clamp is not None and len(scores) >= min_batch:
        frac = float(pred.mean())
        lo, hi = float(batch_clamp[0]), float(batch_clamp[1])
        if frac < lo or frac > hi:
            if clamp_mode == "edge":
                target = lo if frac < lo else hi
                k = int(round(target * len(scores)))          # number of problems to call robust
                k = min(max(k, 0), len(scores))
                order = np.argsort(-scores, kind="stable")     # highest score first; ties by position
                pred = np.zeros(len(scores), dtype=bool)
                pred[order[:k]] = True
            else:
                med = float(np.median(scores))
                pred = scores > med
                # if too many ties at the median, fall back to >= to avoid all-False
                if pred.sum() == 0:
                    pred = scores >= med
    return pred
