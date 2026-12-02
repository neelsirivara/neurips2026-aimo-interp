"""Inference pipeline shared by the Codabench bundle and the local evaluator.

A :class:`Predictor` loads the JSON artifacts written by ``train_final.py`` and
answers ``are_robust`` calls with a strict fallback chain:

    manifest["artifacts"][0]  (e.g. level 2: shared-encoder hidden-state probe)
      -> manifest["artifacts"][1]  (level 1: black-box text model)
        -> per-configuration prior vote (always succeeds)

Every artifact is a plain-numpy linear scorer (see :mod:`aimo_robust.model`),
so the bundle depends only on the standard library, numpy and -- for the
hidden-state levels -- torch + transformers.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import model as linmodel
from .textfeat import CharNgramTfidf, hand_feature_matrix, length_feature_matrix

# Public sample datasets use Codabench aliases; the competition phase passes the
# Hugging Face ids verbatim.  Unknown ids fall back to ``default_offset``.
ALIASES: dict[str, tuple[str, str]] = {
    "qwen3-8b:low": ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default"),
    "qwen3-8b": ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default"),
    "gpt-oss-120b:low": ("openai/gpt-oss-120b", "low"),
    "gpt-oss-120b:medium": ("openai/gpt-oss-120b", "medium"),
    "gpt-oss-120b:high": ("openai/gpt-oss-120b", "high"),
    "gpt-oss-120b": ("openai/gpt-oss-120b", "default"),
}


def log(msg: str) -> None:
    print(f"[aimo_robust] {msg}", file=sys.stderr, flush=True)


def group_key(model_id: str, reasoning_effort: str | None) -> str:
    effort = (reasoning_effort or "default").strip() or "default"
    mid = model_id.strip()
    if mid in ALIASES:
        mid, eff2 = ALIASES[mid]
        if eff2 != "default" or effort == "default":
            effort = eff2
    elif mid.endswith(":low") and effort == "default":
        effort = "low"      # public-sample convention: the suffix encodes the effort (mirrors data.py)
    return f"aimo|{mid}|{effort}"


def _to_np(v):
    return None if v is None else np.asarray(v, dtype=np.float64)


def load_artifact(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        a = json.load(f)
    for k in ("mu", "sd", "coef", "pca_mean", "pca_components"):
        if k in a:
            a[k] = _to_np(a[k])
    a["tfidf_obj"] = CharNgramTfidf.from_dict(a["tfidf"]) if a.get("tfidf") else None
    a["path"] = str(path)
    return a


class Predictor:
    def __init__(self, bundle_dir: str | os.PathLike, *, allow_encoder: bool | None = None):
        self.root = Path(bundle_dir)
        with open(self.root / "artifacts" / "manifest.json", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.levels = [load_artifact(self.root / p) for p in self.manifest["artifacts"]]
        with open(self.root / self.manifest["prior"], encoding="utf-8") as f:
            self.prior = json.load(f)
        if allow_encoder is None:
            allow_encoder = os.environ.get("AIMO_ROBUST_DISABLE_ENCODER", "") != "1"
        self.allow_encoder = allow_encoder
        self._enc = None
        self._enc_error: str | None = None
        self._cache: dict[str, dict] = {}
        self.calls: list[dict] = []
        # optional round-4 stage (perturbation consistency of the judged model, stacked on Level 1)
        self.cons = None
        if self.manifest.get("consistency"):
            try:
                from .cons_stage import ConsistencyStage

                self.cons = ConsistencyStage(self.root, self.manifest["consistency"])
            except Exception as exc:  # noqa: BLE001
                log(f"consistency stage unavailable ({exc!r}); text model only")

    # ------------------------------------------------------------------ encoder
    def _encoder(self):
        if self._enc is not None:
            return self._enc
        if self._enc_error is not None:
            raise RuntimeError(f"encoder unavailable: {self._enc_error}")
        if not self.allow_encoder:
            self._enc_error = "disabled"
            raise RuntimeError("encoder disabled")
        try:
            from .encoder import load_encoder

            t0 = time.time()
            cache_dir = os.environ.get("AIMO_ROBUST_HF_CACHE") or None
            threads = int(os.environ.get("AIMO_ROBUST_THREADS", "0") or 0) or None
            tok, mdl = load_encoder(self.manifest["encoder_id"], local_files_only=True,
                                    cache_dir=cache_dir, num_threads=threads)
            self._enc = (tok, mdl)
            log(f"encoder ready in {time.time() - t0:.1f}s")
            return self._enc
        except Exception as exc:  # noqa: BLE001
            self._enc_error = repr(exc)
            log(f"encoder load failed: {self._enc_error}")
            raise

    def _encode(self, problems: list[str]) -> list[dict]:
        from .encoder import encode_problem

        tok, mdl = self._encoder()
        out = []
        t0 = time.time()
        n_new = 0
        for p in problems:
            r = self._cache.get(p)
            if r is None:
                r = encode_problem(tok, mdl, p)
                self._cache[p] = r
                n_new += 1
            out.append(r)
        if n_new:
            log(f"encoded {n_new} new problems in {time.time() - t0:.1f}s")
        return out

    # ----------------------------------------------------------------- features
    def features(self, art: dict, problems: list[str]) -> np.ndarray:
        blocks = []
        enc = None
        for b in art["blocks"]:
            if b == "hand":
                blocks.append(hand_feature_matrix(problems))
            elif b == "len":
                blocks.append(length_feature_matrix(problems))
            elif b == "tfidf":
                blocks.append(art["tfidf_obj"].transform(problems))
            elif b in ("hidden", "wb"):
                if enc is None:
                    enc = self._encode(problems)
                if b == "hidden":
                    blocks.append(np.stack([r[art["pooling"]][art["layer"]] for r in enc]).astype(np.float64))
                else:
                    blocks.append(np.stack([r["wb"] for r in enc]).astype(np.float64))
            else:
                raise KeyError(b)
        X = np.concatenate(blocks, axis=1)
        if X.shape[1] != art["mu"].shape[0]:
            raise ValueError(f"feature width {X.shape[1]} != artifact {art['mu'].shape[0]}")
        return X

    # ------------------------------------------------------------------ predict
    def predict(self, model_id: str, reasoning_effort: str | None, problems: list[str]) -> list[bool]:
        n = len(problems)
        g = group_key(model_id, reasoning_effort)
        info = {"model_id": model_id, "effort": reasoning_effort, "group": g, "n": n, "t0": time.time()}
        if n == 0:
            return []
        for art in self.levels:
            t0 = time.time()
            try:
                X = self.features(art, problems)
                s = linmodel.score(X, [g] * n, art)
                if not np.all(np.isfinite(s)):
                    raise ValueError("non-finite scores")
                if self.cons is not None and int(art.get("level", 0)) == 1 and self.cons.applicable(model_id):
                    s2 = self.cons.combine(model_id, problems, s)
                    if len(s2) == n and np.all(np.isfinite(s2)):
                        s = s2
                clamp = art.get("batch_clamp")
                pred = linmodel.decide(s, art, batch_clamp=tuple(clamp) if clamp else None,
                                       min_batch=int(art.get("min_batch", 8)),
                                       clamp_mode=str(art.get("clamp_mode", "median")))
                info.update(level=art["level"], name=art["name"], seconds=round(time.time() - t0, 2),
                            frac_robust=float(pred.mean()), clamped=bool(clamp) and
                            bool(abs(float((s >= art["threshold"]).mean()) - float(pred.mean())) > 1e-9))
                log(f"{g}: level {art['level']} ({art['name']}) n={n} robust={pred.mean():.2f} "
                    f"{info['seconds']}s")
                self.calls.append(info)
                return [bool(x) for x in pred.tolist()]
            except Exception as exc:  # noqa: BLE001
                log(f"{g}: level {art.get('level')} failed ({exc!r}); falling back")
                continue
        p = bool(self.prior["group_majority"].get(g, self.prior["default"]))
        info.update(level=0, name="prior", seconds=0.0, frac_robust=float(p))
        log(f"{g}: prior vote -> {p}")
        self.calls.append(info)
        return [p] * n
