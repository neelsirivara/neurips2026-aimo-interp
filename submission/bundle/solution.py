"""Codabench entry point -- AIMO Interpretability Challenge.

Shared-encoder robustness prediction with a strict fallback chain.  See
``aimo_robust/infer.py`` for the pipeline and ``artifacts/manifest.json`` for
the shipped levels.  Everything here is deterministic: no sampling, no
generation, one forward pass per unique problem (when the hidden-state level is
enabled) and plain-numpy linear scoring.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Deterministic cuBLAS workspaces must be requested before torch initialises CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from aimo_robust.infer import Predictor, log  # noqa: E402

_PREDICTOR: Predictor | None = None
_T_START = time.time()


def _predictor() -> Predictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        t0 = time.time()
        _PREDICTOR = Predictor(_HERE)
        log(f"artifacts loaded in {time.time() - t0:.2f}s: "
            f"{[a['name'] for a in _PREDICTOR.levels]} + prior")
    return _PREDICTOR


def are_robust(model_id: str, reasoning_effort: str = "default", problems: list[str] | None = None) -> list[bool]:
    """Return one Python bool per problem (True = robust), preserving order."""
    if problems is None:  # legacy two-argument call: are_robust(model_id, problems)
        problems, reasoning_effort = list(reasoning_effort), "default"  # type: ignore[arg-type]
    problems = [str(p) for p in problems]
    t0 = time.time()
    try:
        preds = _predictor().predict(model_id, reasoning_effort, problems)
    except Exception as exc:  # noqa: BLE001  -- last-resort guard, should be unreachable
        log(f"predict raised {exc!r}; returning majority prior")
        preds = [True] * len(problems)
    if len(preds) != len(problems):
        preds = (preds + [True] * len(problems))[: len(problems)]
    out = [bool(p) for p in preds]
    log(f"are_robust({model_id!r}, {reasoning_effort!r}, n={len(problems)}) -> "
        f"{sum(out)} robust in {time.time() - t0:.2f}s (elapsed since import {time.time() - _T_START:.1f}s)")
    return out
