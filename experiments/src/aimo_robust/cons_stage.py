"""Optional round-4 stage: perturbation consistency of the judged model, stacked on Level 1.

Enabled only when ``manifest["consistency"]`` names an artifact (``artifacts/consistency.json``).
For a call whose ``model_id`` is in the artifact's ``models`` list, the judged model is loaded
from the worker's offline cache, :func:`aimo_robust.consistency.run_units` computes the
consistency features for as many problems as the time guard allows, and those problems get the
stacked score ``stacker([text_logit, features])``; every other problem keeps the Level-1 text
logit.  Any exception -> the Level-1 scores unchanged.

Time guard (all seconds, from the artifact; defaults in brackets):
  * hard stop = import time + ``budget_s`` [3600] - ``reserve_s`` [900]: no unit starts after it;
  * per call: deadline = min(hard stop, call start + ``per_model_cap_s`` [600]);
  * a unit (``gen_batch`` sequences = whole problems x 7 variants) starts only if the previous
    unit's duration (first unit: ``unit_time_guess_s``) still fits before the deadline;
  * no CUDA device -> skipped (the stage never runs a 4-8B model on CPU; a local Mac test may set
    ``AIMO_ROBUST_CONSISTENCY_DEVICE=mps``), unless
    ``AIMO_ROBUST_CONSISTENCY_MOCK=1`` (local contract tests): then no model is loaded and every
    problem gets the training medians as features, which exercises the stacking path only.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

T_IMPORT = time.time()


def _log(msg: str) -> None:
    print(f"[aimo_robust.cons_stage] {msg}", file=sys.stderr, flush=True)


class ConsistencyStage:
    def __init__(self, root: Path, rel_path: str):
        with open(Path(root) / rel_path, encoding="utf-8") as f:
            a = json.load(f)
        self.art = a
        self.features = list(a["features"])                  # CONS feature names (after the text logit)
        self.mu = np.asarray(a["mu"], dtype=np.float64)        # over [text_logit] + features
        self.sd = np.asarray(a["sd"], dtype=np.float64)
        self.coef = np.asarray(a["coef"], dtype=np.float64)
        self.intercept = float(a["intercept"])
        self.medians = np.asarray(a["medians"], dtype=np.float64)
        self.models = set(a["models"])
        self.budget_s = float(a.get("budget_s", 3600))
        self.reserve_s = float(a.get("reserve_s", 900))
        self.per_model_cap_s = float(a.get("per_model_cap_s", 600))
        self.unit_time_guess_s = float(a.get("unit_time_guess_s", 60))
        self.t_max = int(a.get("t_max", 512))
        self.checkpoints = tuple(int(x) for x in a.get("checkpoints", (0, 128, 512)))
        self.gen_batch = int(a.get("gen_batch", 70))
        self.force_batch = int(a.get("force_batch", 70))
        self.calls: list[dict] = []

    def applicable(self, model_id: str) -> bool:
        return model_id in self.models

    def _stack(self, text_logit: np.ndarray, F: np.ndarray) -> np.ndarray:
        F = np.where(np.isnan(F), self.medians, F)
        Z = np.column_stack([text_logit, F])
        return ((Z - self.mu) / self.sd) @ self.coef + self.intercept

    def combine(self, model_id: str, problems: list[str], text_logit: np.ndarray) -> np.ndarray:
        info = {"model_id": model_id, "n": len(problems), "n_with_features": 0, "mode": "skip"}
        t0 = time.time()
        out = np.asarray(text_logit, dtype=np.float64).copy()
        try:
            if os.environ.get("AIMO_ROBUST_CONSISTENCY_MOCK", "") == "1":
                F = np.tile(self.medians, (len(problems), 1))
                out = self._stack(out, F)
                info.update(mode="mock", n_with_features=len(problems))
                _log(f"MOCK mode: no model call, median features for {len(problems)} problems")
                return out
            import torch

            device = os.environ.get("AIMO_ROBUST_CONSISTENCY_DEVICE", "") or "cuda"   # "mps": local Mac test only
            if device == "cuda" and not torch.cuda.is_available():
                _log("no CUDA device; consistency stage skipped (text model only)")
                return out
            hard_stop = T_IMPORT + self.budget_s - self.reserve_s
            deadline = min(hard_stop, t0 + self.per_model_cap_s)
            if time.time() + self.unit_time_guess_s > deadline:
                _log(f"not enough time left ({deadline - time.time():.0f}s); text model only")
                info["mode"] = "no_time"
                return out
            from .consistency import load_judged_model, problem_features, run_units

            tok, model, eos_ids = load_judged_model(model_id, device=device, local_files_only=True)
            try:
                uniq = list(dict.fromkeys(problems))
                recs = run_units(model, tok, eos_ids, uniq, t_max=self.t_max, checkpoints=self.checkpoints,
                                 gen_batch=self.gen_batch, force_batch=self.force_batch, deadline=deadline,
                                 unit_time_guess=self.unit_time_guess_s)
            finally:
                del model
                gc.collect()
                try:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    elif device == "mps":
                        torch.mps.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            feats = {}
            for p, r in zip(uniq, recs):
                if r is None:
                    continue
                try:
                    fd = problem_features(r)
                    feats[p] = np.asarray([fd.get(k, np.nan) for k in self.features], dtype=np.float64)
                except Exception as exc:  # noqa: BLE001
                    _log(f"feature error ({exc!r}); problem keeps the text score")
            idx = [i for i, p in enumerate(problems) if p in feats]
            if idx:
                F = np.stack([feats[problems[i]] for i in idx])
                st = self._stack(out[idx], F)
                if np.all(np.isfinite(st)):
                    out[idx] = st
                    info["n_with_features"] = len(idx)
            info["mode"] = device
        except Exception as exc:  # noqa: BLE001
            _log(f"consistency stage failed ({exc!r}); text model only")
            info["mode"] = f"error:{type(exc).__name__}"
            out = np.asarray(text_logit, dtype=np.float64).copy()
        finally:
            info["seconds"] = round(time.time() - t0, 2)
            self.calls.append(info)
            _log(f"{model_id}: {info}")
        return out
