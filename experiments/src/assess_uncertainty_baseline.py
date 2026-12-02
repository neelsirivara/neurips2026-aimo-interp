"""Assess the organisers' uncertainty-profiling baseline as a per-model override (2026-10-22, idea 4).

The getting-started kit ships a fitted regressor for ``deepseek-ai/DeepSeek-R1-0528-Qwen3-8B``
(``uncertainty_artifacts/*.joblib``) that needs one greedy generation of up to 4,096 tokens per
problem on the evaluation GPU.  This script does NOT execute anything from ``_downloads/``: it
inspects the pickle byte stream with ``pickletools`` (no object is reconstructed), records the
facts stated in the kit README, derives a runtime envelope for the 30 private problems of that
model under explicit per-step latency assumptions, and compares the baseline's published CV
number with our text model's out-of-fold numbers on the same model's training rows.

Writes results/uncertainty_baseline_assessment.json.
Usage: python -I assess_uncertainty_baseline.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import io
import json
import pickletools
import re
import zlib

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import cv as cvmod
from common import KIT, RESULTS, dump_json

ART = KIT / "solutions" / "uncertainty-profiling" / "uncertainty_artifacts" / "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B.joblib"
DEEPSEEK_GROUP = "aimo|deepseek-ai/DeepSeek-R1-0528-Qwen3-8B|default"


def inspect_pickle(path) -> dict:
    raw = path.read_bytes()
    try:
        data = zlib.decompress(raw)
        compressed = True
    except zlib.error:
        data, compressed = raw, False
    out = io.StringIO()
    try:
        pickletools.dis(io.BytesIO(data), out=out, annotate=0)
    except Exception as exc:  # noqa: BLE001  -- joblib streams trail numpy buffers after STOP
        out.write(f"\n# dis stopped: {exc!r}\n")
    txt = out.getvalue()
    strings = re.findall(r"(?:SHORT_BINUNICODE|BINUNICODE|BINUNICODE8)\s+'([^']{1,160})'", txt)
    classes = []
    for i in range(len(strings) - 1):
        if "." in strings[i] and strings[i + 1][:1].isupper() and strings[i].split(".")[0] in ("sklearn", "numpy", "joblib"):
            classes.append(f"{strings[i]}.{strings[i + 1]}")
    ints = {}
    for key in ("max_prompt_length", "max_new_tokens", "batch_size"):
        mm = re.search(re.escape(f"'{key}'") + r".*?BININT[12]?\s+(\d+)", txt, re.S)
        ints[key] = int(mm.group(1)) if mm else None
    feats = [s for s in strings if s.startswith("generation_") and s != "generation_config"]
    return {"bytes_compressed": len(raw), "bytes_decompressed": len(data), "zlib_compressed": compressed,
            "n_feature_names": len(dict.fromkeys(feats)), "feature_names": list(dict.fromkeys(feats)),
            "classes_referenced": sorted(set(classes)), "generation_config_ints": ints,
            "model_id_in_artifact": next((s for s in strings if s.startswith("deepseek-ai/")), None),
            "artifact_type": next((s for s in strings if s == "uncertainty_regressor"), None)}


def main() -> None:
    insp = inspect_pickle(ART) if ART.exists() else {"missing": str(ART)}
    readme = (KIT / "solutions" / "uncertainty-profiling" / "README.md").read_text(encoding="utf-8") if ART.exists() else ""
    quoted = {}
    for key, pat in (("decision_threshold", r"decision threshold is `([0-9.]+)`"), ("cv_balanced_accuracy", r"balanced accuracy is `([0-9.]+)`"),
                     ("cv_accuracy", r"plain accuracy is `([0-9.]+)`"), ("cv_mae", r"MAE is `([0-9.]+)`")):
        mm = re.search(pat, readme)
        quoted[key] = float(mm.group(1)) if mm else None
    quoted["training_data"] = "aimo-interp/augmented-sample-math-agg (Hendrycks MATH, qwen3-8b:low, strict public label rule), 5-fold StratifiedGroupKFold"
    quoted["estimator"] = "Random Forest, 500 trees, unlimited depth (README)"
    license_files = sorted(p.name for p in KIT.glob("LICENSE*")) if KIT.exists() else []

    # ---- runtime envelope for the DeepSeek batch(es) on the evaluation worker
    n_problems = 30
    bs = (insp.get("generation_config_ints") or {}).get("batch_size") or 8
    max_new = (insp.get("generation_config_ints") or {}).get("max_new_tokens") or 4096
    n_batches = int(np.ceil(n_problems / bs))
    # per-step latency assumptions for an 8B bf16 model, batch 8, static KV cache, HF generate (eager):
    # memory-bound floor ~16 GB of weights per step over ~1.6-1.8 TB/s (RTX PRO 6000 Blackwell) ~ 9-10 ms;
    # observed HF eager overhead typically lands at 25-50 ms per step.
    envelope = {}
    for label, ms in (("optimistic_20ms", 20), ("typical_35ms", 35), ("pessimistic_60ms", 60), ("worst_100ms", 100)):
        secs = n_batches * max_new * ms / 1000.0 + 5.0   # + model load from warm cache (~2-5 s)
        envelope[label] = {"per_step_ms": ms, "seconds_if_all_hit_cap": round(secs), "fraction_of_3600": round(secs / 3600, 3)}
    runtime = {"n_problems_assumed": n_problems, "batch_size": bs, "max_new_tokens": max_new, "n_batches": n_batches,
               "steps_if_all_hit_cap": n_batches * max_new, "envelope": envelope,
               "note": "R1-distilled models rarely stop before the cap on AIMO-level problems; the organisers designed these settings for their worker, so the baseline is expected to fit the 3600 s budget on its own. A hard wall-clock guard (e.g. stop generating after 2400 s and fall back to Level 1) would bound the risk."}

    # ---- our text model on the same model's training rows (LOFO OOF)
    ours = {}
    an_path = RESULTS / "analysis.json"
    name = None
    if an_path.exists():
        an = json.loads(an_path.read_text(encoding="utf-8"))
        name = an["best"]["L1"]["name"]
    for cand in ([name] if name else []) + ["L1_hand+tfidf_train+sf_fine_nointercepts"]:
        f = cvmod.oof_file(cvmod.OOF_DIR, cand)          # ':' -> '@' (see cv.oof_file)
        if f.exists():
            d = pd.read_csv(f)
            d = d[(d.group == DEEPSEEK_GROUP) & d.y.notna()]
            ours[cand] = {"n": int(len(d)), "accuracy": float((d.pred == d.y).mean()),
                          "balanced_accuracy": float(balanced_accuracy_score(d.y, d.pred)),
                          "auroc": float(roc_auc_score(d.y, d.score)) if d.y.nunique() == 2 else None,
                          "prevalence_robust": float(d.y.mean())}
    share = {"main_track_rows_for_deepseek": "30 of 210 (1 of 7 configurations)", "small_track_rows_for_deepseek": "30 of 120 (1 of 4 configurations)"}

    blockers = [
        "No LICENSE file in the getting-started repository (the Apache-2.0 LICENSE belongs to the separate baselines repository); redistributing the fitted joblib inside a public bundle has no stated permission.",
        "The artifact is a pickle: loading it executes third-party code at import time, which the bundle policy (JSON artifacts only, no pickles) and the house rule (never run code from _downloads/) both exclude.",
        "Cannot be validated locally: one 4,096-token greedy generation of an 8B model takes on the order of an hour per problem on this CPU, so the regressor's behaviour on AIMO problems and under the official label rule is unknown; its 0.626 balanced accuracy was measured on MATH problems under the stricter public rule (74% non-robust) with a threshold tuned to that prevalence.",
        "It would replace a text model that is at least as good on the only comparable evidence (our LOFO OOF on the 10 DeepSeek training rows) for 14% (main) / 25% (small) of the test rows, while adding the only time-consuming, GPU-dependent and batch-order-sensitive component of the bundle.",
    ]
    out = {"decision": "not integrated", "artifact_inspection": insp, "readme_quoted": quoted, "kit_license_files": license_files,
           "runtime_envelope": runtime, "ours_on_deepseek_rows": ours, "test_share": share, "blockers": blockers,
           "what_would_change_the_decision": "A GPU session to run the generation features on the 10 (+ unlabelled) DeepSeek training rows and the 36 training problems, a LICENSE for the artifact, and a re-fit under the official label rule."}
    dump_json(out, RESULTS / "uncertainty_baseline_assessment.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("artifact_inspection",)}, indent=1)[:3000])
    print("classes:", insp.get("classes_referenced"), "features:", insp.get("n_feature_names"), insp.get("generation_config_ints"))


if __name__ == "__main__":
    main()
