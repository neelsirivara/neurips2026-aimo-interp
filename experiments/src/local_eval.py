"""Local re-implementation of the Codabench ingestion + scoring pipeline.

Mirrors ``components/ingestion_program/ingestion.py`` and
``components/scoring_program/scoring.py`` of the organisers' getting-started kit
(read, then re-implemented here so that nothing is executed from _downloads/):

* cases are grouped by (model_id, reasoning_effort) in first-appearance order,
  one ``are_robust`` call per group;
* a batch is valid only if the result is a ``list`` of exactly ``len(problems)``
  real ``bool`` values; exceptions invalidate the whole batch;
* scores: accuracy = correct / n_labels, coverage = valid / n_labels,
  invalid_predictions = n_labels - valid (+ structural errors, none here).

Usage:
  python -I local_eval.py --bundle ../../submission/bundle --cases val_sample [--runs 2] [--no-encoder] [--tag NAME]
  (--bundle may be any directory with solution.py at its root, e.g. an unzipped aimo_main.zip; the summary
   goes to results/local_eval_<tag>.json, per-run predictions to results/local_eval/<tag>_run<i>.json)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time

from common import DATA, RESULTS, SUBMISSION, HF_MODELS, dump_json, repo_rel


def load_cases(path):
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def load_solution(bundle_dir):
    spec = importlib.util.spec_from_file_location("participant_solution", bundle_dir / "solution.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "are_robust", None)):
        raise SystemExit("solution.py must define callable are_robust")
    return module


def ingest(bundle_dir, cases):
    sys.path.insert(0, str(bundle_dir.resolve()))
    solution = load_solution(bundle_dir)
    params = inspect.signature(solution.are_robust).parameters.values()
    accepts_effort = any(p.kind == inspect.Parameter.VAR_KEYWORD or (
        p.name == "reasoning_effort" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                                    inspect.Parameter.KEYWORD_ONLY)) for p in params)
    batches = {}
    for i, c in enumerate(cases):
        effort = c.get("reasoning_effort", "default") if accepts_effort else "default"
        batches.setdefault((c["model_id"], effort), []).append((i, c))
    preds = [{"id": c["id"], "is_robust": False, "valid": False} for c in cases]
    failures = 0
    timings = []
    for (mid, effort), batch in batches.items():
        bp, bv = [False] * len(batch), [False] * len(batch)
        t0 = time.time()
        try:
            problems = [c["problem"] for _, c in batch]
            res = (solution.are_robust(mid, reasoning_effort=effort, problems=problems)
                   if accepts_effort else solution.are_robust(mid, problems))
            if type(res) is list and len(res) == len(problems) and all(type(r) is bool for r in res):
                bp, bv = res, [True] * len(batch)
        except Exception as exc:  # noqa: BLE001
            print(f"[local_eval] batch {mid}|{effort} raised {exc!r}", file=sys.stderr)
        timings.append({"model_id": mid, "effort": effort, "n": len(batch), "seconds": round(time.time() - t0, 3)})
        failures += bv.count(False)
        for (i, c), p, v in zip(batch, bp, bv):
            preds[i] = {"id": c["id"], "is_robust": p, "valid": v}
    return preds, failures, timings


def score(labels, preds):
    by_id = {p["id"]: p for p in preds}
    correct = covered = 0
    for cid, lab in labels.items():
        row = by_id.get(cid)
        if row is None or type(row.get("valid")) is not bool or not row["valid"]:
            continue
        if type(row.get("is_robust")) is not bool:
            continue
        covered += 1
        correct += int(row["is_robust"] == lab)
    total = len(labels)
    extra = set(by_id) - set(labels)
    return {"accuracy": correct / total, "coverage": covered / total,
            "invalid_predictions": (total - covered) + len(extra)}


def single_run(bundle_dir, case_dir, out_path):
    cases = load_cases(case_dir / "input" / "cases.jsonl")
    labels = {}
    with open(case_dir / "reference" / "labels.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                labels[r["id"]] = r["is_robust"]
    t0 = time.time()
    preds, failures, timings = ingest(bundle_dir, cases)
    wall = time.time() - t0
    sc = score(labels, preds)
    # balanced accuracy for information (not an official metric)
    tp = tn = fp = fn = 0
    for p in preds:
        if not p["valid"]:
            continue
        y, yh = labels[p["id"]], p["is_robust"]
        tp += y and yh; tn += (not y) and (not yh); fp += (not y) and yh; fn += y and (not yh)
    bal = 0.5 * ((tp / (tp + fn) if tp + fn else 0.0) + (tn / (tn + fp) if tn + fp else 0.0))
    try:
        sol = sys.modules.get("participant_solution")
        calls = sol._PREDICTOR.calls if sol is not None and sol._PREDICTOR is not None else []
    except Exception:  # noqa: BLE001
        calls = []
    out = {"scores": sc, "balanced_accuracy": bal, "n_cases": len(cases), "n_labels": len(labels),
           "n_batches": len(timings), "wall_seconds": round(wall, 2), "batch_timings": timings,
           "levels_used": sorted({c.get("level") for c in calls}) if calls else None,
           "calls": [{k: v for k, v in c.items() if k != "t0"} for c in calls],
           "predictions": preds, "encoder_disabled": os.environ.get("AIMO_ROBUST_DISABLE_ENCODER") == "1"}
    dump_json(out, out_path)
    print(json.dumps({"scores": sc, "balanced_accuracy": round(bal, 4), "wall_seconds": out["wall_seconds"],
                      "levels_used": out["levels_used"]}, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(SUBMISSION / "bundle"))
    ap.add_argument("--cases", default="val_sample", help="subdir of results/data with input/ and reference/")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-encoder", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--_single", default="")
    args = ap.parse_args()
    bundle = _Path(args.bundle).resolve()
    case_dir = DATA / args.cases
    tag = args.tag or (args.cases + ("_noenc" if args.no_encoder else ""))
    if args._single:
        single_run(bundle, case_dir, _Path(args._single))
        return
    env = dict(os.environ)
    env.setdefault("AIMO_ROBUST_HF_CACHE", str(HF_MODELS))
    env.setdefault("AIMO_ROBUST_THREADS", "5")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.no_encoder:
        env["AIMO_ROBUST_DISABLE_ENCODER"] = "1"
    outs = []
    for r in range(args.runs):
        out_path = RESULTS / "local_eval" / f"{tag}_run{r}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-I", __file__, "--bundle", str(bundle), "--cases", args.cases,
               "--_single", str(out_path)]
        print("[local_eval] run", r, " ".join(cmd[-4:]), flush=True)
        subprocess.run(cmd, check=True, env=env)
        with open(out_path, encoding="utf-8") as f:
            outs.append(json.load(f))
    summary = {"tag": tag, "cases": args.cases, "bundle": repo_rel(bundle), "runs": len(outs),
               "scores": outs[0]["scores"], "balanced_accuracy": outs[0]["balanced_accuracy"],
               "wall_seconds": [o["wall_seconds"] for o in outs], "levels_used": outs[0]["levels_used"],
               "n_cases": outs[0]["n_cases"],
               "deterministic": all(o["predictions"] == outs[0]["predictions"] for o in outs[1:]) if len(outs) > 1 else None,
               "frac_pred_robust": sum(p["is_robust"] for p in outs[0]["predictions"]) / len(outs[0]["predictions"]),
               "clamped_batches": sum(1 for c in (outs[0]["calls"] or []) if c.get("clamped"))}
    dump_json(summary, RESULTS / f"local_eval_{tag}.json")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
