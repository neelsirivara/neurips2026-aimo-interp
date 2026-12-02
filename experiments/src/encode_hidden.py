"""Encode every unique problem once with the shared encoder and cache the result.

Cache layout: experiments/results/cache/hidden/<pkey>.npz with arrays
``last`` [L+1, d], ``mean`` [L+1, d], ``wb`` [n_wb]; plus ``encode_meta.json``.
Re-running skips problems already cached, so the step is incremental.

Usage:  python -I encode_hidden.py [--limit N] [--dtype bfloat16|float32] [--threads 6]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import os
import time

import numpy as np

from common import CACHE, DATA, HF_MODELS, dump_json, load_json
from aimo_robust.encoder import ENCODER_ID, WB_FEATURE_NAMES, encode_problem, load_encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--only", default="", help="comma-separated pkeys")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    problems = load_json(DATA / "problems.json")
    if args.only:
        keep = set(args.only.split(","))
        problems = [p for p in problems if p["pkey"] in keep]
    out_dir = CACHE / "hidden"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in problems if not (out_dir / f"{p['pkey']}.npz").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(problems)} problems, {len(todo)} to encode", flush=True)
    if not todo:
        return
    tok, model = load_encoder(ENCODER_ID, local_files_only=True, cache_dir=str(HF_MODELS),
                              prefer_dtype=args.dtype, num_threads=args.threads)
    import torch

    meta_path = out_dir / "encode_meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    meta.update({
        "encoder_id": ENCODER_ID,
        "dtype": args.dtype,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "model_class": type(model).__name__,
        "wb_feature_names": list(WB_FEATURE_NAMES),
        "prompt_example": tok.apply_chat_template([{"role": "user", "content": "PROBLEM"}],
                                                   tokenize=False, add_generation_prompt=True),
    })
    times = []
    for i, p in enumerate(todo):
        t0 = time.time()
        res = encode_problem(tok, model, p["problem"])
        dt = time.time() - t0
        times.append(dt)
        np.savez(out_dir / f"{p['pkey']}.npz", last=res["last"], mean=res["mean"], wb=res["wb"],
                 n_tokens=np.asarray(res["n_tokens"]))
        print(f"[{i + 1}/{len(todo)}] {p['pkey']} tokens={res['n_tokens']} layers={res['last'].shape[0]} "
              f"d={res['last'].shape[1]} {dt:.1f}s", flush=True)
        meta.setdefault("per_problem_seconds", {})[p["pkey"]] = dt
        meta["n_layers_plus_embedding"] = int(res["last"].shape[0])
        meta["hidden_dim"] = int(res["last"].shape[1])
        dump_json(meta, meta_path)
    print(f"done: mean {np.mean(times):.1f}s / problem, total {np.sum(times):.0f}s", flush=True)


if __name__ == "__main__":
    main()
