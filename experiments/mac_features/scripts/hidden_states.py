"""Stage 3: hidden-state features. One forward pass per (model, problem, prompt variant).

Stores, for every `--layer-stride`-th layer (plus the final layer), the last-prompt-token hidden
state and the mean over prompt tokens, as float16 .npy under ~/neurips/aimo/work/hidden/<safe_model_id>/.
Resumable: (problem_id, variant) pairs present in index.jsonl are skipped.
Variants: "user" = organizers' user-only chat template (what the Codabench runtime sees);
          "system" = baselines' encode.py prompt (solve.txt system prompt + user).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

from common import (BASELINES, WORK, append_jsonl, load_model_and_tokenizer, load_problems, log,  # noqa: I001
                    model_revision, mps_mem_gb, read_jsonl, safe_model_id, text_config)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from uncertainty_profile.extraction import format_problem  # noqa: E402

SYSTEM_PROMPT = (BASELINES / "prompts" / "solve.txt").read_text().strip()
FP16_MAX = 65504.0


def build_prompt(tok, text: str, variant: str) -> str:
    if variant == "user":
        return format_problem(tok, text, role="user")
    try:
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        return f"{SYSTEM_PROMPT}\n\n{text}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--layer-stride", type=int, default=4)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--buckets", default="0,1,2,3")
    ap.add_argument("--variants", default="user,system")
    args = ap.parse_args()

    torch.manual_seed(0)
    sid = safe_model_id(args.model_id)
    outdir = WORK / "hidden" / sid
    outdir.mkdir(parents=True, exist_ok=True)
    buckets = {int(b) for b in args.buckets.split(",")}
    problems = [p for p in load_problems() if p["bucket"] in buckets][: args.max_problems]
    variants = [v for v in args.variants.split(",") if v]

    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model_id, device="mps", dtype=args.dtype)
    cfg = text_config(model)
    n_layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    sel = sorted(set(list(range(0, n_layers + 1, args.layer_stride)) + [n_layers]))
    log(f"loaded {args.model_id} rev={model_revision(args.model_id)} in {time.time()-t0:.1f}s; "
        f"n_layers={n_layers} hidden={hidden} storing hidden_states indices {sel}")
    meta = dict(model_id=args.model_id, revision=model_revision(args.model_id), dtype=args.dtype,
                device="mps", n_layers=n_layers, hidden_size=hidden, layer_indices=sel,
                note="index i of hidden_states tuple: 0 = embeddings, i = output of block i",
                variants=variants, system_prompt=SYSTEM_PROMPT, max_prompt_length=2048, seed=0)
    (outdir / "layers.json").write_text(json.dumps(meta, indent=1))

    index_path = outdir / "index.jsonl"
    done = {(r["problem_id"], r["variant"]) for r in read_jsonl(index_path)}
    n_done = 0
    n_fail = 0
    for k, p in enumerate(problems):
        for variant in variants:
            if (p["problem_id"], variant) in done:
                continue
            try:
                prompt = build_prompt(tok, p["problem"], variant)
                enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
                enc = {kk: v.to("mps") for kk, v in enc.items()}
                t1 = time.time()
                with torch.inference_mode():
                    out = model(**enc, output_hidden_states=True, return_dict=True, use_cache=False)
                hs = out.hidden_states
                last = np.stack([hs[i][0, -1, :].float().cpu().numpy() for i in sel])
                mean = np.stack([hs[i][0].float().mean(dim=0).cpu().numpy() for i in sel])
                max_abs = float(max(np.abs(last).max(), np.abs(mean).max()))
                last16 = np.clip(last, -FP16_MAX, FP16_MAX).astype(np.float16)
                mean16 = np.clip(mean, -FP16_MAX, FP16_MAX).astype(np.float16)
                pid = p["problem_id"]
                np.save(outdir / f"{pid}__{variant}__last.npy", last16)
                np.save(outdir / f"{pid}__{variant}__mean.npy", mean16)
                append_jsonl(index_path, dict(
                    problem_id=pid, variant=variant, problem_hash=p["problem_hash"],
                    source=p["source"], bucket=p["bucket"], prompt_tokens=int(enc["input_ids"].shape[1]),
                    elapsed_s=round(time.time() - t1, 3), max_abs=max_abs,
                    clipped=bool(max_abs > FP16_MAX), any_nan=bool(np.isnan(last).any() or np.isnan(mean).any()),
                ))
                n_done += 1
                del out, hs
            except Exception as e:  # log and continue
                n_fail += 1
                log(f"FAIL {p['problem_id']} {variant}: {type(e).__name__}: {e}")
                append_jsonl(outdir / "failures.jsonl", dict(problem_id=p["problem_id"], variant=variant,
                                                             error=f"{type(e).__name__}: {e}",
                                                             trace=traceback.format_exc()[-2000:]))
        if (k + 1) % 20 == 0:
            log(f"{sid}: {k+1}/{len(problems)} problems, {n_done} new, {n_fail} failed, mem={mps_mem_gb()}")
    log(f"HIDDEN_DONE {sid}: {n_done} new pairs, {n_fail} failures, total index={len(read_jsonl(index_path))}")


if __name__ == "__main__":
    main()
