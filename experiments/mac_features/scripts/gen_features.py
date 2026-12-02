"""Stage 2: generation-based uncertainty features on MPS, resumable per (model, problem).

Reuses the organizers' GenerationConfidenceCollector and metrics (the 14 artifact features) and
adds extras (length, cap hit, boxed answer, self-correction counts, late-entropy stats, spikes).
Output: ~/neurips/aimo/work/features/<safe_model_id>.jsonl (one line per problem, appended as
generations finish), generations/<safe_model_id>/<problem_id>.txt (full text) and .npz (per-token
entropy / logprob / top1 / margin as float16).
"""
from __future__ import annotations

import argparse
import re
import time
import traceback

from common import (WORK, append_jsonl, load_model_and_tokenizer, load_problems, log, model_revision,  # noqa: I001
                    mps_mem_gb, read_jsonl, safe_model_id)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.generation.logits_process import LogitsProcessorList  # noqa: E402

from uncertainty_profile.config import GenerationConfidenceConfig  # noqa: E402
from uncertainty_profile.extraction import (GenerationConfidenceCollector, _token_id_set,  # noqa: E402
                                            build_valid_token_mask, format_problem)

SELF_CORR = {
    "wait": r"\bwait\b",
    "hmm": r"\bhmm+\b",
    "actually": r"\bactually\b",
    "recheck": r"\b(re-?check|double-?check|re-?verify|re-?examine|reconsider|recompute|re-?calculate|let me check|let me verify|verify)\b",
    "mistake": r"\b(mistake|error|wrong|incorrect)\b",
    "alternatively": r"\b(alternatively|another (way|approach)|on second thought|hold on)\b",
}
BOXED = re.compile(r"\\boxed\s*\{")
FINAL = re.compile(r"(final answer|\bANSWER\s*:|\*\*answer\*\*|the answer is)", re.I)
DTYPE_FALLBACK = ["bfloat16", "float16", "float32"]


def extra_features(text: str, ent: np.ndarray, lp: np.ndarray, hit_cap: bool, prompt_tokens: int) -> dict:
    f: dict = {}
    n = int(ent.size)
    f["gen_num_tokens"] = n
    f["gen_hit_cap"] = int(hit_cap)
    f["gen_prompt_tokens"] = int(prompt_tokens)
    f["has_boxed"] = int(bool(BOXED.search(text)))
    f["n_boxed"] = len(BOXED.findall(text))
    f["has_final_answer_marker"] = int(bool(FINAL.search(text)))
    f["has_think_close"] = int("</think>" in text)
    low = text.lower()
    tot = 0
    for k, pat in SELF_CORR.items():
        c = len(re.findall(pat, low))
        f[f"n_{k}"] = c
        tot += c
    f["n_self_correction_total"] = tot
    f["self_correction_per_1k_tokens"] = 1000.0 * tot / max(n, 1)
    keys = ["ent_last256_mean", "ent_last256_min", "ent_last256_max", "ent_last256_std", "ent_first256_mean",
            "ent_std", "ent_max", "n_ent_spikes_abs2", "n_ent_spikes_abs3", "frac_ent_spikes_abs3",
            "n_ent_spikes_rel2sd", "ent_slope", "lp_last256_mean", "lp_slope"]
    if n == 0:
        for k in keys:
            f[k] = float("nan")
        return f
    last = ent[-256:]
    f["ent_last256_mean"] = float(last.mean())
    f["ent_last256_min"] = float(last.min())
    f["ent_last256_max"] = float(last.max())
    f["ent_last256_std"] = float(last.std())
    f["ent_first256_mean"] = float(ent[:256].mean())
    mu, sd = float(ent.mean()), float(ent.std())
    f["ent_std"] = sd
    f["ent_max"] = float(ent.max())
    f["n_ent_spikes_abs2"] = int((ent > 2.0).sum())
    f["n_ent_spikes_abs3"] = int((ent > 3.0).sum())
    f["frac_ent_spikes_abs3"] = float((ent > 3.0).mean())
    f["n_ent_spikes_rel2sd"] = int((ent > mu + 2 * sd).sum())
    x = np.linspace(0.0, 1.0, n)
    f["ent_slope"] = float(np.polyfit(x, ent, 1)[0]) if n > 1 else 0.0
    f["lp_last256_mean"] = float(lp[-256:].mean())
    f["lp_slope"] = float(np.polyfit(x, lp, 1)[0]) if n > 1 else 0.0
    return f


def generate_batch(model, tok, texts, *, max_new_tokens, cfg, eos_value, eos_ids):
    fmt = [format_problem(tok, t, role="user") for t in texts]
    enc = tok(fmt, padding=True, truncation=True, max_length=2048, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    plen = int(enc["input_ids"].shape[1])
    prompt_tokens = enc["attention_mask"].sum(dim=1).tolist()
    collector = GenerationConfidenceCollector()
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=False,
            logits_processor=LogitsProcessorList([collector]),
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_value,
            use_cache=True,
        )
    rows, gen_ids = collector.compute_features(
        sequences=out.sequences, prompt_length=plen, pad_token_id=tok.pad_token_id,
        eos_token_ids=eos_ids, config=cfg,
    )
    sel_lp = torch.stack(collector.selected_log_probs, dim=1).float().cpu()
    ent = torch.stack(collector.entropy, dim=1).float().cpu()
    top1 = torch.stack(collector.top1_probs, dim=1).float().cpu()
    marg = torch.stack(collector.top2_margins, dim=1).float().cpu()
    mask = build_valid_token_mask(gen_ids, pad_token_id=tok.pad_token_id, eos_token_ids=eos_ids)
    texts_out = tok.batch_decode(gen_ids, skip_special_tokens=True)
    n_steps = int(gen_ids.shape[1])
    results = []
    for i in range(len(texts)):
        m = mask[i]
        hit_cap = bool(n_steps >= max_new_tokens and bool(m.all()))
        results.append(dict(
            metrics=rows[i], ent=ent[i][m].numpy(), lp=sel_lp[i][m].numpy(), top1=top1[i][m].numpy(),
            margin=marg[i][m].numpy(), text=texts_out[i], hit_cap=hit_cap,
            prompt_tokens=int(prompt_tokens[i]), n_steps=n_steps,
        ))
    del out, enc, collector
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--buckets", default="0,1,2,3", help="problem buckets: 0 train,1 val,2 sf,3 math")
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--deadline-epoch", type=float, default=None, help="do not start a new batch after this unix time")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    sid = safe_model_id(args.model_id)
    feat_path = WORK / "features" / f"{sid}.jsonl"
    gen_dir = WORK / "generations" / sid
    gen_dir.mkdir(parents=True, exist_ok=True)
    buckets = {int(b) for b in args.buckets.split(",")}
    problems = [p for p in load_problems() if p["bucket"] in buckets][: args.max_problems]
    done_rows = read_jsonl(feat_path)
    done = {r["problem_id"] for r in done_rows if r.get("settings", {}).get("max_new_tokens") == args.max_new_tokens}
    todo = [p for p in problems if p["problem_id"] not in done]
    log(f"{sid}: {len(problems)} problems in buckets {sorted(buckets)}, {len(done)} already done, {len(todo)} to do; "
        f"max_new_tokens={args.max_new_tokens} batch={args.batch_size} dtype={args.dtype}")
    if not todo:
        log(f"STAGE_DONE {sid} nothing to do")
        return

    cfg = GenerationConfidenceConfig(max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    # NOTE: cfg.validate() is NOT called (it insists on the static CUDA cache); only the metric params are used.
    dtypes = DTYPE_FALLBACK[DTYPE_FALLBACK.index(args.dtype):]
    dtype = dtypes[0]
    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model_id, device="mps", dtype=dtype)
    rev = model_revision(args.model_id)
    log(f"loaded {args.model_id} rev={rev} dtype={dtype} class={type(model).__name__} in {time.time()-t0:.1f}s mem={mps_mem_gb()}")
    eos_value = getattr(model.generation_config, "eos_token_id", None)
    if eos_value is None:
        eos_value = tok.eos_token_id
    eos_ids = _token_id_set(eos_value) | _token_id_set(tok.eos_token_id)
    # stop on the union of generation-config and tokenizer EOS ids (superset of the organizers' choice)
    eos_value = sorted(eos_ids)
    log(f"eos ids={eos_value} pad={tok.pad_token_id} eos_tokens={[tok.convert_ids_to_tokens(i) for i in eos_value]}")

    settings = dict(device="mps", dtype=dtype, max_new_tokens=args.max_new_tokens, max_prompt_length=2048,
                    batch_size=args.batch_size, seed=args.seed, do_sample=False, chat_template_role="user",
                    min_k_fraction=cfg.min_k_fraction, high_conf_threshold=cfg.high_conf_threshold,
                    low_conf_threshold=cfg.low_conf_threshold, cache_implementation="dynamic",
                    torch=torch.__version__, revision=rev)

    total_tokens = 0
    total_time = 0.0
    n_ok = 0
    n_fail = 0
    i = 0
    bs = args.batch_size
    first_batch = True
    while i < len(todo):
        if args.deadline_epoch and time.time() > args.deadline_epoch:
            log(f"STAGE_DEADLINE {sid}: stopping before problem index {i}/{len(todo)}")
            break
        batch = todo[i:i + bs]
        t1 = time.time()
        try:
            res = generate_batch(model, tok, [p["problem"] for p in batch], max_new_tokens=args.max_new_tokens,
                                 cfg=cfg, eos_value=eos_value, eos_ids=eos_ids)
            if first_batch and any(np.isnan(r["ent"]).any() for r in res):
                raise FloatingPointError("NaN entropies in first batch")
        except Exception as e:
            log(f"BATCH_FAIL idx={i} bs={bs} dtype={dtype}: {type(e).__name__}: {str(e)[:300]}")
            append_jsonl(WORK / "features" / f"{sid}.failures.jsonl", dict(
                problem_ids=[p["problem_id"] for p in batch], dtype=dtype, batch_size=bs,
                error=f"{type(e).__name__}: {str(e)[:500]}", trace=traceback.format_exc()[-3000:], ts=time.time()))
            torch.mps.empty_cache()
            if first_batch and len(dtypes) > 1:
                dtypes = dtypes[1:]
                dtype = dtypes[0]
                settings["dtype"] = dtype
                log(f"reloading with dtype={dtype}")
                del model
                torch.mps.empty_cache()
                model, tok = load_model_and_tokenizer(args.model_id, device="mps", dtype=dtype)
                continue
            if bs > 1:
                log("retrying this batch with batch_size=1")
                bs = 1
                continue
            n_fail += len(batch)
            i += len(batch)
            bs = args.batch_size
            continue
        dt = time.time() - t1
        first_batch = False
        ntok = sum(int(r["ent"].size) for r in res)
        total_tokens += ntok
        total_time += dt
        for p, r in zip(batch, res):
            feats = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in r["metrics"].items()}
            feats.update(extra_features(r["text"], r["ent"], r["lp"], r["hit_cap"], r["prompt_tokens"]))
            pid = p["problem_id"]
            (gen_dir / f"{pid}.txt").write_text(r["text"], encoding="utf-8")
            np.savez(gen_dir / f"{pid}.npz", entropy=r["ent"].astype(np.float16),
                     logprob=r["lp"].astype(np.float16), top1_prob=r["top1"].astype(np.float16),
                     top2_margin=r["margin"].astype(np.float16))
            append_jsonl(feat_path, dict(
                problem_id=pid, problem_hash=p["problem_hash"], source=p["source"], bucket=p["bucket"],
                sources=p["sources"], model_id=args.model_id, safe_model_id=sid, settings=settings,
                features=feats, gen_num_tokens=int(r["ent"].size), hit_cap=r["hit_cap"],
                n_steps=r["n_steps"], batch_elapsed_s=round(dt, 2), elapsed_s=round(dt / len(batch), 2),
                batch_toks_per_s=round(ntok / dt, 2), preview=r["text"][:300], ts=time.time(),
            ))
            n_ok += 1
        i += len(batch)
        bs = args.batch_size
        log(f"{sid}: {i}/{len(todo)} done (+{len(batch)}), batch {ntok} tok in {dt:.0f}s = {ntok/dt:.1f} tok/s, "
            f"cum {total_tokens/max(total_time,1e-9):.1f} tok/s, hit_cap={[r['hit_cap'] for r in res]}, "
            f"len={[int(r['ent'].size) for r in res]}, mem={mps_mem_gb()}")
        torch.mps.empty_cache()
    log(f"STAGE_END {sid}: ok={n_ok} fail={n_fail} tokens={total_tokens} gen_time={total_time:.0f}s "
        f"mean_toks_per_s={total_tokens/max(total_time,1e-9):.2f}")
    if i >= len(todo):
        log(f"STAGE_DONE {sid}")


if __name__ == "__main__":
    main()
