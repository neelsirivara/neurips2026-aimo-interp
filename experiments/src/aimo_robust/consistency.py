"""Round 4: perturbation consistency of the judged model under budget forcing.

For every problem we build the original plus rule-based, answer-preserving variants
(:mod:`aimo_robust.perturb`), let the judged model think greedily for at most ``t_max``
tokens, and at each checkpoint ``b`` in ``checkpoints`` cut the reasoning at ``b`` tokens
(or at its own ``</think>``), append ``FORCE`` (close the think block, "The final answer is
$\\boxed{") and decode the forced answer greedily.  Checkpoint 0 is the zero-reasoning
variant (answer immediately).  We also score the original's forced answer, teacher-forced,
under every variant's context.  No ground truth is used anywhere.

Raw per-variant records are returned by :func:`run_units`; :func:`problem_features` turns
the records of one problem into a fixed-length feature dict.  The same code runs on the
Mac (MPS) for the experiments and on the evaluation worker (CUDA).
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import torch

from .perturb import extract_boxed_prefix, make_variants, map_answer, normalize_answer

FORCE = "\n</think>\n\nThe final answer is $\\boxed{"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
DEFAULT_CHECKPOINTS = (0, 128, 512)
ANS_MAX_NEW = 24
CLOSE = ""            # score the answer content only: terminator tokenisation ("}", "}$", "}$.") differs by model


def _log(msg: str) -> None:
    print(f"[aimo_robust.consistency] {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- loading
def load_judged_model(model_id: str, *, device: str | None = None, dtype: str = "bfloat16",
                      local_files_only: bool = True, cache_dir: str | None = None):
    """Tokenizer (PreTrainedTokenizerFast first, as the organisers' loader) + causal LM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    kw = dict(local_files_only=local_files_only)
    if cache_dir:
        kw["cache_dir"] = cache_dir
    try:
        tok = PreTrainedTokenizerFast.from_pretrained(model_id, **kw)
    except (OSError, TypeError, ValueError):
        tok = AutoTokenizer.from_pretrained(model_id, **kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tdtype = getattr(torch, dtype)
    load_kw = dict(dtype=tdtype, **kw)
    if device == "cuda":
        load_kw["device_map"] = "auto"
    errors = []
    model = None
    loaders = [("AutoModelForCausalLM", AutoModelForCausalLM)]
    try:
        from transformers import AutoModelForImageTextToText  # Qwen3.5 checkpoints are multimodal
        loaders.append(("AutoModelForImageTextToText", AutoModelForImageTextToText))
    except Exception:  # noqa: BLE001
        pass
    for name, cls in loaders:
        try:
            model = cls.from_pretrained(model_id, **load_kw)
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc!r}"[:300])
    if model is None:
        raise RuntimeError("could not load judged model: " + " | ".join(errors))
    if device != "cuda":
        model.to(device)
    model.eval()
    gc = getattr(model, "generation_config", None)
    eos = getattr(gc, "eos_token_id", None) if gc is not None else None
    eos_ids = set()
    for e in (eos, tok.eos_token_id):
        if e is None:
            continue
        if isinstance(e, (list, tuple, set)):
            eos_ids.update(int(x) for x in e)
        else:
            eos_ids.add(int(e))
    return tok, model, sorted(eos_ids)


def _device(model) -> torch.device:
    emb = model.get_input_embeddings()
    return emb.weight.device if emb is not None else next(model.parameters()).device


# ----------------------------------------------------------------------------- prompts
def prompt_text(tok, problem: str) -> str:
    """Organisers' user-only chat template; the thinking block is opened explicitly."""
    try:
        p = tok.apply_chat_template([{"role": "user", "content": problem}], tokenize=False,
                                    add_generation_prompt=True)
    except Exception:  # noqa: BLE001
        p = problem + "\n"
    tail = p.rstrip(" ")
    if tail.endswith(THINK_OPEN + "\n"):
        return tail
    if tail.endswith(THINK_OPEN):
        return tail + "\n"
    return p + THINK_OPEN + "\n"


def _special_strings(tok, eos_ids) -> list[str]:
    out = set()
    for i in list(eos_ids) + ([tok.pad_token_id] if tok.pad_token_id is not None else []):
        try:
            s = tok.convert_ids_to_tokens(int(i))
            if s:
                out.add(s)
        except Exception:  # noqa: BLE001
            pass
    return sorted(out, key=len, reverse=True)


# ------------------------------------------------------------------------- generation
@torch.no_grad()
def _generate(model, tok, texts: list[str], max_new: int, eos_ids, *, want_logits: bool):
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    dev = _device(model)
    enc = {k: v.to(dev) for k, v in enc.items()}
    plen = int(enc["input_ids"].shape[1])
    out = model.generate(
        **enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
        pad_token_id=tok.pad_token_id, eos_token_id=list(eos_ids), use_cache=True,
        return_dict_in_generate=True, output_logits=want_logits,
    )
    seqs = out.sequences[:, plen:].tolist()
    eos = set(eos_ids)
    gens = []
    for s in seqs:
        cut = len(s)
        for j, t in enumerate(s):
            if t in eos:
                cut = j
                break
        gens.append(s[:cut])
    logits = None
    if want_logits:
        logits = [lg.float() for lg in out.logits]   # list over steps of [B, V]
    return gens, logits


@torch.no_grad()
def _score_continuations(model, tok, contexts: list[str], conts: list[str]) -> list[dict]:
    """Teacher-forced log-probs of ``conts[i]`` after ``contexts[i]``.

    Left padding (all rows end at the same position, so only the last few logits are
    needed: ``logits_to_keep``); RoPE scores depend on relative positions only, and pad
    positions are masked.
    """
    ids, ns = [], []
    for c, a in zip(contexts, conts):
        ci = tok(c, add_special_tokens=False)["input_ids"]
        ai = tok(a, add_special_tokens=False)["input_ids"]
        ids.append(ci + ai)
        ns.append(len(ai))
    L = max(len(x) for x in ids)
    pad = tok.pad_token_id
    inp = torch.full((len(ids), L), pad, dtype=torch.long)
    att = torch.zeros((len(ids), L), dtype=torch.long)
    for i, x in enumerate(ids):
        inp[i, L - len(x):] = torch.tensor(x)
        att[i, L - len(x):] = 1
    dev = _device(model)
    keep = max(ns) + 1
    try:
        out = model(input_ids=inp.to(dev), attention_mask=att.to(dev), use_cache=False, logits_to_keep=keep)
        logits = out.logits[:, -keep:, :]
    except TypeError:
        out = model(input_ids=inp.to(dev), attention_mask=att.to(dev), use_cache=False)
        logits = out.logits[:, -keep:, :]
    res = []
    for i, n in enumerate(ns):
        if n <= 0:
            res.append(dict(tf_lp_sum=float("nan"), tf_lp_mean=float("nan"), tf_lp_first=float("nan"), tf_n=0))
            continue
        lg = logits[i, keep - n - 1: keep - 1].float()
        lp = torch.log_softmax(lg, dim=-1)
        tgt = inp[i, L - n:].to(lp.device)
        tl = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
        res.append(dict(tf_lp_sum=float(tl.sum()), tf_lp_mean=float(tl.mean()), tf_lp_first=float(tl[0]),
                        tf_n=int(n)))
    del out, logits
    return res


def _answer_from_tokens(tok, new_ids: list[int], step_lps: list[float]) -> dict:
    text = tok.decode(new_ids, skip_special_tokens=True)
    ans, closed = extract_boxed_prefix(text)
    n = len(new_ids)
    if closed:   # smallest prefix whose decoding already contains the closing brace
        for k in range(1, len(new_ids) + 1):
            if extract_boxed_prefix(tok.decode(new_ids[:k], skip_special_tokens=True))[1]:
                n = k
                break
    lps = step_lps[:n] if n else step_lps[:1]
    return dict(ans=ans.strip(), closed=bool(closed), n_ans_tok=int(n),
                lp_sum=float(np.sum(lps)) if lps else float("nan"),
                lp_mean=float(np.mean(lps)) if lps else float("nan"))


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def run_units(model, tok, eos_ids, problems: list[str], *, t_max: int = 512,
              checkpoints: tuple[int, ...] = DEFAULT_CHECKPOINTS, gen_batch: int = 16,
              force_batch: int = 32, deadline: float | None = None, on_unit=None,
              unit_time_guess: float = 0.0) -> list[dict | None]:
    """Run the consistency protocol for ``problems``.

    Problems are processed in units of ``max(1, gen_batch // n_variants)`` problems so that a
    generation batch holds whole problems; ``on_unit(index, record)`` is called as soon as a
    problem is complete (for resumable logging).  Returns one record per problem (``None`` for
    problems skipped because ``deadline`` (epoch seconds) passed).  A unit is started only if
    ``now + expected unit time`` stays before the deadline; the expectation is the previous
    unit's duration (``unit_time_guess`` for the first one).
    """
    dev = _device(model)
    specials = _special_strings(tok, eos_ids)
    checkpoints = tuple(sorted(set(int(c) for c in checkpoints if c <= t_max)))
    variants_all = [make_variants(p) for p in problems]
    nv = len(variants_all[0]) if variants_all else 7
    per_unit = max(1, gen_batch // nv)
    results: list[dict | None] = [None] * len(problems)
    order = sorted(range(len(problems)), key=lambda i: len(problems[i]))
    for u0 in range(0, len(order), per_unit):
        if deadline is not None and time.time() + unit_time_guess > deadline:
            _log(f"deadline reached; {len(order) - u0} problems left without consistency features")
            break
        idx = order[u0:u0 + per_unit]
        t0 = time.time()
        rows = []          # (problem index, variant dict, prompt text)
        for i in idx:
            for v in variants_all[i]:
                rows.append((i, v, prompt_text(tok, v["text"])))
        # 1) greedy reasoning prefix
        if t_max > 0:
            gens, _ = _generate(model, tok, [r[2] for r in rows], t_max, eos_ids, want_logits=False)
        else:
            gens = [[] for _ in rows]
        _sync(dev)
        t_gen = time.time() - t0
        n_gen_tok = int(sum(len(g) for g in gens))
        # 2) forced answers at each checkpoint
        recs = [dict(problem_index=i, variant=v["name"], var_map=v["var_map"], identical=(v["text"] == problems[i]),
                     prompt_chars=len(v["text"]), n_reason_tok=len(g), cps={})
                for (i, v, _), g in zip(rows, gens)]
        for b in checkpoints:
            ctxs = []
            for (i, v, ptxt), g, rec in zip(rows, gens, recs):
                reason = tok.decode(g[:b], skip_special_tokens=False) if b > 0 else ""
                for s in specials:
                    reason = reason.replace(s, "")
                finished = THINK_CLOSE in reason
                if finished:
                    reason = reason.split(THINK_CLOSE, 1)[0]
                rec["cps"][b] = dict(finished=bool(finished))
                ctxs.append(ptxt + reason + FORCE)
            for s0 in range(0, len(ctxs), force_batch):
                chunk = ctxs[s0:s0 + force_batch]
                new_ids, logits = _generate(model, tok, chunk, ANS_MAX_NEW, eos_ids, want_logits=True)
                B = len(new_ids)
                step_lp = np.full((B, len(logits)), np.nan)
                for st, lg in enumerate(logits):
                    lp = torch.log_softmax(lg.float(), dim=-1)
                    tgt = torch.tensor([nid[st] if st < len(nid) else 0 for nid in new_ids], device=lp.device)
                    step_lp[:, st] = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                    if st == 0:
                        p = lp.exp()
                        ent0 = (-(p * lp).sum(dim=-1)).cpu().numpy()
                        top2 = torch.topk(p, k=2, dim=-1)
                        tv = top2.values.cpu().numpy()
                        ti = top2.indices.cpu().numpy()
                    del lp
                for j, nid in enumerate(new_ids):
                    a = _answer_from_tokens(tok, nid, [float(x) for x in step_lp[j, :len(nid)]])
                    a.update(ent0=float(ent0[j]), top1_0=float(tv[j, 0]), margin0=float(tv[j, 0] - tv[j, 1]),
                             tok0=int(ti[j, 0]))
                    recs[s0 + j]["cps"][b].update(a)
                del logits
            # 3) the original's answer, teacher-forced under every variant's context
            orig_ans = {}
            for rec in recs:
                if rec["variant"] == "orig":
                    orig_ans[rec["problem_index"]] = rec["cps"][b].get("ans", "")
            tf_ctx, tf_cont, tf_where = [], [], []
            for k, rec in enumerate(recs):
                a0 = orig_ans.get(rec["problem_index"], "")
                if rec["variant"] == "orig" or not a0:
                    continue
                inv = {v: k_ for k_, v in rec["var_map"].items()}   # original letter -> variant letter
                tf_ctx.append(ctxs[k])
                tf_cont.append(map_answer(a0, inv) + CLOSE)
                tf_where.append(k)
            for s0 in range(0, len(tf_ctx), force_batch):
                sc = _score_continuations(model, tok, tf_ctx[s0:s0 + force_batch], tf_cont[s0:s0 + force_batch])
                for k, r in zip(tf_where[s0:s0 + force_batch], sc):
                    recs[k]["cps"][b].update(r)
            # the original's own teacher-forced score (same tokenisation as above)
            o_ctx, o_cont, o_where = [], [], []
            for k, rec in enumerate(recs):
                a0 = orig_ans.get(rec["problem_index"], "")
                if rec["variant"] == "orig" and a0:
                    o_ctx.append(ctxs[k])
                    o_cont.append(a0 + CLOSE)
                    o_where.append(k)
            if o_ctx:
                for k, r in zip(o_where, _score_continuations(model, tok, o_ctx, o_cont)):
                    recs[k]["cps"][b].update(r)
        _sync(dev)
        dt = time.time() - t0
        unit_time_guess = max(unit_time_guess, dt) if u0 == 0 else dt
        for i in idx:
            r = dict(records=[rec for rec in recs if rec["problem_index"] == i], t_max=t_max,
                     checkpoints=list(checkpoints), seconds_unit=round(dt, 2), seconds_gen=round(t_gen, 2),
                     gen_tokens_unit=n_gen_tok, n_problems_unit=len(idx))
            results[i] = r
            if on_unit is not None:
                on_unit(i, r)
        _log(f"unit {u0 // per_unit + 1}: {len(idx)} problems x {nv} variants, {n_gen_tok} reasoning tokens in "
             f"{t_gen:.1f}s ({n_gen_tok / max(t_gen, 1e-6):.1f} tok/s), total {dt:.1f}s")
    return results


# ------------------------------------------------------------------------------ features
FEATURE_STATS = ("agree", "pair_agree", "maj_share", "lp_orig", "ent0_orig", "dlp", "p0_orig", "finished",
                 "closed")


def _canon(ans: str, var_map: dict) -> str:
    return normalize_answer(map_answer(ans, var_map))


def problem_features(record: dict) -> dict:
    """Fixed-length feature dict for one (model, problem) from its raw records.

    Variants whose text is identical to the original are dropped (greedy decoding would
    trivially agree).  Keys are ``c{b}_{stat}`` for every checkpoint ``b``.
    """
    recs = [r for r in record["records"] if r["variant"] == "orig" or not r.get("identical", False)]
    orig = next(r for r in recs if r["variant"] == "orig")
    others = [r for r in recs if r["variant"] != "orig"]
    feats: dict[str, float] = {"n_variants": float(len(others))}
    for b in record["checkpoints"]:
        kb = str(b) if str(b) in orig["cps"] else b
        o = orig["cps"][kb]
        a0 = _canon(o.get("ans", ""), {})
        answers = [a0] + [_canon(r["cps"][kb].get("ans", ""), r["var_map"]) for r in others]
        valid = [a for a in answers]
        agree = [float(a == a0 and a0 != "") for a in answers[1:]]
        pairs = [float(answers[i] == answers[j] and answers[i] != "")
                 for i in range(len(answers)) for j in range(i + 1, len(answers))]
        counts: dict[str, int] = {}
        for a in valid:
            counts[a] = counts.get(a, 0) + 1
        maj = max(counts.values()) / len(valid) if valid else float("nan")
        lp_orig = o.get("tf_lp_mean", o.get("lp_mean", float("nan")))
        tf = [r["cps"][kb].get("tf_lp_mean", float("nan")) for r in others]
        tf = [x for x in tf if x == x]
        p0 = [math.exp(r["cps"][kb]["tf_lp_first"]) for r in others
              if r["cps"][kb].get("tf_lp_first") is not None and r["cps"][kb].get("tf_lp_first") == r["cps"][kb].get("tf_lp_first")]
        pre = f"c{b}_"
        feats[pre + "agree"] = float(np.mean(agree)) if agree else float("nan")
        feats[pre + "pair_agree"] = float(np.mean(pairs)) if pairs else float("nan")
        feats[pre + "maj_share"] = float(maj)
        feats[pre + "lp_orig"] = float(lp_orig)
        feats[pre + "ent0_orig"] = float(o.get("ent0", float("nan")))
        feats[pre + "dlp"] = float(np.mean(tf) - lp_orig) if tf and lp_orig == lp_orig else float("nan")
        feats[pre + "p0_orig"] = float(np.mean(p0)) if p0 else float("nan")
        feats[pre + "finished"] = float(np.mean([r["cps"][kb].get("finished", False) for r in recs]))
        feats[pre + "closed"] = float(np.mean([r["cps"][kb].get("closed", False) for r in recs]))
    return feats
