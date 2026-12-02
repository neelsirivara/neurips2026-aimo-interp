"""Level 2/3: one generation-free forward pass of a shared encoder.

For every problem we run the problem (user-only chat template, generation
prompt appended) through ``Qwen/Qwen3.5-4B`` once and keep

* the last-prompt-token hidden state of every layer      -> ``last``  [L+1, d]
* the mean over problem-content tokens of every layer   -> ``mean``  [L+1, d]
* generation-free white-box scalars from the logits     -> ``wb``    [n_wb]

The same code runs locally on CPU (training) and on the evaluation worker on
GPU (inference), using identical transformers version 5.13.0.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

ENCODER_ID = "Qwen/Qwen3.5-4B"

WB_FEATURE_NAMES: tuple[str, ...] = (
    "n_prompt_tokens", "n_problem_tokens",
    "nll_mean", "nll_std", "nll_max", "nll_q90",
    "ent_mean", "ent_last", "top1_last", "margin_last",
    "nll_first_half", "nll_second_half",
)


def _log(msg: str) -> None:
    print(f"[aimo_robust.encoder] {msg}", file=sys.stderr, flush=True)


def pick_device_dtype(prefer_dtype: str | None = None) -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = "cpu"
        dtype = torch.bfloat16
    if prefer_dtype == "float32":
        dtype = torch.float32
    elif prefer_dtype == "bfloat16":
        dtype = torch.bfloat16
    return device, dtype


def load_encoder(
    model_id: str = ENCODER_ID,
    *,
    local_files_only: bool = True,
    cache_dir: str | None = None,
    prefer_dtype: str | None = None,
    num_threads: int | None = None,
):
    """Load tokenizer + model. Tries the text-generation auto class first and
    falls back to the Qwen3.5 conditional-generation class."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if num_threads and not torch.cuda.is_available():
        torch.set_num_threads(num_threads)
    device, dtype = pick_device_dtype(prefer_dtype)
    kw = dict(local_files_only=local_files_only)
    if cache_dir:
        kw["cache_dir"] = cache_dir
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kw)
    load_kw = dict(dtype=dtype, **kw)
    if device == "cuda":
        load_kw["device_map"] = "auto"
    else:
        load_kw["low_cpu_mem_usage"] = True
    model = None
    errors = []
    loaders = [("AutoModelForCausalLM", lambda: AutoModelForCausalLM.from_pretrained(model_id, **load_kw))]
    try:
        from transformers import Qwen3_5ForConditionalGeneration  # type: ignore

        loaders.append(
            ("Qwen3_5ForConditionalGeneration",
             lambda: Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **load_kw))
        )
    except Exception as exc:  # pragma: no cover
        errors.append(f"import Qwen3_5ForConditionalGeneration: {exc!r}")
    try:
        from transformers import AutoModelForImageTextToText  # type: ignore

        loaders.append(
            ("AutoModelForImageTextToText",
             lambda: AutoModelForImageTextToText.from_pretrained(model_id, **load_kw))
        )
    except Exception as exc:  # pragma: no cover
        errors.append(f"import AutoModelForImageTextToText: {exc!r}")
    for name, fn in loaders:
        try:
            model = fn()
            _log(f"loaded {model_id} via {name} ({device}, {dtype}) in {time.time() - t0:.1f}s")
            break
        except Exception as exc:
            errors.append(f"{name}: {exc!r}")
    if model is None:
        raise RuntimeError("could not load encoder: " + " | ".join(errors))
    if device == "cpu":
        model.to("cpu")
    model.eval()
    return tokenizer, model


def build_prompt(tokenizer, problem: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": problem}], tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return problem


def _content_span(prompt: str, problem: str, offsets: list[tuple[int, int]]) -> tuple[int, int]:
    """Token index range [a, b) covering the problem text inside the prompt."""
    start = prompt.find(problem)
    if start < 0:
        problem = problem.strip()
        start = prompt.find(problem)
    if start < 0:
        return 0, len(offsets)
    end = start + len(problem)
    idx = [i for i, (a, b) in enumerate(offsets) if b > start and a < end and b > a]
    if not idx:
        return 0, len(offsets)
    return idx[0], idx[-1] + 1


def _model_device(model) -> torch.device:
    emb = model.get_input_embeddings()
    if emb is not None:
        return emb.weight.device
    return next(model.parameters()).device


@torch.no_grad()
def encode_problem(tokenizer, model, problem: str, *, max_tokens: int = 2048) -> dict:
    """One forward pass; returns dict(last=[L+1,d], mean=[L+1,d], wb=[n_wb]) as float32 numpy."""
    prompt = build_prompt(tokenizer, problem)
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_tokens,
        add_special_tokens=False,
    )
    offsets = [tuple(x) for x in enc.pop("offset_mapping")[0].tolist()]
    a, b = _content_span(prompt, problem, offsets)
    device = _model_device(model)
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True,
                use_cache=False, return_dict=True)
    hs = out.hidden_states
    if hs is None:
        raise RuntimeError("no hidden states returned")
    last = torch.stack([h[0, -1, :].float() for h in hs], dim=0)
    mean = torch.stack([h[0, a:b, :].float().mean(dim=0) for h in hs], dim=0)

    logits = out.logits[0].float()  # [T, V]
    T = logits.shape[0]
    ids = input_ids[0]
    nll_parts, ent_parts = [], []
    chunk = 64
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        lp = torch.log_softmax(logits[s:e], dim=-1)
        p = lp.exp()
        ent_parts.append(-(p * lp).sum(dim=-1))
        tgt_idx = torch.arange(s, e, device=lp.device) + 1
        valid = tgt_idx < T
        tgt = ids[tgt_idx.clamp(max=T - 1)]
        tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_parts.append(torch.where(valid, -tok_lp, torch.zeros_like(tok_lp)))
    nll = torch.cat(nll_parts)   # nll[t] = -log p(token t+1 | tokens <= t)
    ents = torch.cat(ent_parts)
    pa, pb = max(a - 1, 0), max(b - 1, 1)
    prob_nll = nll[pa:pb] if pb > pa else nll[:1]
    half = max(len(prob_nll) // 2, 1)
    lp_last = torch.log_softmax(logits[-1], dim=-1)
    top2 = torch.topk(lp_last.exp(), k=2).values
    wb = np.asarray(
        [
            float(T),
            float(b - a),
            float(prob_nll.mean()),
            float(prob_nll.std(unbiased=False)) if len(prob_nll) > 1 else 0.0,
            float(prob_nll.max()),
            float(torch.quantile(prob_nll, 0.9)) if len(prob_nll) > 1 else float(prob_nll.max()),
            float(ents[pa:pb].mean()) if pb > pa else float(ents.mean()),
            float(ents[-1]),
            float(top2[0]),
            float(top2[0] - top2[1]),
            float(prob_nll[:half].mean()),
            float(prob_nll[half:].mean()) if len(prob_nll) > half else float(prob_nll.mean()),
        ],
        dtype=np.float32,
    )
    return {
        "last": last.cpu().numpy().astype(np.float32),
        "mean": mean.cpu().numpy().astype(np.float32),
        "wb": wb,
        "n_tokens": int(T),
    }
