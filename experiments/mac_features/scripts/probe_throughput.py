"""Throughput probe: load a model on MPS, generate a fixed number of tokens, report tok/s + memory."""
from __future__ import annotations

import json
import sys
import time

from common import WORK, load_model_and_tokenizer, load_problems, log, model_revision, mps_mem_gb  # noqa: I001  (sets HF_HOME before transformers import)

import torch  # noqa: E402
from transformers.generation.logits_process import LogitsProcessorList  # noqa: E402

from uncertainty_profile.extraction import GenerationConfidenceCollector, format_problem  # noqa: E402

model_id = sys.argv[1]
batch_sizes = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4").split(",")]
n_new = int(sys.argv[3]) if len(sys.argv) > 3 else 256
dtype = sys.argv[4] if len(sys.argv) > 4 else "bfloat16"

torch.manual_seed(0)
problems = load_problems()
texts = [p["problem"] for p in problems[: max(batch_sizes)]]

t0 = time.time()
model, tok = load_model_and_tokenizer(model_id, device="mps", dtype=dtype)
log(f"loaded {model_id} rev={model_revision(model_id)} dtype={dtype} in {time.time()-t0:.1f}s mem={mps_mem_gb()}")
log(f"model class={type(model).__name__} n_params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")

results = []
for bs in batch_sizes:
    fmt = [format_problem(tok, t) for t in texts[:bs]]
    enc = tok(fmt, padding=True, truncation=True, max_length=2048, return_tensors="pt")
    enc = {k: v.to("mps") for k, v in enc.items()}
    plen = enc["input_ids"].shape[1]
    collector = GenerationConfidenceCollector()
    torch.mps.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=n_new,
            min_new_tokens=n_new,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=False,
            logits_processor=LogitsProcessorList([collector]),
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
    torch.mps.synchronize()
    dt = time.time() - t0
    gen = out.sequences[:, plen:]
    ntok = gen.numel()
    ent = torch.stack(collector.entropy, dim=1).float().cpu()
    txt = tok.decode(gen[0], skip_special_tokens=True)
    r = dict(
        model=model_id, dtype=dtype, batch_size=bs, prompt_len=plen, new_tokens=n_new,
        seconds=round(dt, 2), toks_per_s_total=round(ntok / dt, 2), toks_per_s_per_seq=round(ntok / dt / bs, 2),
        mean_entropy=float(ent.mean()), any_nan=bool(torch.isnan(ent).any()),
        mem=mps_mem_gb(), sample=txt[:200].replace("\n", " "),
    )
    results.append(r)
    log(json.dumps(r))
    del out, enc, collector
    torch.mps.empty_cache()

(WORK / "probe").mkdir(parents=True, exist_ok=True)
with open(WORK / "probe" / f"probe_{model_id.replace('/', '_')}_{dtype}.json", "w") as f:
    json.dump(results, f, indent=1)
log("PROBE_DONE")
