"""Round 4 Mac runner: perturbation-consistency records for one judged model (MPS, bf16).

Resumable per (model, problem): one JSONL line per finished problem in
``~/neurips/aimo/r4/out/<safe_model_id>__<set>__t<t_max>.jsonl``.  The protocol itself lives
in ``aimo_robust/consistency.py`` (the same code would run on the evaluation worker).

Problem sets (from ``laptop_results_data/unified.csv``, keyed by ``pkey``):
  math      the 137 MATH problems (labels: DeepSeek-R1-0528-Qwen3-8B, "qwen3-8b:low")
  aimo_own  the train-main-v2 problems that have a row for THIS model (labelled first)
  aimo_all  all 36 train-main-v2 problems (own rows first)
  aimo_ext  train + val-sample + sample-full AIMO problems (41)

Usage: python r4_mac_run.py --model-id <id> --set math --t-max 512 --checkpoints 0,128,512
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/neurips/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "6")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from aimo_robust.consistency import load_judged_model, run_units  # noqa: E402

UNIFIED = Path(os.path.expanduser("~/neurips/aimo/data/laptop_results_data/unified.csv"))
OUT = HERE / "out"
ALIAS = {"qwen3-8b:low": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def problems_for(model_id: str, which: str) -> list[dict]:
    u = pd.read_csv(UNIFIED)
    u["mid"] = u["model_id"].map(lambda m: ALIAS.get(m, m))
    u = u.reset_index().rename(columns={"index": "row_order"})
    first = u.sort_values("row_order").drop_duplicates("pkey", keep="first")
    if which == "math":
        sel = first[first.source == "math"]
        return [dict(pkey=r.pkey, problem=r.problem, source="math") for r in sel.itertuples()]
    tr = u[u.source == "train"]
    own = tr[tr.mid == model_id]
    own_lab = own[own.label.notna()].drop_duplicates("pkey")
    own_unl = own[own.label.isna()].drop_duplicates("pkey")
    keys = list(own_lab.pkey) + [k for k in own_unl.pkey if k not in set(own_lab.pkey)]
    if which in ("aimo_all", "aimo_ext"):
        keys += [k for k in tr.drop_duplicates("pkey").pkey if k not in set(keys)]
    if which == "aimo_ext":
        ext = u[u.source.isin(["val", "sf"])].drop_duplicates("pkey")
        keys += [k for k in ext.pkey if k not in set(keys)]
    txt = dict(zip(first.pkey, first.problem))
    src = dict(zip(first.pkey, first.source))
    return [dict(pkey=k, problem=txt[k], source=src[k]) for k in keys]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--set", default="math", choices=["math", "aimo_own", "aimo_all", "aimo_ext"])
    ap.add_argument("--t-max", type=int, default=512)
    ap.add_argument("--checkpoints", default="0,128,512")
    ap.add_argument("--gen-batch", type=int, default=14)
    ap.add_argument("--force-batch", type=int, default=16)
    ap.add_argument("--max-problems", type=int, default=None)
    ap.add_argument("--deadline-epoch", type=float, default=None)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cps = tuple(int(x) for x in args.checkpoints.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{safe(args.model_id)}__{args.set}__t{args.t_max}{args.tag}.jsonl"
    probs = problems_for(args.model_id, args.set)[: args.max_problems]
    done = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["pkey"])
            except Exception:  # noqa: BLE001  torn last line -> recomputed
                pass
    todo = [p for p in probs if p["pkey"] not in done]
    log(f"{args.model_id} set={args.set} t_max={args.t_max} cps={cps}: {len(probs)} problems, {len(done)} done, "
        f"{len(todo)} to do -> {out}")
    if not todo:
        log("STAGE_DONE nothing to do")
        return
    t0 = time.time()
    tok, model, eos_ids = load_judged_model(args.model_id, device="mps")
    log(f"loaded in {time.time() - t0:.1f}s class={type(model).__name__} eos={eos_ids} "
        f"mem={torch.mps.current_allocated_memory() / 1e9:.1f}GB")
    settings = dict(t_max=args.t_max, checkpoints=list(cps), gen_batch=args.gen_batch, force_batch=args.force_batch,
                    device="mps", dtype="bfloat16", greedy=True, torch=torch.__version__)

    def on_unit(i, rec):
        p = todo[i]
        line = dict(model_id=args.model_id, pkey=p["pkey"], source=p["source"], settings=settings, record=rec,
                    ts=time.time())
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    run_units(model, tok, eos_ids, [p["problem"] for p in todo], t_max=args.t_max, checkpoints=cps,
              gen_batch=args.gen_batch, force_batch=args.force_batch, deadline=args.deadline_epoch, on_unit=on_unit)
    log(f"STAGE_DONE {args.model_id} set={args.set} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
