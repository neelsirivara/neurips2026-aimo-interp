"""Shared helpers for the Mac feature-generation job (AIMO Interpretability Challenge).

Everything is offline: HF_HOME points at the local cache and HF_HUB_OFFLINE is set.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/neurips/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pandas as pd  # noqa: E402

WORK = Path(os.path.expanduser("~/neurips/aimo/work"))
DATA = Path(os.path.expanduser("~/neurips/aimo/data"))
UNIFIED = DATA / "laptop_results_data" / "unified.csv"
LOGS = Path(os.path.expanduser("~/neurips/logs"))
BASELINES = Path(os.path.expanduser("~/neurips/aimo/baselines"))

MODELS = [
    "Qwen/Qwen3.5-4B",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
]
# unified.csv model ids that denote the same checkpoint (MATH labels use the Codabench alias)
MODEL_ALIASES = {
    "qwen3-8b:low": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
}
SOURCE_PRIORITY = {"train": 0, "val": 1, "sf": 2, "math": 3}


def safe_model_id(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def problem_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_unified() -> pd.DataFrame:
    u = pd.read_csv(UNIFIED)
    u["model_id_resolved"] = u["model_id"].map(lambda m: MODEL_ALIASES.get(m, m))
    return u


def load_problems() -> list[dict]:
    """One row per unique problem (pkey), in priority order train -> val -> sf -> math.

    Within a bucket the first-appearance order of unified.csv is kept (deterministic).
    """
    u = load_unified()
    u = u.reset_index().rename(columns={"index": "row_order"})
    u["bucket"] = u["source"].map(SOURCE_PRIORITY)
    first = (
        u.sort_values(["bucket", "row_order"], kind="stable")
        .drop_duplicates("pkey", keep="first")
    )
    rows = []
    for r in first.itertuples(index=False):
        sources = sorted(set(u.loc[u.pkey == r.pkey, "source"]))
        rows.append(
            dict(
                problem_id=str(r.pkey),
                bucket=int(r.bucket),
                source=str(r.source),
                sources=sources,
                domain=str(r.domain),
                family=int(r.family),
                problem=str(r.problem),
                problem_hash=problem_hash(str(r.problem)),
            )
        )
    return rows


def load_model_and_tokenizer(model_id: str, device: str = "mps", dtype: str = "bfloat16"):
    """Mirror the organizers' loader (uncertainty_profile.extraction) but target MPS."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    tk = dict(local_files_only=True, trust_remote_code=False)
    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_id, **tk)
    except (OSError, TypeError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tk)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError(f"tokenizer for {model_id!r} has no pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch_dtype, local_files_only=True, trust_remote_code=False
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def model_revision(model_id: str) -> str:
    """Return the snapshot commit hash present in the local HF cache."""
    hub = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots"
    snaps = sorted(p.name for p in hub.iterdir()) if hub.is_dir() else []
    return snaps[0] if snaps else "unknown"


def mps_mem_gb() -> dict:
    import torch
    if torch.backends.mps.is_available():
        return dict(
            current_gb=round(torch.mps.current_allocated_memory() / 1e9, 3),
            driver_gb=round(torch.mps.driver_allocated_memory() / 1e9, 3),
        )
    return {}


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # a torn last line from a crash is dropped and regenerated
                continue
    return out


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)
