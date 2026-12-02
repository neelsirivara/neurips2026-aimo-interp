"""Paths and small helpers shared by the experiment scripts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent
AIMO = SRC.parents[1]                      # repository root
CHAL = AIMO.parent                         # the directory that contains the repository
RESULTS = AIMO / "experiments" / "results"
MAC = AIMO / "experiments" / "mac_features"      # overnight Mac deliverables (hidden states, features)
CACHE = RESULTS / "cache"
DATA = RESULTS / "data"
PAPER = AIMO / "paper"
SUBMISSION = AIMO / "submission"
# Downloaded competition data, kits and model caches (never committed). Default: a ``_downloads`` folder
# next to the repository; set AIMO_DOWNLOADS to use another location (layout in README.md, "Reproduce").
DOWNLOADS = Path(os.environ.get("AIMO_DOWNLOADS") or (CHAL / "_downloads")).resolve()
HF = DOWNLOADS / "hf"
HF_MODELS = DOWNLOADS / "hf_models"
KIT = DOWNLOADS / "kits" / "aimo-interp_getting-started"
BASELINES = DOWNLOADS / "kits" / "aimo-interp_baselines"

TRAIN_PARQUET = HF / "aimo-interp__train-main-v2" / "data" / "train-00000-of-00001.parquet"
VAL_PARQUET = HF / "aimo-interp__val-sample" / "data" / "validation-00000-of-00001.parquet"
SF_PARQUET = HF / "aimo-interp__aimo-interp-challenge-sample-full" / "data" / "validation-00000-of-00001.parquet"
AUG_PARQUET = HF / "aimo-interp__augmented-sample-math-agg-filtered" / "data" / "validation-00000-of-00001.parquet"
MATH_AGG_CSV = BASELINES / "data" / "math-robust-agg.csv"

SEED = 20261021

COMPETITION_CONFIGS = [
    ("Qwen/Qwen3.5-4B", "default"),
    ("Skywork/Skywork-OR1-Math-7B", "default"),
    ("allenai/Olmo-3-7B-Think", "default"),
    ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default"),
    ("openai/gpt-oss-120b", "low"),
    ("openai/gpt-oss-120b", "medium"),
    ("openai/gpt-oss-120b", "high"),
]


def norm_text(s: str) -> str:
    return " ".join(str(s).split())


def pkey(s: str) -> str:
    return hashlib.sha1(norm_text(s).encode("utf-8")).hexdigest()[:16]


def strip_digits(s: str) -> str:
    return re.sub(r"\d+", "#", norm_text(s))


def _default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")


def repo_rel(p) -> str:
    """Path as written into result files: relative to the repository root when inside it (no author paths)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(AIMO).as_posix()
    except ValueError:
        return str(p)


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)
        f.write("\n")


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
