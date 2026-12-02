"""Round 4 runtime feasibility: measured Mac cost per problem -> projected worker cost.

Reads the raw records (``results/round4/raw/*__t512.jsonl``): every unit logs its wall time
(``seconds_unit``: reasoning generation + forced answers at 3 checkpoints + teacher-forced
scoring) and its generation time / tokens.  Projection to the evaluation worker (1x RTX PRO
6000, 96 GB, 1.8 TB/s) uses two explicit speed-up factors over the Mac (MPS, ~0.3 TB/s per the
Mac report): pessimistic 2x, bandwidth ratio 6x; plus the organisers' quoted load times.
Output ``results/round4/runtime.json`` (``macros`` feeds the paper).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

import numpy as np

from common import RESULTS, dump_json

R4 = RESULTS / "round4"
SHORT = {"Qwen/Qwen3.5-4B": "qwen", "Skywork/Skywork-OR1-Math-7B": "skywork", "allenai/Olmo-3-7B-Think": "olmo",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "deepseek"}
N_TEST_PROBLEMS = 30          # organisers: ~30 test problems per configuration
SPEEDUPS = {"pessimistic": 2.0, "bandwidth": 6.0}
LOAD_S = 4.0                  # README: ~2 s for a cached 4-8B checkpoint, ~4 s for gpt-oss-120b
BUDGET_S = 3600.0


def main() -> None:
    units: dict[tuple[str, str], dict] = {}
    for f in sorted((R4 / "raw").glob("*__t512.jsonl")):
        setname = f.stem.split("__")[1]
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            r = d["record"]
            # all problems of one unit carry the same unit timings -> they identify the unit
            key = (d["model_id"], setname, r["seconds_unit"], r["seconds_gen"], r["gen_tokens_unit"])
            units[key] = dict(model=d["model_id"], set=setname, sec=r["seconds_unit"], gen_sec=r["seconds_gen"],
                              gen_tok=r["gen_tokens_unit"], n=r["n_problems_unit"])
    per = {}
    for mid in SHORT:
        for st in ("aimo", "math"):
            us = [u for u in units.values() if u["model"] == mid and u["set"].startswith(st)]
            if not us:
                continue
            n = sum(u["n"] for u in us)
            sec = sum(u["sec"] for u in us)
            per[f"{SHORT[mid]}_{st}"] = dict(n_problems=n, n_units=len(us), mac_seconds=round(sec, 1),
                                             mac_s_per_problem=round(sec / n, 2),
                                             mac_gen_tok_per_s=round(sum(u["gen_tok"] for u in us) / sum(u["gen_sec"] for u in us), 1),
                                             gen_share=round(sum(u["gen_sec"] for u in us) / sec, 3),
                                             gen_batch_seqs=int(np.median([u["n"] for u in us]) * 7))
    proj = {}
    have_aimo = any(k.endswith("_aimo") for k in per)
    for tag, fac in (SPEEDUPS.items() if have_aimo else ()):
        tot = 0.0
        pm = {}
        for mid, sh in SHORT.items():
            v = per.get(f"{sh}_aimo")
            if v is None:
                continue
            t = N_TEST_PROBLEMS * v["mac_s_per_problem"] / fac + LOAD_S
            pm[sh] = round(t, 1)
            tot += t
        proj[tag] = dict(speedup=fac, per_model_s=pm, four_models_s=round(tot, 1),
                         fraction_of_budget=round(tot / BUDGET_S, 3))
    mac_total_h = sum(u["sec"] for u in units.values()) / 3600
    out = {"n_units": len(units), "per_model_set": per, "projection_worker": proj,
           "assumptions": {"n_test_problems_per_model": N_TEST_PROBLEMS, "speedups_over_mac": SPEEDUPS,
                           "load_s": LOAD_S, "budget_s": BUDGET_S,
                           "note": "Mac: Apple M5 Pro, MPS bf16, greedy, dynamic cache, gen batch 21 (Olmo 14) sequences; "
                                   "worker batches would be larger, which only helps a launch-bound decoder"},
           "mac_total_hours": round(mac_total_h, 2)}
    if not have_aimo:
        out["projection_note"] = ("no competition-problem (aimo_*) records in raw/: the worker projection is not computed "
                                  "(a MATH-only projection would understate prompt lengths and covers one model)")
    mac = {}
    for k, v in per.items():
        mac[k.replace("_", " ") + " s per problem"] = f"{v['mac_s_per_problem']:.1f}"
        mac[k.replace("_", " ") + " tok per s"] = f"{v['mac_gen_tok_per_s']:.0f}"
    for tag, v in proj.items():
        mac[f"worker {tag} four models s"] = f"{v['four_models_s']:.0f}"
        mac[f"worker {tag} budget pct"] = f"{100 * v['fraction_of_budget']:.0f}"
        if v["per_model_s"]:
            mac[f"worker {tag} max model s"] = f"{max(v['per_model_s'].values()):.0f}"
    aimo = [v["mac_s_per_problem"] for k, v in per.items() if k.endswith("_aimo")]
    if aimo:
        mac["aimo min s per problem"] = f"{min(aimo):.0f}"
        mac["aimo max s per problem"] = f"{max(aimo):.0f}"
    mac["mac total hours"] = f"{mac_total_h:.1f}"
    out["macros"] = mac
    dump_json(out, R4 / "runtime.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
