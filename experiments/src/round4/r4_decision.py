"""Round 4 decision record: apply the pre-registered ship rule to ``round4/r4_eval.json``.

Rule (``results/round4/PREREG.md``): COMBINED ships (small models only) iff on E2 its balanced
accuracy beats the shipped text model with the paired cluster-bootstrap CI of the difference
excluding zero (branch 1), or it is not worse there and better on the val sample (branch 2, not
evaluable: the val sample has no labelled small-model rows except one ``qwen3-8b:low`` row).
Also records the bundle hashes so that "unchanged" is checked, not asserted.

E1-only closure (2026-10-25): if ``r4_eval.json`` has no ``E2_aimo_small`` block, the operative
branch cannot be evaluated, so the rule cannot be satisfied and nothing ships.  The record then
carries E1's numbers (and the laptop length diagnostic, ``r4_e1_length_diag.json``) and states why
E2 is missing.  Re-running this script after a full Mac evaluation overwrites the record with the
full decision.

Full mode (2026-10-26, E2 evaluated on 42 of the 43 pre-registered rows; DEVIATIONS.md items 4-6): the record
also carries the final E2 generation state from ``raw/*__aimo_own__t512.jsonl``, the labelled rows without
features, all E2 paired comparisons and the 80-row view, and an E1 reproduction check against
``r4_eval_e1.json`` (2026-10-23) and ``r4_e1_length_diag.json`` (2026-10-25).

Usage: python -I r4_decision.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import datetime
import hashlib
import json

from common import RESULTS, SUBMISSION, dump_json, load_json

R4 = RESULTS / "round4"
RULE = ("ship COMBINED iff E2 paired delta balanced accuracy (COMBINED - shipped text) has CI excluding zero, "
        "or not worse and better on the val sample (not evaluable)")
# Last state of the E2 feature generation seen over ssh before the Mac went offline (~22:40 PDT 2026-10-23;
# STATUS.md, round-4 table).  These records were never synced to the laptop; the synced logs stop at the
# start of the Qwen3.5-4B run (logs/aimo_r4_pipeline.log).  Problems per model: own labelled+unlabelled
# AIMO training problems (49 pairs, 43 labelled rows; PREREG.md, E2).
E2_LAST_OBSERVED = {
    "Qwen/Qwen3.5-4B": {"records": 14, "problems": 14, "status": "done"},
    "Skywork/Skywork-OR1-Math-7B": {"records": 15, "problems": 15, "status": "done"},
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": {"records": 10, "problems": 10, "status": "done"},
    "allenai/Olmo-3-7B-Think": {"records": 8, "problems": 10, "status": "running when the node went offline"},
}
E2_PREREG_ROWS = {"labelled_rows": 43, "pairs": 49}


def sha(p: _Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bundle_record() -> dict:
    main_zip, small_zip = SUBMISSION / "aimo_main.zip", SUBMISSION / "aimo_small.zip"
    prev = load_json(RESULTS / "bundle_info.json")
    prev_main = (prev.get("main_zip") or {}).get("sha256")
    prev_small = (prev.get("small_zip") or {}).get("sha256")
    r3 = (load_json(RESULTS / "round3" / "decision.json").get("bundle") or {}) if (RESULTS / "round3" / "decision.json").exists() else {}
    out = {"rebuilt": False, "aimo_main_sha256": sha(main_zip), "aimo_small_sha256": sha(small_zip),
           "aimo_main_bytes": main_zip.stat().st_size, "aimo_small_bytes": small_zip.stat().st_size,
           "previous_main_sha256_in_bundle_info": prev_main, "previous_small_sha256_in_bundle_info": prev_small,
           "round3_main_sha256": r3.get("aimo_main_sha256"), "round3_small_sha256": r3.get("aimo_small_sha256")}
    out["unchanged_vs_bundle_info"] = (prev_main is None or prev_main == out["aimo_main_sha256"]) and \
                                      (prev_small is None or prev_small == out["aimo_small_sha256"])
    out["unchanged_vs_round3"] = (out["round3_main_sha256"] in (None, out["aimo_main_sha256"])) and \
                                 (out["round3_small_sha256"] in (None, out["aimo_small_sha256"]))
    return out


def reason_text(pc: dict, ship: bool, not_worse: bool) -> str:
    lo, hi = pc["delta_balanced_accuracy_ci"]
    head = (f"E2 paired delta balanced accuracy (COMBINED - shipped text) = {pc['delta_balanced_accuracy']:+.3f}, "
            f"CI [{lo:+.3f}, {hi:+.3f}]")
    if ship:
        return head + ": the CI excludes zero (branch 1), so COMBINED ships for the four small models."
    sign = "; the point estimate is negative" if not not_worse else ""
    return head + f": the CI does not exclude zero{sign}, so branch 1 fails; branch 2 is not evaluable; COMBINED does not ship."


def e2_generation_record() -> tuple[dict, list]:
    """Final E2 generation state from the synced raw records, and the pre-registered labelled rows without features."""
    import cv as cvmod
    have: dict[str, set] = {}
    for f in sorted((R4 / "raw").glob("*__aimo_own__t512.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                have.setdefault(d["model_id"], set()).add(d["pkey"])
    df = cvmod.load_rows()
    tr = df[df.source.eq("train") & df.model_id.isin(E2_LAST_OBSERVED)]
    gen, missing = {}, []
    for mid in E2_LAST_OBSERVED:
        own = tr[tr.model_id == mid]
        got = have.get(mid, set())
        lab = own[own.y.notna()]
        gen[mid] = {"records": len(got), "problems": int(own.pkey.nunique()), "labelled_rows": int(len(lab)),
                    "labelled_rows_with_features": int(lab.pkey.isin(got).sum())}
        for r in lab[~lab.pkey.isin(got)].itertuples():
            missing.append({"model_id": mid, "pkey": r.pkey, "family": int(r.family)})
    return gen, missing


def e1_reproduction(e1: dict) -> dict:
    """E1 block of the full evaluation vs the 2026-10-23 Mac file (all fields except wall-clock seconds and keys the
    old file did not have) and its length diagnostic vs the laptop recomputation of 2026-10-25."""
    def strip(d):
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if k != "seconds"}
        return [strip(x) for x in d] if isinstance(d, list) else d

    def maxdiff(a, b):
        if isinstance(a, dict):
            return max([maxdiff(a[k], b[k]) for k in a] or [0.0]) if set(a) == set(b) else float("inf")
        return abs(float(a) - float(b)) if isinstance(a, (int, float)) else (0.0 if a == b else float("inf"))

    out = {}
    p_old = R4 / "r4_eval_e1.json"
    if p_old.exists():
        old = load_json(p_old)["E1_math_deepseek"]
        new_common = {k: v for k, v in e1.items() if k in old}
        out["identical_to_r4_eval_e1_excluding_seconds"] = strip(new_common) == strip(old)
        out["keys_added"] = sorted(set(e1) - set(old))
    p_ld = R4 / "r4_e1_length_diag.json"
    if p_ld.exists() and "length_diagnostic_descriptive" in e1:
        out["length_diag_max_abs_diff_vs_laptop"] = maxdiff(e1["length_diagnostic_descriptive"],
                                                            load_json(p_ld)["length_diagnostic_descriptive"])
    return out


def summary(e: dict) -> dict:
    return {k: {kk: e["arms"][k][kk] for kk in ("auroc", "auroc_ci", "balanced_accuracy", "balanced_accuracy_ci", "accuracy")}
            for k in e.get("arms", {})}


def main() -> None:
    ev = load_json(R4 / "r4_eval.json")
    e1 = ev.get("E1_math_deepseek", {})
    e2 = ev.get("E2_aimo_small")
    if e2 is None:
        ld_path = R4 / "r4_e1_length_diag.json"
        ld = load_json(ld_path)["length_diagnostic_descriptive"] if ld_path.exists() else None
        out = {
            "prereg": "results/round4/PREREG.md",
            "decided": datetime.date.today().isoformat(),
            "mode": "E1_only_closure",
            "rule": RULE,
            "e2_evaluated": False,
            "e2_status": ("E2 feature generation ran on the Mac compute node, but its records were not synced before the node "
                          "went offline (~22:40 PDT 2026-10-23) and could not be retrieved before the report deadline; E2 was "
                          "never evaluated. No claim is made about E2."),
            "e2_last_observed_generation": E2_LAST_OBSERVED,
            "e2_prereg_rows": E2_PREREG_ROWS,
            "E2_paired_COMBINED_minus_text": None,
            "branch_1_evaluable": False,
            "branch_1_ci_excludes_zero": None,
            "branch_2_evaluable": False,
            "ship": False,
            "reason": ("The operative branch of the pre-registered rule needs the E2 paired CI; without E2 the rule cannot be "
                       "satisfied, so COMBINED does not ship. E1 (not part of the rule) is negative and gives no reason to "
                       "expect otherwise."),
            "E1_summary": summary(e1),
            "E1_paired": e1.get("paired"),
            "E1_length_diagnostic_laptop": ld,
            "bundle": bundle_record(),
            "counts": {"e1_n": e1.get("n"), "e1_n_robust": e1.get("n_robust")},
            "resume_if_mac_returns": "STATUS.md, section 'Round 4 -- closed (E1 only)', resume steps",
        }
        dump_json(out, R4 / "decision.json")
        print(json.dumps({k: out[k] for k in ("mode", "e2_evaluated", "ship")}, indent=1))
        print(json.dumps(out["bundle"], indent=1))
        return

    pc = e2["paired"]["COMBINED_minus_text"]
    lo, hi = pc["delta_balanced_accuracy_ci"]
    branch1 = lo > 0
    not_worse = pc["delta_balanced_accuracy"] >= 0
    ship = bool(branch1)
    gen, missing = e2_generation_record()
    out = {
        "prereg": "results/round4/PREREG.md",
        "decided": datetime.date.today().isoformat(),
        "mode": "full",
        "rule": RULE,
        "e2_evaluated": True,
        "E2_paired_COMBINED_minus_text": pc,
        "branch_1_evaluable": True,
        "branch_1_ci_excludes_zero": bool(branch1),
        "branch_2_evaluable": False,
        "not_worse_point_estimate": bool(not_worse),
        "ship": ship,
        "reason": reason_text(pc, ship, not_worse),
        "e2_prereg_rows": E2_PREREG_ROWS,
        "e2_rows_evaluated": e2["n"],
        "e2_generation_final": gen,
        "e2_missing_labelled_rows": missing,
        "e2_deviation": "results/round4/DEVIATIONS.md items 4-6 (Olmo 8 of 10 problems; the restart was stopped for memory safety)",
        "E1_summary": summary(e1),
        "E1_paired": e1.get("paired"),
        "E1_reproduction_check": e1_reproduction(e1),
        "E2_summary": summary(e2),
        "E2_paired_all": e2["paired"],
        "E2_rows80": e2.get("rows80"),
        "bundle": bundle_record(),
        "counts": {"e1_n": e1.get("n"), "e2_n": e2["n"], "e2_families": e2["n_families"], "e2_n_robust": e2["n_robust"]},
    }
    dump_json(out, R4 / "decision.json")
    print(json.dumps({k: out[k] for k in ("branch_1_ci_excludes_zero", "not_worse_point_estimate", "ship")}, indent=1))
    print(json.dumps(out["bundle"], indent=1))


if __name__ == "__main__":
    main()
