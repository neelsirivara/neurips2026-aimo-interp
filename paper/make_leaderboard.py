"""Public-leaderboard numbers for the 5-page report (added 2026-10-26).

Reads
  experiments/results/deepdive_2026-10-26/public_runs_2026-10-26.json   our two scored Codabench runs
      (run IDs, per-case predictions, scores; read-only API pull of 2026-10-26)
  ../_downloads/aimo_deepdive_2026-10-26/mirror_leaderboards.json        optional: snapshot of the live
      standings that the competition website loads (best submission per participant)
  ../_downloads/aimo_deepdive_2026-10-26/cb_phase_30038_all.json          optional: every run on the public phase
      board (only our own runs are counted)
  experiments/results/{cv_nested_level1_r2,cv_nested_level1,analysis,cv_baselines,cv_nested_selection,
      decision_rules}.json, round3/transfer_probe.json, mac_features/cv_results.json,
      submission/bundle/artifacts/level1.json (read only)                    for the audit rows of the 5-page text

Writes
  experiments/results/public_leaderboard.json   derived numbers; it also keeps the field's score list
      (scores only, no participant names), so the macros can be regenerated without the snapshot
  paper/leaderboard_macros.tex                  \\LB* macros used by main.tex
  paper/AUDIT.md                                replaces the block after ADDENDUM_MARK (run after make_audit.py)

Standard library only; no model, no network.  Usage (from aimo_interp/):  python -I paper/make_leaderboard.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RESULTS = ROOT / "experiments" / "results"
RUNS = RESULTS / "deepdive_2026-10-26" / "public_runs_2026-10-26.json"
# Final standings (2026-11-06; the phase closed 2026-11-03). The 2026-10-26 snapshot is kept in
# _downloads/aimo_deepdive_2026-10-26/ and was the source of the earlier macros.
MIRROR = ROOT.parent / "_downloads" / "aimo_site_2026-11-06" / "mirror_leaderboards.json"
# The 2026-11-06 mirror lists each track under its parent upload; the paper reports the per-track child runs.
PARENT_OF = {1010372: 1010371, 1010376: 1010374}
PHASE = ROOT.parent / "_downloads" / "aimo_deepdive_2026-10-26" / "cb_phase_30038_all.json"  # optional
OWNER = "neelsirivara"  # our Codabench account; used only to count our own runs, never written to the PDF
OUT_JSON = RESULTS / "public_leaderboard.json"
OUT_TEX = PAPER / "leaderboard_macros.tex"
AUDIT = PAPER / "AUDIT.md"
ADDENDUM_MARK = "<!-- leaderboard-and-5-page-addendum (written by paper/make_leaderboard.py) -->"
MISSING = r"\textbf{??}"
TRACKS = ("main", "small")


# ---------------------------------------------------------------- exact binomial helpers
def binom_cdf(k: int, n: int, p: Fraction) -> Fraction:
    return sum(Fraction(math.comb(n, i)) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


def binom_sf(k: int, n: int, p: Fraction) -> Fraction:
    """P(X >= k)."""
    return 1 - binom_cdf(k - 1, n, p) if k > 0 else Fraction(1)


def _bisect(f, lo: float, hi: float, it: int = 200) -> float:
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval: lower solves P(X >= k | p) = alpha/2, upper solves P(X <= k | p) = alpha/2."""
    a2 = alpha / 2
    lo = 0.0 if k == 0 else _bisect(lambda p: float(binom_sf(k, n, Fraction(p))) >= a2, 0.0, 1.0)
    hi = 1.0 if k == n else _bisect(lambda p: float(binom_cdf(k, n, Fraction(p))) <= a2, 0.0, 1.0)
    return lo, hi


# ---------------------------------------------------------------- derive
def derive() -> dict:
    runs = json.loads(RUNS.read_text(encoding="utf-8"))
    old = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    mirror = json.loads(MIRROR.read_text(encoding="utf-8")) if MIRROR.exists() else None

    out: dict = {
        "sources": {
            "own_runs": str(RUNS.relative_to(ROOT)).replace("\\", "/"),
            "field": "snapshot of the live standings loaded by https://aimo-interp.github.io "
                     "(LEADERBOARD_API https://vps.josefkuchar.com/leaderboards), best submission per participant",
            "field_snapshot_file": "../_downloads/aimo_site_2026-11-06/mirror_leaderboards.json",
        },
        "note": "Public validation sets (v8 tasks). Not the final ranking, which uses an unpublished test set.",
    }
    if mirror is not None:
        out["field_snapshot_utc"] = mirror["last_updated_at"]
    else:
        out["field_snapshot_utc"] = old.get("field_snapshot_utc")

    for t in TRACKS:
        r = runs[t]
        cases = r["cases"]
        n = len(cases)
        acc = r["scores"]["accuracy"]
        correct = round(acc * n)
        assert abs(correct / n - acc) < 1e-12, (t, acc, n)
        assert r["summary"]["n"] == n and r["summary"]["correct"] == correct
        lo, hi = clopper_pearson(correct, n)
        rec = {
            "run_id": r["submission_child"],
            "n": n,
            "correct": correct,
            "accuracy": acc,
            "coverage": r["scores"]["coverage"],
            "invalid_predictions": r["scores"]["invalid_predictions"],
            "pred_robust": sum(bool(c["pred_robust"]) for c in cases),
            "accuracy_ci95_clopper_pearson": [lo, hi],
            "p_at_least_this_if_chance": float(binom_sf(correct, n, Fraction(1, 2))),
        }
        if mirror is not None:
            rows = mirror["leaderboards"][t]
            assert len({x["owner_name"] for x in rows}) == len(rows), "expected one row per participant"
            field = sorted((x["accuracy"] for x in rows), reverse=True)
            ours = [x for x in rows if x["submission_id"] in (rec["run_id"], PARENT_OF.get(rec["run_id"]))]
            assert len(ours) == 1, (t, "own run not on the board")
            board_score = ours[0]["accuracy"]
        else:
            field = old["tracks"][t]["field_scores"]
            board_score = old["tracks"][t]["board_score"]
        rec.update({
            "board_score": board_score,
            "field_scores": field,
            "field_n": len(field),
            "field_median": statistics.median(field),
            "field_max": max(field),
            "field_strictly_above": sum(x > board_score for x in field),
            "field_tied_incl_us": sum(x == board_score for x in field),
        })
        out.setdefault("tracks", {})[t] = rec

    # every run of our account on the public phase board (to support "no further uploads")
    if PHASE.exists():
        ph = json.loads(PHASE.read_text(encoding="utf-8"))
        own = sorted(s["id"] for s in ph["submissions"] if s.get("owner") == OWNER)
        out["own_board_runs"] = own
    else:
        out["own_board_runs"] = old.get("own_board_runs")

    m_ids = {c["id"]: c["pred_robust"] for c in runs["main"]["cases"]}
    s_ids = {c["id"]: c["pred_robust"] for c in runs["small"]["cases"]}
    shared = sorted(set(m_ids) & set(s_ids))
    assert shared == sorted(runs["shared_case_ids"])
    out["shared_cases"] = {
        "n": len(shared),
        "same_prediction_in_both_tracks": all(m_ids[i] == s_ids[i] for i in shared),
    }
    return out


# ---------------------------------------------------------------- macros
def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def write_macros(d: dict) -> None:
    L = ["% AUTO-GENERATED by paper/make_leaderboard.py from experiments/results/public_leaderboard.json -- do not edit"]

    def m(name: str, val) -> None:
        L.append(f"\\newcommand{{\\{name}}}{{{MISSING if val is None else val}}}")

    snap = d.get("field_snapshot_utc")
    m("LBSnapshot", None if not snap else snap[:10] + " " + snap[11:16] + " UTC")
    for t, P in (("main", "LBMain"), ("small", "LBSmall")):
        r = d["tracks"][t]
        lo, hi = r["accuracy_ci95_clopper_pearson"]
        m(P + "Run", r["run_id"])
        m(P + "N", r["n"])
        m(P + "Correct", r["correct"])
        m(P + "Acc", pct(r["accuracy"]))
        m(P + "AccCI", f"[{pct(lo)}, {pct(hi)}]")
        m(P + "PChance", f"{r['p_at_least_this_if_chance']:.2f}")
        m(P + "PredRobust", r["pred_robust"])
        m(P + "Board", f"{r['board_score']:.2f}")
        m(P + "FieldN", r["field_n"])
        m(P + "FieldMedian", f"{r['field_median']:.2f}")
        m(P + "FieldMax", f"{r['field_max']:.2f}")
        m(P + "Above", r["field_strictly_above"])
        m(P + "RankLo", r["field_strictly_above"] + 1)
        m(P + "RankHi", r["field_strictly_above"] + r["field_tied_incl_us"])
    m("LBSharedN", d["shared_cases"]["n"])
    OUT_TEX.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- audit addendum
def audit(d: dict) -> list[tuple[str, str, str, bool]]:
    nl2 = json.loads((RESULTS / "cv_nested_level1_r2.json").read_text(encoding="utf-8"))
    nl3 = json.loads((RESULTS / "cv_nested_level1.json").read_text(encoding="utf-8"))
    nested = {
        "acc75": nl2["accuracy"], "bal75": nl2["balanced_accuracy"],
        "acc120": nl3["accuracy"], "bal120": nl3["balanced_accuracy"],
    }
    lo_est, hi_est = min(nested.values()), max(nested.values())
    M, S = d["tracks"]["main"], d["tracks"]["small"]
    C: list[tuple[str, str, str, bool]] = []

    def claim(text, art, val, ok):
        C.append((text, art, val, bool(ok)))

    for name, r in (("Main", M), ("Small", S)):
        claim(f"{name} public run {r['run_id']}: {r['correct']}/{r['n']} correct, coverage 1.0, 0 invalid; the board shows the same score rounded",
              "public_runs_2026-10-26.json; field snapshot",
              f"acc {r['accuracy']:.4f}, board {r['board_score']:.2f}, cov {r['coverage']}, invalid {r['invalid_predictions']}",
              r["coverage"] == 1.0 and r["invalid_predictions"] == 0 and abs(round(r["accuracy"], 2) - r["board_score"]) < 1e-9)
        claim(f"{name}: field size and median of best-per-participant scores as stated",
              "public_leaderboard.json: tracks." + name.lower(),
              f"n {r['field_n']}, median {r['field_median']:.2f}, strictly above us {r['field_strictly_above']}, tied incl. us {r['field_tied_incl_us']}",
              r["field_n"] > 0)
        lo, hi = r["accuracy_ci95_clopper_pearson"]
        claim(f"{name}: the exact 95% CI contains chance (0.5) and every nested Level-1 estimate (acc/bal, 75- and 120-pool), so the set cannot distinguish them",
              "public_leaderboard.json; cv_nested_level1_r2.json; cv_nested_level1.json",
              f"CI [{lo:.3f}, {hi:.3f}] vs nested {lo_est:.3f}-{hi_est:.3f}",
              lo < 0.5 < hi and lo < lo_est and hi_est < hi)
        claim(f"{name}: not significantly above chance (one-sided exact P(X >= k | p = 0.5) > 0.05)",
              "public_leaderboard.json", f"p {r['p_at_least_this_if_chance']:.3f}", r["p_at_least_this_if_chance"] > 0.05)
    claim("Final standings: both scores are below the field median, and the best entries reach 100% on both tracks (Sec. 4.3)",
          "public_leaderboard.json", f"main {M['board_score']:.2f} vs {M['field_median']:.2f} (max {M['field_max']:.2f}); small {S['board_score']:.2f} vs {S['field_median']:.2f} (max {S['field_max']:.2f})",
          M["board_score"] < M["field_median"] and S["board_score"] < S["field_median"] and M["field_max"] == 1.0 and S["field_max"] == 1.0)
    claim("The two public sets share cases, and the shipped problem-only model predicts them identically in both tracks (partly the same evidence)",
          "public_runs_2026-10-26.json: shared_case_ids", f"{d['shared_cases']['n']} shared, identical {d['shared_cases']['same_prediction_in_both_tracks']}",
          d["shared_cases"]["n"] > 0 and d["shared_cases"]["same_prediction_in_both_tracks"])
    claim("Both public scores lie inside the range spanned by the nested Level-1 estimates' 95% CIs (consistent with the offline estimate)",
          "cv_nested_level1_r2.json, cv_nested_level1.json",
          f"main {M['accuracy']:.3f}, small {S['accuracy']:.3f}; nested acc CIs {nl2['accuracy_ci']}, {nl3['accuracy_ci']}",
          all(min(nl2["accuracy_ci"][0], nl3["accuracy_ci"][0]) < r["accuracy"] < max(nl2["accuracy_ci"][1], nl3["accuracy_ci"][1]) for r in (M, S)))
    own = d.get("own_board_runs")
    claim("Sec. 4.3: our account has exactly the two scored runs on the public phase board (no further uploads probed it)",
          "../_downloads/aimo_deepdive_2026-10-26/cb_phase_30038_all.json (via public_leaderboard.json: own_board_runs)",
          f"{own}", own is not None and sorted(own) == sorted([M["run_id"], S["run_id"]]))

    # ---- directional statements that are new in the 5-page main body (re-derived from the result JSON)
    def j(rel):
        return json.loads((RESULTS / rel).read_text(encoding="utf-8"))

    an, base, nsel, tp = j("analysis.json"), j("cv_baselines.json"), j("cv_nested_selection.json"), j("round3/transfer_probe.json")
    always = base["always_true"]["accuracy"]
    learned = {"L1 shipped": an["best"]["L1"]["accuracy"], "L1 nested 75": nested["acc75"], "L1 nested 120": nested["acc120"],
               "L2 best": an["best"]["L2_hidden_only"]["accuracy"], "L2 nested": nsel["accuracy"],
               "L3 best": an["best"]["L3_wb_only"]["accuracy"], "MATH probe": tp["encoders"]["deepseek"]["T1_rows"]["accuracy"]}
    claim("Sec. 4.1: no learned model in Table 1 beats always-robust on raw accuracy (point estimates)",
          "analysis.json, cv_nested_*.json, round3/transfer_probe.json vs cv_baselines.json: always_true",
          json.dumps({k: round(v, 3) for k, v in learned.items()}) + f" vs {always:.3f}", all(v < always for v in learned.values()))
    ph = an["paired"]["hidden_any_minus_L1"]
    claim("Sec. 4.2: best hidden-state probe vs shipped Level 1, paired balanced-accuracy CI includes zero (statistically indistinguishable)",
          "analysis.json: paired.hidden_any_minus_L1", f"dBal {ph['delta_balanced_accuracy']:+.3f} CI {ph['delta_balanced_accuracy_ci']}",
          ph["delta_balanced_accuracy_ci"][0] < 0 < ph["delta_balanced_accuracy_ci"][1])
    l3 = an["best"]["L3_wb_only"]
    claim("Sec. 4.2: Level-3 logit statistics carry no signal (best variant's AUROC below 0.5 and its CI includes 0.5)",
          "analysis.json: best.L3_wb_only", f"AUROC {l3['auroc']:.3f} CI {l3['auroc_ci']}", l3["auroc"] < 0.5 and l3["auroc_ci"][0] < 0.5 < l3["auroc_ci"][1])
    gm = json.loads((ROOT / "experiments" / "mac_features" / "cv_results.json").read_text(encoding="utf-8"))["models"]["deepseek-ai_DeepSeek-R1-0528-Qwen3-8B"]["generation_math"]
    claim("Sec. 4.2: the organisers' 14 generation features rank DeepSeek's MATH labels below prompt length alone (point estimates)",
          "mac_features/cv_results.json: generation_math.lr_org14 vs lr_prompt_only", f"{gm['lr_org14']['auroc']} vs {gm['lr_prompt_only']['auroc']}",
          gm["lr_org14"]["auroc"] < gm["lr_prompt_only"]["auroc"])
    dr = j("decision_rules.json")
    vals = {k: v["val_oof"]["accuracy"] for k, v in dr["rules"].items()}
    claim("Sec. 4.4: no batch decision rule beats always-non-robust (0.625) on the val-sample (with rows 39 and 51: no text candidate, label definition or rule does)",
          "decision_rules.json: rules.*.val_oof.accuracy", json.dumps({k: round(v, 3) for k, v in vals.items()}), max(vals.values()) <= 0.625 + 1e-9)
    art = json.loads((ROOT / "submission" / "bundle" / "artifacts" / "level1.json").read_text(encoding="utf-8"))
    claim("Sec. 3: the shipped Level-1 artifact has no per-configuration offsets, so every configuration of a problem gets the same prediction",
          "submission/bundle/artifacts/level1.json (read only): group_offsets, default_offset", f"group_offsets {art['group_offsets']}, default_offset {art['default_offset']}",
          not art["group_offsets"] and art["default_offset"] == 0.0)
    return C


SECTION_MAP = [  # updated 2026-10-30 (Sec. 4.3 every evaluation stage, Sec. 4.4 design shift, Appendix G)
    ("Abstract and Sec. 1 Introduction", "1, 9, 12, 32-33, 47, 56, 61, 66, 79, 81, 95, 97, 102, 104; L1, L3-L5, L7-L8"),
    ("Sec. 2 Task, data and protocol", "1, 2, 4, 106 (counts: `data/data_summary.json`)"),
    ("Sec. 3 Method (shipped Level 1, Levels 2-3, decision rule, bundle; clamp inert on per-case calls)", "13, 28-31, 36, 40, 42, 65, 100; L18"),
    ("Table 1 and Sec. 4.1 (the shipped model and a nested estimate of its selection)", "4, 8, 9, 12, 21, 32-34, 46-47, 56; L13"),
    ("Table 2 and Sec. 4.2 (rules fixed in advance)", "7, 12, 13, 18, 20, 21, 44, 45, 56, 58, 61, 64, 66, 79, 81, 87, 89, 107, 108; L14-L16"),
    ("Table 3 and Sec. 4.3 Every evaluation stage (train, val-sample, private validation, test pending)", "9, 25, 27, 28, 43, 102; L1-L12"),
    ("Sec. 4.4 The evaluation-design shift", "25, 39, 43, 94-99, 103, 105, 109; L17, L18"),
    ("Sec. 5 Conclusion", "12, 32-33, 43, 47, 66, 79, 81, 95; L3, L7"),
    ("AI Use Statement, Limitations (outside the page count)", "21, 33, 36, 47, 58, 79, 80, 86, 87, 94-97, 100; L3, L7, L10, L18"),
    ("Appendix A-I (A-F and H-I moved unchanged from the 22-page version, refs updated; G new: design shift)",
     "detailed versions of all rows above, plus 3, 5, 10, 11, 14-17, 19, 22-24, 26, 35, 37, 38, 41, 48-50, 52-55, 57, 59, 60, 62, 63, 67-78, 82-85, 88, 90-93; Appendix G: 94-103, 105, 109"),
]


def write_audit(C) -> None:
    head = AUDIT.read_text(encoding="utf-8") if AUDIT.exists() else "# Claim audit\n"
    head = head.split(ADDENDUM_MARK)[0].rstrip() + "\n"
    nfail = sum(not ok for *_, ok in C)
    out = [head, ADDENDUM_MARK, "",
           "## Addendum: private validation (public leaderboard) and the 5-page restructure (2026-10-26; section map updated 2026-10-30)", "",
           "Re-derived by `paper/make_leaderboard.py` (exact binomial arithmetic, standard library). L1-L12: the public",
           "leaderboard, from our own run records and a snapshot of the live standings (macros in",
           "`paper/leaderboard_macros.tex`). L13-L18: directional statements that are new in the 5-page main body,",
           "re-derived from the result JSON files.", "",
           "| # | Claim | Artifact | Values | Result |", "|---|---|---|---|---|"]
    for i, (text, art, val, ok) in enumerate(C, 1):
        out.append(f"| L{i} | {text} | `{art}` | {val} | {'PASS' if ok else 'FAIL'} |")
    out += ["", f"**{len(C)} addendum claims, {nfail} failing.**", "",
            "### Where the audited claims now appear (5-page main body + unlimited appendix)", "",
            "Moving text did not change any number: every number is still a macro from `results_macros.tex` or",
            "`leaderboard_macros.tex`. Claims stated in the main body point to the audit rows below; all other rows",
            "back text that moved to the appendix unchanged.", "",
            "| Location in `main.tex` | Audit rows |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in SECTION_MAP]
    AUDIT.write_text("\n".join(out) + "\n", encoding="utf-8")
    if nfail:
        print(f"{nfail} addendum claims FAIL", file=sys.stderr)


def main() -> None:
    d = derive()
    OUT_JSON.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    write_macros(d)
    C = audit(d)
    write_audit(C)
    for t in TRACKS:
        r = d["tracks"][t]
        print(t, r["run_id"], f"{r['correct']}/{r['n']}", [round(x, 4) for x in r["accuracy_ci95_clopper_pearson"]],
              f"p_chance={r['p_at_least_this_if_chance']:.4f}", "field", r["field_n"], r["field_median"],
              "above", r["field_strictly_above"], "tied", r["field_tied_incl_us"])
    print("claims", len(C), "failing", sum(not c[3] for c in C))


if __name__ == "__main__":
    main()
