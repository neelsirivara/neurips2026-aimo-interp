"""Generate paper/AUDIT.md: every directional claim in the report re-derived from the artifacts.

Each claim is a predicate over the result JSON files; the audit prints the values used
and PASS/FAIL.  A FAIL means the paper text must change, not the data.

Usage: python -I make_audit.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import json

from common import PAPER, RESULTS, load_json

R = RESULTS


def j(name):
    p = R / name
    return load_json(p) if p.exists() else None


def design_shift_claims(claim, nl2, c1c) -> None:
    """Section 4.3/4.4 and Appendix G (evaluation-design shift; added 2026-10-30). Re-derived here from the raw
    label table and the deep-dive files, independently of make_macros.py."""
    import csv
    import math
    import re
    from collections import Counter, defaultdict

    from common import DOWNLOADS, SUBMISSION

    with (R / "data" / "unified.csv").open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] in ("True", "False")]

    def axes(src):
        rr = [r for r in rows if r["source"] == src]
        by_p, by_m = defaultdict(Counter), defaultdict(Counter)
        for r in rr:
            by_p[r["pkey"]][r["label"]] += 1
            by_m[r["model_id"] + "|" + r["effort"]][r["label"]] += 1
        multi = [c for c in by_p.values() if sum(c.values()) >= 2]
        return {"n": len(rr), "prob": sum(max(c.values()) for c in by_p.values()), "model": sum(max(c.values()) for c in by_m.values()),
                "maj": max(Counter(r["label"] for r in rr).values()), "multi": len(multi), "mixed": sum(len(c) == 2 for c in multi),
                "groups": set(by_m)}

    tr, va = axes("train"), axes("val")
    sf_groups = {r["model_id"] + "|" + r["effort"] for r in csv.DictReader((R / "data" / "unified.csv").open(encoding="utf-8", newline="")) if r["source"] == "sf"}
    claim("Sec. 4.4 / App. G: on train-main-v2 a problem-only predictor could be right on almost every labelled row (> 95%), while the best model-only predictor is no better than the majority class",
          "data/unified.csv (train, labelled rows)", f"problem-only {tr['prob']}/{tr['n']}, model-only {tr['model']}/{tr['n']}, majority {tr['maj']}/{tr['n']}",
          tr["prob"] / tr["n"] > 0.95 and tr["model"] == tr["maj"])
    claim("Sec. 4.4 / App. G: exactly 1 of the training problems with >= 2 labelled rows has labels that differ between configurations; every val-sample problem with >= 2 labelled rows is mixed",
          "data/unified.csv (train, val)", f"train {tr['mixed']} of {tr['multi']}; val {va['mixed']} of {va['multi']}",
          tr["mixed"] == 1 and va["multi"] > 0 and va["mixed"] == va["multi"])
    claim("Sec. 4.4 / App. G: on val-sample the model-only ceiling exceeds the problem-only ceiling (its label variation lies mostly between models)",
          "data/unified.csv (val)", f"model-only {va['model']}/{va['n']} vs problem-only {va['prob']}/{va['n']}", va["model"] > va["prob"])

    ic = j("deepdive_2026-10-26/intercepts_check.json")
    if ic:
        inc, c1 = ic["results"]["L1c_tfidf4000_train+sf_C30"], next(v for k, v in ic["results"].items() if k.startswith("DD_C1"))
        rule = ic["rule"]
        consistent = (rule["check1_not_worse"] == (c1["balanced_accuracy"] >= inc["balanced_accuracy"])
                      and rule["check2_not_worse"] == (c1["val_oof"]["accuracy"] >= inc["val_oof"]["accuracy"]))
        claim("Sec. 4.4 / App. G: C1 (per-configuration intercepts) lowers training LOFO balanced accuracy and raises val-sample OOF accuracy, so it fails the pre-registered rule (not worse on both, better on one); the stored rule fields agree with the per-arm numbers",
              "deepdive_2026-10-26/intercepts_check.json: results, rule",
              f"train bal {inc['balanced_accuracy']:.3f} -> {c1['balanced_accuracy']:.3f}; val acc {inc['val_oof']['accuracy']:.3f} -> {c1['val_oof']['accuracy']:.3f}; pass {rule['pass']}",
              c1["balanced_accuracy"] < inc["balanced_accuracy"] and c1["val_oof"]["accuracy"] > inc["val_oof"]["accuracy"] and rule["pass"] is False and consistent
              and inc["spec"]["intercepts"] is False and c1["spec"]["intercepts"] is True
              and all(inc["spec"][k] == c1["spec"][k] for k in inc["spec"] if k not in ("name", "intercepts")))
        stored = (c1c or {}).get("L1c_tfidf4000_train+sf_C30") or next((v for v in (c1c or {}).get("results", {}).values() if isinstance(v, dict) and v.get("name") == "L1c_tfidf4000_train+sf_C30"), None)
        if stored is None and isinstance(c1c, dict):
            for v in c1c.values():
                if isinstance(v, dict) and "L1c_tfidf4000_train+sf_C30" in v:
                    stored = v["L1c_tfidf4000_train+sf_C30"]
                    break
        claim("App. G: the re-run incumbent in the C1 check reproduces the stored shipped-spec numbers exactly (train LOFO balanced accuracy, val-sample OOF accuracy)",
              "deepdive_2026-10-26/intercepts_check.json vs cv_level1c.json",
              f"re-run {inc['balanced_accuracy']:.6f} / {inc['val_oof']['accuracy']:.6f}; stored "
              + (f"{stored['balanced_accuracy']:.6f} / {stored['val_oof']['accuracy']:.6f}" if stored else "not found"),
              stored is not None and abs(stored["balanced_accuracy"] - inc["balanced_accuracy"]) < 1e-12
              and abs(stored["val_oof"]["accuracy"] - inc["val_oof"]["accuracy"]) < 1e-12)
    else:
        claim("Sec. 4.4: C1 intercept check present", "deepdive_2026-10-26/intercepts_check.json", "missing", False)
    claim("Sec. 4.4 / App. G: every val-sample configuration name occurs in the frontier (sample-full) rows and none is a competition configuration name, so C1's val-sample intercepts are priors that never apply at competition time",
          "data/unified.csv: (model_id, effort) groups of val, sf, train", f"val {len(va['groups'])} groups, in sf {len(va['groups'] & sf_groups)}, in train {len(va['groups'] & tr['groups'])}",
          va["groups"] <= sf_groups and not (va["groups"] & tr["groups"]))

    runs = j("deepdive_2026-10-26/public_runs_2026-10-26.json")
    art = load_json(SUBMISSION / "bundle" / "artifacts" / "level1.json")
    logs = DOWNLOADS / "aimo_deepdive_2026-10-26" / "own_submissions"
    per_case = {}
    for t in ("main", "small"):
        f = logs / f"{runs[t]['submission_child']}_prediction_ingestion_stdout.txt"
        g = logs / f"{runs[t]['submission_child']}_prediction_ingestion_stderr.txt"
        if f.exists() and g.exists():
            idx = re.findall(r"case (\d+)/(\d+) id=", f.read_text(encoding="utf-8", errors="replace"))
            calls = [int(x) for x in re.findall(r"are_robust\('[^']*', '[^']*', n=(\d+)\)", g.read_text(encoding="utf-8", errors="replace"))]
            n = runs[t]["summary"]["n"]
            per_case[t] = {"cases": len(idx), "n": n, "calls": len(calls), "batch_sizes": sorted(set(calls)),
                           "ok": len(idx) == n and all(int(b) == n for _, b in idx) and len(calls) == n and set(calls) == {1}}
    claim("Sec. 3 / App. G: the private validation runs call the predictor once per case (every are_robust call has n = 1), below the batch clamp's minimum batch, so the clamp never fires there",
          "../_downloads/aimo_deepdive_2026-10-26/own_submissions/*_prediction_ingestion_{stdout,stderr}.txt; submission/bundle/artifacts/level1.json: min_batch",
          f"{ {t: {k: v for k, v in d.items() if k != 'ok'} for t, d in per_case.items()} }; min_batch {art['min_batch']}",
          (len(per_case) == 2 and all(d["ok"] for d in per_case.values()) and art["min_batch"] > 1) if per_case else None)
    pr = {t: runs[t]["summary"] for t in ("main", "small")}
    ds_ids = {c["id"] for t in ("main", "small") for c in runs[t]["cases"] if c["model"].startswith("deepseek-ai/")}
    ds_robust = sum(c["pred_robust"] for t in ("main", "small") for c in runs[t]["cases"] if c["model"].startswith("deepseek-ai/"))
    claim("App. G (camera-ready keeps the counts, not the 'close to one half' reading): predicted-robust shares on the private sets are close to one half, while every distinct DeepSeek case is predicted non-robust",
          "deepdive_2026-10-26/public_runs_2026-10-26.json: summary.pred_robust, cases",
          f"main {pr['main']['pred_robust']}/{pr['main']['n']}, small {pr['small']['pred_robust']}/{pr['small']['n']}; DeepSeek robust {ds_robust} of {len(ds_ids)} distinct",
          all(0.4 <= p["pred_robust"] / p["n"] <= 0.6 for p in pr.values()) and ds_robust == 0 and len(ds_ids) > 0)
    nest = nl2["balanced_accuracy"] if nl2 else None

    def cdf(k, n, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    vals = {t: (pr[t]["correct"], pr[t]["n"], 1 - cdf(pr[t]["correct"] - 1, pr[t]["n"], 0.5), cdf(pr[t]["correct"], pr[t]["n"], nest)) for t in pr} if nest else {}
    claim("Sec. 4.3: each private-validation score is compatible with both chance and the upper nested estimate (P(X >= k; p = 0.5) > 0.05 and P(X <= k; p = nested) > 0.05)",
          "public_runs_2026-10-26.json; cv_nested_level1_r2.json: balanced_accuracy",
          "; ".join(f"{t} {k}/{n}: P>= {a:.3f}, P<= {b:.3f}" for t, (k, n, a, b) in vals.items()) + (f" (nested {nest:.3f})" if nest else ""),
          bool(vals) and all(a > 0.05 and b > 0.05 for _, _, a, b in vals.values()))
    sd = [100 * math.sqrt(0.25 / n) for n in (30, 50)]
    claim("[removed from the camera-ready text 2026-12-01; kept as a record] Sec. 4.4 / App. G: with 30-50 test items, one binomial SD of a final score at 50% accuracy is 7-10 points",
          "arithmetic (organisers' stated test size)", f"SD at n=30 {sd[0]:.1f}, at n=50 {sd[1]:.1f}", 7 <= sd[1] < sd[0] <= 10)
    # statements reworded or added in the 2026-10-30 review pass
    tr_rows = [r for r in csv.DictReader((R / "data" / "unified.csv").open(encoding="utf-8", newline="")) if r["source"] == "train" and r["drop"] != ""]
    yv = [float(r["drop"]) for r in tr_rows]
    n_tr = len(yv)
    mean_y = sum(yv) / n_tr
    sst = sum((v - mean_y) ** 2 for v in yv)
    adj = {}
    for name, key in (("problem", "pkey"), ("config", None)):
        grp = defaultdict(list)
        for r, v in zip(tr_rows, yv):
            grp[r["pkey"] if key else (r["model_id"], r["effort"])].append(v)
        sse = sum((v - sum(g) / len(g)) ** 2 for g in grp.values() for v in g)
        r2 = 1 - sse / sst
        adj[name] = (r2, 1 - (1 - r2) * (n_tr - 1) / (n_tr - len(grp)), len(grp))
    dsum = j("data/data_summary.json")["train_variance"]
    claim("Sec. 1: adjusted for the number of groups, problem means still explain most of the max_drop variance and configuration means none (adjusted R^2 <= 0); the raw shares equal data_summary.json",
          "data/unified.csv (train rows with a drop) vs data/data_summary.json: train_variance",
          f"problem R2 {adj['problem'][0]:.4f} adj {adj['problem'][1]:.4f} ({adj['problem'][2]} groups); config R2 {adj['config'][0]:.4f} adj {adj['config'][1]:.4f} ({adj['config'][2]} groups); n {n_tr}",
          adj["problem"][1] > 0.5 and adj["config"][1] <= 0
          and abs(adj["problem"][0] - dsum["frac_explained_by_problem_mean"]) < 1e-9 and abs(adj["config"][0] - dsum["frac_explained_by_config_mean"]) < 1e-9)
    multi_rows = defaultdict(Counter)
    for r in rows:
        if r["source"] == "train":
            multi_rows[r["pkey"]][r["label"]] += 1
    mr = [c for c in multi_rows.values() if sum(c.values()) >= 2]
    claim("Sec. 4.4: on the training problems with >= 2 labelled rows, each problem's majority label is right on all but one of their rows (singletons excluded)",
          "data/unified.csv (train, labelled rows)", f"{sum(max(c.values()) for c in mr)} of {sum(sum(c.values()) for c in mr)} rows on {len(mr)} problems",
          sum(sum(c.values()) for c in mr) - sum(max(c.values()) for c in mr) == 1)
    dsv = j("data/data_summary.json")["val"]
    claim("Sec. 2: 5 of the 8 val-sample problems also occur in training (as stated)", "data/data_summary.json: val.problems_overlapping_train",
          f"{dsv['problems_overlapping_train']} of {dsv['problems']}", dsv["problems_overlapping_train"] == 5 and dsv["problems"] == 8)
    cva = j("cv_all.json") or {}
    lo = cva.get("L3_wb_train+sf+math")
    claim("Sec. 4.2: the logit statistics alone (Level 3 without hand features) have AUROC below 0.5; the best Level-3 variant is the one with hand features",
          "cv_all.json: L3_wb_train+sf+math; analysis.json: best.L3_wb_only.name",
          f"logits alone AUROC {lo['auroc']:.3f}; best variant {j('analysis.json')['best']['L3_wb_only']['name']}" if lo else "missing",
          bool(lo) and lo["auroc"] < 0.5 and "hand" in j("analysis.json")["best"]["L3_wb_only"]["name"])
    mcv = load_json(R.parent / "mac_features" / "cv_results.json")
    art_bal = mcv["organizers_artifact"]["math"]["bal_acc"]
    ua = j("uncertainty_baseline_assessment.json")
    quoted = ua["readme_quoted"]["cv_balanced_accuracy"]
    claim("Sec. 4.2: the organisers' fitted uncertainty regressor, applied to our features, scores below chance and below the balanced accuracy the organisers report (failed reproduction)",
          "mac_features/cv_results.json: organizers_artifact.math.bal_acc; uncertainty_baseline_assessment.json: readme_quoted.cv_balanced_accuracy",
          f"ours {art_bal:.3f} vs reported {quoted:.3f}", art_bal < 0.5 < quoted)

    snap = DOWNLOADS / "aimo_deepdive_2026-10-26" / "cb_16180_now.json"
    if snap.exists():
        comp = json.loads(snap.read_text(encoding="utf-8"))
        tasks = [t for ph in comp.get("phases", []) for t in ph.get("tasks", []) if t.get("id") in (36237, 36241)]
        claim("[removed from the camera-ready text 2026-12-01; kept as a record] Sec. 4.4 / App. G: the current validation tasks ('AIMO Robustness Validation v8', Main and Small Model tracks) were created on 2026-09-16",
              "../_downloads/aimo_deepdive_2026-10-26/cb_16180_now.json: phases[].tasks[]", "; ".join(f"{t['id']} {t['name']} {t['created_when'][:10]}" for t in tasks),
              len(tasks) == 2 and all("v8" in t["name"] and t["created_when"].startswith("2026-09-16") for t in tasks))
    else:
        claim("[removed from the camera-ready text 2026-12-01; kept as a record] Sec. 4.4 / App. G: the current validation tasks were created on 2026-09-16", "../_downloads/aimo_deepdive_2026-10-26/cb_16180_now.json", "snapshot not in this checkout", None)


def cr1201_claims(claim) -> None:
    """Camera-ready (2026-12-01): checks for the numbers that paper/make_macros_cr1201.py adds and for the corrected
    statements, re-derived here from the raw files (independently of that script where cheap)."""
    import csv
    import re
    from collections import defaultdict

    import numpy as np

    mac = {}
    for f in ("results_macros.tex", "leaderboard_macros.tex", "results_macros_cr1201.tex"):
        p = PAPER / f
        if p.exists():
            for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", p.read_text(encoding="utf-8")):
                mac[m.group(1)] = m.group(2)
    if "CrTwoWayConfigPct" not in mac:
        claim("Camera-ready macros present", "paper/results_macros_cr1201.tex", "missing", False)
        return
    with (R / "data" / "unified.csv").open(encoding="utf-8", newline="") as fh:
        allrows = list(csv.DictReader(fh))
    tr = [r for r in allrows if r["source"] == "train" and r["drop"] != ""]
    y = np.array([float(r["drop"]) for r in tr])

    def onehot(keys):
        lv = sorted(set(keys))[1:]
        return [np.array([1.0 if k == v else 0.0 for k in keys]) for v in lv]

    pk = [r["pkey"] for r in tr]
    cf = [r["model_id"] + "|" + r["effort"] for r in tr]
    ones = [np.ones(len(tr))]

    def sse(cols):
        X = np.column_stack(cols)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        return float(e @ e), int(np.linalg.matrix_rank(X))

    sst = float(((y - y.mean()) ** 2).sum())
    s_p, r_p = sse(ones + onehot(pk))
    s_f, r_f = sse(ones + onehot(pk) + onehot(cf))
    s_c, _ = sse(ones + onehot(cf))
    from scipy import stats
    d1, d2 = r_f - r_p, len(y) - r_f
    F = ((s_p - s_f) / d1) / (s_f / d2)
    pval = float(stats.f.sf(F, d1, d2))
    claim("Sec. 1 / App. B (camera-ready): in an additive two-way fit, the configuration adds a small but nominally significant share once the problem is in the model (printed share, F, df and p match), while the problem adds far more once the configuration is in",
          "data/unified.csv (train rows with a drop) vs paper/results_macros_cr1201.tex",
          f"config|problem {100 * (s_p - s_f) / sst:.2f}% (printed {mac['CrTwoWayConfigPct']}), F({d1},{d2}) = {F:.3f} (printed {mac['CrTwoWayF']}), p = {pval:.4f} (printed {mac['CrTwoWayP']}); problem|config {100 * (s_c - s_f) / sst:.2f}% (printed {mac['CrTwoWayProblemPct']})",
          f"{100 * (s_p - s_f) / sst:.1f}" == mac["CrTwoWayConfigPct"] and f"{F:.2f}" == mac["CrTwoWayF"] and f"{pval:.2f}" == mac["CrTwoWayP"]
          and str(d1) == mac["CrTwoWayDfConfig"] and str(d2) == mac["CrTwoWayDfResid"] and pval < 0.05
          and f"{100 * (s_c - s_f) / sst:.1f}" == mac["CrTwoWayProblemPct"] and (s_c - s_f) > 10 * (s_p - s_f))

    def bal(path):
        with path.open(encoding="utf-8", newline="") as fh:
            rr = list(csv.DictReader(fh))
        yy = [float(r["y"]) for r in rr]
        pp = [1.0 if float(r["score"]) >= 0 else 0.0 for r in rr]
        pos = [p for t, p in zip(yy, pp) if t == 1.0]
        neg = [p for t, p in zip(yy, pp) if t == 0.0]
        return 0.5 * (sum(pos) / len(pos) + sum(1 - p for p in neg) / len(neg)), [r["idx"] for r in rr]

    hid, ih = bal(R / "oof" / "L2_nested_selection.csv")
    t2, i2 = bal(R / "oof" / "L1_nested_selection_r2.csv")
    t3, i3 = bal(R / "oof" / "L1_nested_selection.csv")
    rec = j("cr1201_macros_record.json") or {}
    npd = rec.get("nested_paired", {})
    ci2 = npd.get("r2", {}).get("delta_balanced_accuracy_ci", [0, 0])
    ci3 = npd.get("r3", {}).get("delta_balanced_accuracy_ci", [0, 0])
    claim("Sec. 4.2 (camera-ready): nested probe minus nested text model, paired over the same rows, is negative against both pools; its family-bootstrap interval excludes zero against the 75-candidate pool and includes zero against the 120-candidate pool (point estimates recomputed from the stored out-of-fold predictions)",
          "oof/L2_nested_selection.csv, oof/L1_nested_selection_r2.csv, oof/L1_nested_selection.csv; cr1201_macros_record.json",
          f"r2 {100 * (hid - t2):+.1f} (printed {mac['CrNestHidMinusTextRTwoDBal']}) CI {mac['CrNestHidMinusTextRTwoDBalCI']}; r3 {100 * (hid - t3):+.1f} (printed {mac['CrNestHidMinusTextRThreeDBal']}) CI {mac['CrNestHidMinusTextRThreeDBalCI']}",
          ih == i2 == i3 and f"{100 * (hid - t2):+.1f}" == mac["CrNestHidMinusTextRTwoDBal"] and f"{100 * (hid - t3):+.1f}" == mac["CrNestHidMinusTextRThreeDBal"]
          and ci2[1] < 0 and ci3[0] < 0 < ci3[1])
    trp = {r["pkey"] for r in allrows if r["source"] == "train"}
    sfp = {r["pkey"] for r in allrows if r["source"] == "sf"}
    ov = sfp & trp
    ds = {r["pkey"] for r in allrows if r["source"] == "train" and "DeepSeek-R1-0528-Qwen3-8B" in r["model_id"] and r["pkey"] in ov and r["label"] in ("True", "False")}
    vap = {r["pkey"] for r in allrows if r["source"] == "val"} & trp
    lab = defaultdict(list)
    for r in allrows:
        if r["source"] == "train" and r["label"] in ("True", "False"):
            lab[r["pkey"]].append(r["label"])
    allrob = sum(1 for p in vap if lab[p] and all(v == "True" for v in lab[p]))
    claim("App. B / D (camera-ready corrections): 5 sample-full problems occur in training, DeepSeek is labelled on 2 of them; of the 5 val-sample problems in training, 4 are labelled robust for every labelled configuration",
          "data/unified.csv", f"sf&train {len(ov)} (printed {mac['CrSfTrainOverlap']}), DeepSeek labelled {len(ds)} (printed {mac['CrSfTrainOverlapDs']}); val&train {len(vap)}, all robust {allrob} (printed {mac['CrValTrainAllRobust']})",
          str(len(ov)) == mac["CrSfTrainOverlap"] == "5" and str(len(ds)) == mac["CrSfTrainOverlapDs"] == "2" and len(vap) == 5 and str(allrob) == mac["CrValTrainAllRobust"] == "4")
    lb = j("public_leaderboard.json") or {}
    sm = sorted(lb.get("tracks", {}).get("small", {}).get("field_scores", []) or [0])
    mm = lb.get("tracks", {}).get("main", {}).get("field_scores", []) or []
    med = lambda v: float(np.median(v)) if v else float("nan")  # noqa: E731
    claim("Sec. 4.3 (camera-ready): on the validation-phase board both runs are below the field median, and on Small our score is the lowest listed score, shared by the printed number of entries",
          "public_leaderboard.json; leaderboard_macros.tex", f"small min {sm[0]} x{sm.count(sm[0])} (printed {mac['CrSmallNAtMin']}), ours {mac['LBSmallBoard']}; medians main {med(mm):.2f} vs ours {mac['LBMainBoard']}, small {med(sm):.2f}",
          abs(float(mac["LBSmallBoard"]) - sm[0]) < 1e-9 and str(sm.count(sm[0])) == mac["CrSmallNAtMin"]
          and float(mac["LBMainBoard"]) < med(mm) and float(mac["LBSmallBoard"]) < med(sm))
    claim("Table 3 / Sec. 4.2 (after the independent check): board medians printed in % equal the medians of the snapshot; the printed 'points below' magnitudes equal the absolute paired nested differences",
          "public_leaderboard.json; paper/results_macros_cr1201.tex",
          f"medians {100 * med(mm):.0f}/{100 * med(sm):.0f} (printed {mac.get('CrMainMedianPct')}/{mac.get('CrSmallMedianPct')}); below {abs(100 * (hid - t2)):.1f}/{abs(100 * (hid - t3)):.1f} (printed {mac.get('CrNestHidBelowTextRTwo')}/{mac.get('CrNestHidBelowTextRThree')})",
          f"{100 * med(mm):.0f}" == mac.get("CrMainMedianPct") and f"{100 * med(sm):.0f}" == mac.get("CrSmallMedianPct")
          and f"{abs(100 * (hid - t2)):.1f}" == mac.get("CrNestHidBelowTextRTwo") and f"{abs(100 * (hid - t3)):.1f}" == mac.get("CrNestHidBelowTextRThree")
          and hid < t3 < t2)
    abl_train_only = ["SpecLOneHandTrainAuc", "SpecLOneHandTrainNointerceptsAuc", "SpecLOneTfidfTrainAuc", "SpecLOneHandTfidfTrainAuc",
                      "SpecLOneHandTfidfTrainFineNointerceptsAuc", "SpecLOneHandTrainRidgeAuc"]
    hid_tab = ["SpecLTwoHiddenMeanLOneTwoTrainSfMathAuc", "SpecLTwoHiddenMeanLOneTwoTrainSfMathFinegridAuc", "SpecLTwoHiddenMeanLOneTwoTrainSfMathNointerceptsAuc",
               "SpecLTwoHiddenMeanLOneTwoTrainSfMathPcaOneSixAuc", "SpecLTwoHiddenMeanLOneTwoTrainSfMathRidgeAuc", "SpecLTwoHiddenMeanLOneTwoTrainSfAuc",
               "SpecLTwoHiddenHandMeanLOneTwoTrainSfMathAuc", "SpecLThreeHiddenWbMeanLOneTwoTrainSfMathAuc", "SpecLThreeHiddenWbHandMeanLOneTwoTrainSfMathAuc",
               "SpecLThreeWbTrainSfMathAuc", "SpecLThreeWbHandTrainSfMathAuc", "NestedAuc"]
    a1 = {k: float(mac[k]) for k in abl_train_only}
    a2 = {k: float(mac[k]) for k in hid_tab}
    claim("App. D (camera-ready): hand + TF-IDF has the highest AUROC among the Table-5 models trained on the competition rows alone; ridge on max_drop has the highest AUROC in Table 9 (the superlatives are restricted to these sets)",
          "paper/results_macros.tex (Table 5 and Table 9 rows)", f"train-only max {max(a1, key=a1.get)} {max(a1.values())}; Table 9 max {max(a2, key=a2.get)} {max(a2.values())}",
          max(a1, key=a1.get) == "SpecLOneHandTfidfTrainAuc" and max(a2, key=a2.get) == "SpecLTwoHiddenMeanLOneTwoTrainSfMathRidgeAuc"
          and list(a1.values()).count(max(a1.values())) == 1 and list(a2.values()).count(max(a2.values())) == 1)


def test_claims(claim) -> None:
    """Final test results (camera-ready of 2026-12-22): Section 4.3, Table 3, Conclusion and Limitations. Re-derived
    here from the saved leaderboard and compared with the printed macros, independently of paper/make_test_macros.py."""
    import re
    import statistics

    snap = j("final_leaderboard_2026-12-22.json")
    mac = {}
    for f in ("results_macros.tex", "leaderboard_macros.tex", "test_macros.tex"):
        p = PAPER / f
        if p.exists():
            for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", p.read_text(encoding="utf-8")):
                mac[m.group(1)] = m.group(2)
    art = "final_leaderboard_2026-12-22.json; paper/test_macros.tex"
    if snap is None or "TestMainPct" not in mac:
        claim("Final test results: saved leaderboard and test macros present", art, "missing", None if snap is None else False)
        return

    def ordinal(n):
        return f"{n}th" if 10 <= n % 100 <= 20 else f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")

    def pct(x):
        return f"{100 * x:.1f}"

    base, pairs = float(snap["baseline"]), int(snap["hidden_test_pairs"])
    lo, hi, sel = float(mac["NestedLOneBal"]), float(mac["NestedLOneRTwoBal"]), float(mac["LOneBal"])
    seen, printed_ok, above_ok, best_ok, top_ok, range_ok, count_ok = [], True, True, True, True, True, True
    for name, key, run in (("Main", "main", int(mac["LBMainRun"])), ("Small", "small", int(mac["LBSmallRun"]))):
        rows = snap["tracks"][key]  # [rank, Codabench submission id, OpenReview number, score, best-of-user flag]
        ours = [r for r in rows if r[1] == run]
        if len(ours) != 1 or ours[0][2] != 45:
            claim(f"Final test results: our {name} run is listed once", art, f"run {run}: {len(ours)} rows", False)
            return
        s = ours[0][3]
        allsc = [r[3] for r in rows]
        bestsc = [r[3] for r in rows if r[4] == 1]
        rank = 1 + sum(1 for v in allsc if v > s)
        rank_b = 1 + sum(1 for v in bestsc if v > s)
        med, med_b, top = statistics.median(allsc), statistics.median(bestsc), max(allsc)
        seen.append(f"{name}: {pct(s)}, rank {rank} of {len(allsc)} (best-only {rank_b} of {len(bestsc)}), medians {pct(med)}/{pct(med_b)}, "
                    f"best {pct(top)}, gap {pct(top - s)}")
        P = "Test" + name
        printed_ok &= (pct(s) == mac[P + "Pct"] and str(rank) == mac[P + "Rank"] == str(ours[0][0]) and ordinal(rank) == mac[P + "RankOrd"]
                       and str(len(allsc)) == mac[P + "N"] and pct(med) == mac[P + "Median"] and allsc.count(s) == 1)
        best_ok &= (ours[0][4] == 1 and ordinal(rank_b) == mac[P + "RankBestOrd"] and str(len(bestsc)) == mac[P + "NBest"]
                    and pct(med_b) == mac[P + "MedianBest"])
        above_ok &= s > base and s > med and s > med_b
        top_ok &= (pct(top) == mac[P + "Top"] and pct(top - s) == mac[P + "GapTop"]
                   and abs(float(mac[P + "GapTop"]) - (float(mac[P + "Top"]) - float(mac[P + "Pct"]))) < 0.05)
        range_ok &= lo <= float(pct(s)) <= hi < sel
        count_ok &= abs(round(s * pairs) / pairs - s) > 1e-4
    claim("Sec. 4.3 / Table 3 (final test results): the printed test scores, ranks among all listed submissions, numbers of listed submissions and medians equal the saved leaderboard; no tie at our score",
          art, "; ".join(seen), printed_ok)
    claim("Sec. 4.3: counting only each participant's best submission, the printed ranks, counts and medians equal the saved leaderboard (our rows are flagged as our best)",
          art, "; ".join(seen), best_ok)
    claim("Sec. 4.3 / Sec. 5: both test scores are above the leaderboard's baseline and above the median, among all listed submissions and among each participant's best",
          art, f"baseline {pct(base)} (printed {mac['TestBaselinePct']}); " + "; ".join(seen), above_ok and pct(base) == mac["TestBaselinePct"])
    claim("Sec. 4.3 / Sec. 5: the printed best listed scores and the points by which they exceed ours equal the saved leaderboard and the printed scores",
          art, "; ".join(seen), top_ok)
    claim("Sec. 4.3 / Sec. 5 / Limitations: both test scores lie between the two nested estimates of the text model and below its selected score",
          art + "; paper/results_macros.tex", f"nested {lo}-{hi}, selected {sel}; " + "; ".join(seen), range_ok)
    claim("Sec. 4.3 / Limitations: neither listed test score is a whole number of cases out of the organisers' stated number of test pairs, so no count and no interval is given",
          art, f"stated pairs {pairs} (printed {mac['TestNPairs']})", count_ok and str(pairs) == mac["TestNPairs"])


def main() -> None:
    ds, base, an, sel = j("data/data_summary.json"), j("cv_baselines.json"), j("analysis.json"), j("final_selection.json")
    ve, nz, nested = j("val_sample_eval.json"), j("noise_robustness.json"), j("cv_nested_selection.json")
    lev, let, letn, bi = j("local_eval_val_sample.json"), j("local_eval_train_cases.json"), j("local_eval_train_cases_noenc.json"), j("bundle_info.json")
    cv_all = j("cv_all.json") or {}
    rows: list[tuple[str, str, str, bool]] = []

    def claim(text, artifact, value, ok):
        rows.append((text, artifact, value, None if ok is None else bool(ok)))  # None: input not in this checkout

    # --- data
    tv = ds["train_variance"]
    claim("Problem mean explains far more max_drop variance than configuration mean",
          "data/data_summary.json: train_variance", f"problem {tv['frac_explained_by_problem_mean']:.3f} vs config {tv['frac_explained_by_config_mean']:.3f}",
          tv["frac_explained_by_problem_mean"] > 5 * tv["frac_explained_by_config_mean"])
    claim("Training labels are ~74% robust (prevalence shift vs balanced val/test)", "data/data_summary.json: train.prevalence_robust",
          f"{ds['train']['prevalence_robust']:.3f}", 0.70 < ds["train"]["prevalence_robust"] < 0.78)
    wf = ds["within_family_pairs"]
    claim("Within-family numeric variants are not much closer in mean drop than random pairs",
          "data/data_summary.json: within_family_pairs", f"within {wf['mean_abs_diff']:.3f} vs random {wf['random_pair_mean_abs_diff']:.3f} (n={wf['n_pairs']})",
          wf["mean_abs_diff"] > 0.75 * wf["random_pair_mean_abs_diff"])
    # --- baselines / oracle
    od, at = base["oracle_other_configs_drop"], base["always_true"]
    claim("Oracle from other configurations' drops beats the majority class in accuracy (CI lower bound above majority point estimate)",
          "cv_baselines.json: oracle_other_configs_drop vs always_true", f"oracle {od['accuracy']:.3f} CI {od['accuracy_ci']} vs always {at['accuracy']:.3f}",
          od["accuracy_ci"][0] > at["accuracy"])
    # --- levels
    b = an["best"]
    l1, l2, ha = b["L1"], b["L2_hidden_only"], b["hidden_any"]
    l1_legacy = b.get("L1_legacy", l1)
    claim("Best hidden-state spec has higher OOF balanced accuracy than the 2026-10-21 Level 1 incumbent (best of the legacy text specs)",
          "analysis.json: best.L2_hidden_only vs best.L1_legacy", f"L2 {l2['balanced_accuracy']:.3f} vs L1 incumbent {l1_legacy['balanced_accuracy']:.3f}",
          l2["balanced_accuracy"] > l1_legacy["balanced_accuracy"])
    claim("The shipped 2026-10-22 Level 1 candidate has higher OOF balanced accuracy than the best hidden-state spec",
          "analysis.json: best.L1 vs best.L2_hidden_only", f"L1 {l1['balanced_accuracy']:.3f} vs L2 {l2['balanced_accuracy']:.3f}",
          l1["balanced_accuracy"] > l2["balanced_accuracy"])
    p = an["paired"]["hidden_any_minus_L1"]
    claim("Paired hidden-vs-L1 accuracy difference CI includes zero and McNemar p > 0.05 (difference NOT significant)",
          "analysis.json: paired.hidden_any_minus_L1", f"delta {p['delta_accuracy']:+.3f} CI {p['delta_accuracy_ci']} p={p['mcnemar_exact_p']:.3f}",
          p["delta_accuracy_ci"][0] <= 0 <= p["delta_accuracy_ci"][1] and p["mcnemar_exact_p"] > 0.05)
    p1 = an["paired"]["L1_minus_always_true"]
    claim("Level 1 does not beat always-robust in accuracy on the 74%-robust training folds (CI includes zero)",
          "analysis.json: paired.L1_minus_always_true", f"delta {p1['delta_accuracy']:+.3f} CI {p1['delta_accuracy_ci']}",
          p1["delta_accuracy_ci"][0] <= 0 <= p1["delta_accuracy_ci"][1])
    claim("Level 1 balanced accuracy CI lower bound is at/above chance (0.5)", "analysis.json: best.L1.balanced_accuracy_ci",
          f"{l1['balanced_accuracy']:.3f} CI {l1['balanced_accuracy_ci']}", l1["balanced_accuracy_ci"][0] >= 0.49)
    pha = an["paired"]["hidden_any_minus_always_true"]
    claim("Best hidden-state spec improves balanced accuracy over always-robust with CI excluding zero",
          "analysis.json: paired.hidden_any_minus_always_true.delta_balanced_accuracy_ci", f"{pha['delta_balanced_accuracy']:+.3f} CI {pha['delta_balanced_accuracy_ci']}",
          pha["delta_balanced_accuracy_ci"][0] > 0)
    # --- sweep / winner's curse
    ls = an["layer_sweep_summary"]
    mean_bals = {k: v["mean_bal"] for k, v in ls.items()}
    claim("Mean-over-layers balanced accuracy is well below the best layer (selection effect)", "analysis.json: layer_sweep_summary",
          f"best {l2['balanced_accuracy']:.3f} vs per-series means {json.dumps({k: round(v, 3) for k, v in mean_bals.items()})}",
          all(l2["balanced_accuracy"] - v > 0.08 for v in mean_bals.values()))
    if nested:
        claim("Nested-selection estimate of the hidden-state procedure is lower than the best single OOF spec",
              "cv_nested_selection.json: balanced_accuracy", f"nested {nested['balanced_accuracy']:.3f} CI {nested['balanced_accuracy_ci']} vs best-of-sweep {l2['balanced_accuracy']:.3f}",
              nested["balanced_accuracy"] < l2["balanced_accuracy"])
        claim("Shipping decision follows the rule: L2 first iff nested L2 bal > L1 OOF bal", "final_selection.json: ship_l2_first",
              f"nested {nested['balanced_accuracy']:.3f} vs L1 {l1['balanced_accuracy']:.3f} -> ship_l2_first={sel['ship_l2_first']}",
              sel["ship_l2_first"] == (nested["balanced_accuracy"] > l1["balanced_accuracy"]))
    # --- ablations
    def g(k):
        return cv_all.get(k)
    a, b2 = g("L1_hand_train"), g("L1_hand_train_nointercepts")
    if a and b2:
        claim("Per-configuration intercepts have no consistent effect for hand features (|delta bal| < 0.08, within CI width)",
              "cv_all.json: L1_hand_train vs L1_hand_train_nointercepts", f"{a['balanced_accuracy']:.3f} vs {b2['balanced_accuracy']:.3f}",
              abs(a["balanced_accuracy"] - b2["balanced_accuracy"]) < 0.08)
    hn = [k for k in cv_all if k.endswith("_nointercepts") and k.startswith("L2_")]
    if hn:
        k = hn[0]
        ref = k.replace("_nointercepts", "")
        if ref in cv_all:
            claim("Per-configuration intercepts have no consistent effect for the hidden-state probe (|delta bal| < 0.08, within CI width)",
                  f"cv_all.json: {ref} vs {k}", f"{cv_all[ref]['balanced_accuracy']:.3f} vs {cv_all[k]['balanced_accuracy']:.3f}",
                  abs(cv_all[ref]["balanced_accuracy"] - cv_all[k]["balanced_accuracy"]) < 0.08)
    l2art = j("unshipped_artifacts/level2.json") or j("../../submission/bundle/artifacts/level2.json")
    if l2art:
        mx = max(abs(v) for v in l2art["group_offsets"].values())
        claim("Fitted hidden-state probe offsets are negligible (max |offset| < 0.005)", "unshipped_artifacts/level2.json: group_offsets", f"max |offset| = {mx:.4f}", mx < 0.005)
    nd = an.get("nested_diagnosis")
    if nd:
        claim("Nested merge is consistent with the single-spec OOF where the same probe was chosen (score corr > 0.6, agreement > 0.85)",
              "analysis.json: nested_diagnosis", f"corr {nd['score_corr_same']:.3f}, agreement {nd['decision_agreement_same']:.3f} on {nd['folds_same_choice']} folds",
              nd["score_corr_same"] > 0.6 and nd["decision_agreement_same"] > 0.85)
        claim("On folds where the inner selection chose a different probe, the inner winner was worse than the best-of-sweep probe",
              "analysis.json: nested_diagnosis", f"nested {nd['acc_nested_other']:.3f} vs single {nd['acc_single_other']:.3f} on {nd['rows_other_choice']} rows",
              nd["acc_nested_other"] < nd["acc_single_other"])
        claim("All multi-row families receive a single label under the nested probe (all-or-nothing)", "analysis.json: nested_diagnosis",
              f"{nd['families_all_or_nothing']} of {nd['families_multi_row']}", nd["families_all_or_nothing"] == nd["families_multi_row"])
    if nested:
        claim("Nested-selection balanced accuracy is below Level 1 OOF balanced accuracy (basis for shipping Level 1 only)",
              "cv_nested_selection.json vs analysis.json: best.L1", f"{nested['balanced_accuracy']:.3f} vs {l1['balanced_accuracy']:.3f}",
              nested["balanced_accuracy"] < l1["balanced_accuracy"])
        claim("Nested-selection CI for balanced accuracy includes chance", "cv_nested_selection.json: balanced_accuracy_ci", f"{nested['balanced_accuracy_ci']}",
              nested["balanced_accuracy_ci"][0] <= 0.5 <= nested["balanced_accuracy_ci"][1])
    a, b3 = g("L1_hand_train"), g("L1_hand_train+sf+math")
    if a and b3:
        claim("Adding MATH rows hurts hand-feature AUROC", "cv_all.json: L1_hand_train vs L1_hand_train+sf+math",
              f"{a['auroc']:.3f} vs {b3['auroc']:.3f}", b3["auroc"] < a["auroc"] - 0.1)
    wb = b.get("L3_wb_only")
    if wb:
        claim("Logit statistics alone (Level 3) do not beat Level 1 balanced accuracy", "analysis.json: best.L3_wb_only vs best.L1",
              f"{wb['balanced_accuracy']:.3f} vs {l1['balanced_accuracy']:.3f}", wb["balanced_accuracy"] <= l1["balanced_accuracy"])
    # --- noise, val, local eval, bundle
    if nz and "level2" in nz and "0.05" in nz["level2"]:
        claim("Hidden-state probe decisions are stable under 5% multiplicative feature noise (flip rate < 2%)",
              "noise_robustness.json: level2.0.05", f"{nz['level2']['0.05']['flip_rate_mean']:.4f}", nz["level2"]["0.05"]["flip_rate_mean"] < 0.02)
    if ve:
        for lvl in ("level1", "level2"):
            if lvl in ve:
                v = ve[lvl]
                accs = {k: v[k]["accuracy"] for k in ("leaky", "clean", "oof") if k in v}
                claim(f"{lvl}: no val-sample variant (leaky / clean / leave-one-val-family-out) beats always-non-robust (62.5%)", f"val_sample_eval.json: {lvl}",
                      json.dumps({k: round(a, 3) for k, a in accs.items()}), all(a <= ve["val_prior_always_false"] + 1e-9 for a in accs.values()))
        claim("Always-non-robust beats always-robust on the val-sample (prevalence 37.5% robust)", "val_sample_eval.json: val_prior_*",
              f"{ve['val_prior_always_false']:.3f} vs {ve['val_prior_always_true']:.3f}", ve["val_prior_always_false"] > ve["val_prior_always_true"])
    for name, le in (("val_sample", lev), ("train_cases", let), ("train_cases_noenc", letn)):
        if le:
            claim(f"Local eval {name}: coverage 1.0, 0 invalid, deterministic", f"local_eval_{name}.json",
                  f"{le['scores']} deterministic={le['deterministic']}", le["scores"]["coverage"] == 1.0 and le["scores"]["invalid_predictions"] == 0 and le["deterministic"])
    claim("Shipped chain is Level 1 + prior only (manifest)", "final_selection.json: chain", f"{sel['chain']}", sel["chain"] == ["artifacts/level1.json"] and not sel["ship_l2_first"])
    if let and letn and sel["ship_l2_first"]:
        claim("Encoder path used level 2 on train_cases; no-encoder run fell back to level 1", "local_eval_train_cases*.json: levels_used",
              f"{let['levels_used']} / {letn['levels_used']}", let["levels_used"] == [2] and letn["levels_used"] == [1])
    # --- 2026-10-22 iteration
    nl = an.get("nested_l1_r2") or an.get("nested_l1")          # the round-2 paragraph (75-candidate pool)
    if nl and "pool_best_balanced_accuracy" in nl:
        claim("Nested Level-1 selection estimate is at or below the best single pool candidate's OOF balanced accuracy (optimism >= 0)",
              "cv_nested_level1_r2.json: balanced_accuracy vs pool_best_balanced_accuracy",
              f"nested {nl['balanced_accuracy']:.3f} CI {nl['balanced_accuracy_ci']} vs pool best {nl['pool_best_balanced_accuracy']:.3f}",
              nl["balanced_accuracy"] <= nl["pool_best_balanced_accuracy"] + 1e-9)
        nested_l2 = nested["balanced_accuracy"] if nested else 0.5
        claim("Nested Level-1 point estimate is above chance and above the hidden-state nested estimate, while its CI reaches chance (as stated in the text)",
              "cv_nested_level1_r2.json: balanced_accuracy, balanced_accuracy_ci vs cv_nested_selection.json",
              f"L1 nested {nl['balanced_accuracy']:.3f} CI {nl['balanced_accuracy_ci']} vs hidden nested {nested_l2:.3f}",
              nl["balanced_accuracy"] > 0.5 and nl["balanced_accuracy"] > nested_l2 and nl["balanced_accuracy_ci"][0] <= 0.5)
        claim("Nested Level-1 optimism (best single minus nested) is between 5 and 25 points ('a real winner's curse, far from the hidden-state collapse')",
              "cv_nested_level1_r2.json: optimism_best_minus_nested", f"{nl['optimism_best_minus_nested']:+.3f} (hidden: {l2['balanced_accuracy'] - nested_l2:+.3f})",
              0.05 <= nl["optimism_best_minus_nested"] <= 0.25 and nl["optimism_best_minus_nested"] < (l2["balanced_accuracy"] - nested_l2))
        claim("Inner selection (75-pool) concentrates on C=30 in at least 24 of 27 folds", "cv_nested_level1_r2.json: chosen_c_counts",
              json.dumps(nl.get("chosen_c_counts")), nl.get("chosen_c_counts", {}).get("30.0", 0) >= 24)
    for ls1 in (an.get("l1_selection_r2"), an.get("l1_selection")):
        if not (ls1 and ls1.get("pool_winner")):
            continue
        ok = (ls1["delta_bal"] >= -1e-9 and ls1["delta_val_acc"] >= -1e-9 and (ls1["delta_bal"] > 1e-9 or ls1["delta_val_acc"] > 1e-9))
        claim(f"Level-1 selection of round {ls1.get('round', 2)} follows the pre-stated rule (pool winner iff not worse on train LOFO bal. acc. and val-sample OOF acc., better on one; pool of {ls1.get('n_pool')})",
              "analysis.json: l1_selection" + ("" if ls1.get("round") == 3 else "_r2"),
              f"delta_bal {ls1['delta_bal']:+.3f}, delta_val_acc {ls1['delta_val_acc']:+.3f} -> shipped={ls1['shipped']}",
              (ls1["shipped"] == ls1["pool_winner"]) == ok)
    lv = an.get("label_variants", {})
    if "max" in lv and "core" in lv:
        claim("Core-type labels for the frontier rows raise train LOFO balanced accuracy over all-type labels (point estimate)",
              "analysis.json: label_variants", f"core {lv['core']['balanced_accuracy']:.3f} vs max {lv['max']['balanced_accuracy']:.3f}",
              lv["core"]["balanced_accuracy"] > lv["max"]["balanced_accuracy"])
        if lv["max"].get("val_oof") and lv["core"].get("val_oof"):
            claim("No label variant lifts val-sample OOF accuracy above the always-non-robust baseline (62.5%)",
                  "analysis.json: label_variants.*.val_oof.accuracy",
                  json.dumps({k: round(v["val_oof"]["accuracy"], 3) for k, v in lv.items() if v.get("val_oof")}),
                  all(v["val_oof"]["accuracy"] <= 0.625 + 1e-9 for v in lv.values() if v.get("val_oof")))
    dr = an.get("decision_rules")
    if dr:
        ship = dr["rules"][dr["shipped_rule"]]
        sel_r = dr["rules"][dr["selected_rule"]]
        cands = [r for r in dr["rules"].values() if r["val_oof"]["accuracy"] >= ship["val_oof"]["accuracy"] - 1e-9]
        best_bal = max(r["train_oof"]["balanced_accuracy"] for r in cands)
        claim("Selected decision rule has the highest train-OOF balanced accuracy among rules not worse than the shipped rule on val-sample OOF accuracy",
              "decision_rules.json: selected_rule", f"{dr['selected_rule']}: train bal {sel_r['train_oof']['balanced_accuracy']:.3f} (best eligible {best_bal:.3f}), val acc {sel_r['val_oof']['accuracy']:.3f} vs shipped {ship['val_oof']['accuracy']:.3f}",
              abs(sel_r["train_oof"]["balanced_accuracy"] - best_bal) < 1e-9 and sel_r["val_oof"]["accuracy"] >= ship["val_oof"]["accuracy"] - 1e-9)
        rk = dr["rules"].get("rank_50")
        if rk:
            claim("Pure rank rule (50% robust per batch) predicts exactly half of each training batch robust (within rounding)",
                  "decision_rules.json: rules.rank_50.train_oof.frac_pred_robust", f"{rk['train_oof']['frac_pred_robust']:.3f}",
                  abs(rk["train_oof"]["frac_pred_robust"] - 0.5) < 0.05)
        claim("Bundle artifact carries the selected decision rule (final_selection.decision_rule == decision_rules.selected_rule)",
              "final_selection.json vs decision_rules.json", f"{sel.get('decision_rule')} vs {dr['selected_rule']}",
              sel.get("decision_rule") == dr["selected_rule"])
    if ve and "oof" in (ve.get("level1") or {}):
        vo = ve["level1"]["oof"]
        claim("Shipped Level 1 is at chance on the val-sample under leave-one-val-family-out (AUROC CI includes 0.5 or accuracy <= always-non-robust)",
              "val_sample_eval.json: level1.oof", f"acc {vo['accuracy']:.3f} CI {vo['accuracy_ci']}, auroc {vo['auroc']:.3f} CI {vo['auroc_ci']}",
              (vo["auroc_ci"][0] <= 0.5 <= vo["auroc_ci"][1]) or vo["accuracy"] <= 0.625 + 1e-9)
    # --- round 3 (2026-10-23)
    r3, tp = j("round3/decision.json"), j("round3/transfer_probe.json")
    n3, n2 = j("cv_nested_level1.json"), j("cv_nested_level1_r2.json")
    if r3:
        A = r3["A_ship_rule"]
        claim("Round 3: the 120-pool winner ties the incumbent on both pre-registered checks, so the incumbent is kept and the bundle is not rebuilt",
              "round3/decision.json: A_ship_rule",
              f"{A['pool_winner']} vs {A['incumbent']}: d_bal {A['delta_train_bal']:+.3f}, d_val {A['delta_val_acc']:+.3f}, checks {A['checks']}, changed={A['changed']}",
              A["checks"]["train_lofo_bal_not_worse"] and A["checks"]["val_oof_acc_not_worse"] and not A["checks"]["strictly_better_on_at_least_one"]
              and not A["changed"] and not r3["bundle"]["rebuilt"])
        tr, va = A["pool_winner_vs_incumbent_train"], A["pool_winner_vs_incumbent_val"]
        claim("Round 3: the pool winner takes the same decision as the incumbent on every training and val-sample row; it tops the pool only by the AUROC tie-break (paired AUROC CI includes 0)",
              "round3/decision.json: pool_winner_vs_incumbent_*",
              f"differ train {tr['n_decisions_differ']}/{tr['n_rows']}, val {va['n_decisions_differ']}/{va['n_rows']}; dAUROC {tr['paired_auroc']['delta_auroc']:+.3f} CI {tr['paired_auroc']['delta_auroc_ci']}",
              tr["n_decisions_differ"] == 0 and va["n_decisions_differ"] == 0 and A["delta_train_auroc"] > 0
              and tr["paired_auroc"]["delta_auroc_ci"][0] <= 0 <= tr["paired_auroc"]["delta_auroc_ci"][1])
        pn = r3["A_nested"]["paired_r3_minus_r2"]
        claim("Round 3: the nested estimate of the 120-pool procedure is below the 75-pool estimate, and the paired difference is not significant (CI includes 0, McNemar p > 0.05)",
              "round3/decision.json: A_nested",
              f"r3 {n3['balanced_accuracy']:.3f} vs r2 {n2['balanced_accuracy']:.3f}; d_bal {pn['delta_balanced_accuracy']:+.3f} CI {pn['delta_balanced_accuracy_ci']}, p {pn['mcnemar_exact_p']:.3f}",
              n3["balanced_accuracy"] < n2["balanced_accuracy"] and pn["delta_balanced_accuracy_ci"][0] <= 0 <= pn["delta_balanced_accuracy_ci"][1] and pn["mcnemar_exact_p"] > 0.05)
        claim("Round 3: both nested Level-1 estimates have CIs reaching chance (lower bound <= 50%)", "cv_nested_level1.json, cv_nested_level1_r2.json",
              f"r3 CI {n3['balanced_accuracy_ci']}, r2 CI {n2['balanced_accuracy_ci']}", n3["balanced_accuracy_ci"][0] <= 0.5 and n2["balanced_accuracy_ci"][0] <= 0.5)
        rc = n3.get("reproduction_check") or {}
        claim("Round 3: reused inner tables reproduce exactly when recomputed (two candidates, first fold)", "cv_nested_level1.json: reproduction_check",
              json.dumps({k: v["max_abs_diff"] for k, v in rc.items()}), len(rc) == 2 and all(v["max_abs_diff"] == 0 for v in rc.values()))
        claim("Round 3: held-out predictions of the nested procedure change in only a few families although the inner pick changes in many folds",
              "round3/decision.json: A_nested; cv_nested_level1.json",
              f"families changed {r3['A_nested']['n_families_prediction_changed']}, rows {r3['A_nested']['n_rows_decisions_differ']}; folds with a changed pick {n3.get('chosen_changed_vs_r2_folds')}, length pick {n3.get('chosen_len_block_folds')}",
              r3["A_nested"]["n_families_prediction_changed"] <= 3 and n3.get("chosen_changed_vs_r2_folds", 0) >= 10)
        lo, lvi = A["best_length_only"], A["best_length_only_vs_incumbent"]
        claim("Round 3: the best length-only candidate is not better than the incumbent on the training folds (paired CI includes 0) and only equals always-non-robust on the val-sample (no candidate exceeds it)",
              "round3/decision.json: best_length_only(_vs_incumbent)",
              f"bal {lo['balanced_accuracy']:.3f} vs {A['incumbent_cv']['balanced_accuracy']:.3f}, d {lvi['delta_balanced_accuracy']:+.3f} CI {lvi['delta_balanced_accuracy_ci']}; val acc {lo['val_oof']['accuracy']:.3f}",
              lo["balanced_accuracy"] < A["incumbent_cv"]["balanced_accuracy"] and lvi["delta_balanced_accuracy_ci"][0] <= 0 <= lvi["delta_balanced_accuracy_ci"][1]
              and abs(lo["val_oof"]["accuracy"] - 0.625) < 1e-9 and A["pool_summary"]["n_val_acc_above_always_false"] == 0)
        top_val = [r for r in an["pool"]["table"] if r["val_acc"] is not None and r["val_acc"] >= 0.625 - 1e-9]
        claim("Round 3: only length-only candidates reach the always-non-robust accuracy (62.5%) on the val-sample",
              "analysis.json: pool.table", json.dumps(sorted({r["features"] for r in top_val})) + f" ({len(top_val)} candidates)",
              len(top_val) > 0 and all(r["features"] == "len" for r in top_val))
        td = A["true_tokens_vs_proxy"]
        claim("Round 3: the true token count adds nothing at the top of the pool (same best balanced accuracy; mean change < 1 point)",
              "analysis.json: length_diag", f"best tok {td['best_bal_tok']:.3f} vs proxy {td['best_bal_proxy']:.3f}; mean d {td['mean_delta_bal_tok_minus_proxy']:+.4f}",
              abs(td["best_bal_tok"] - td["best_bal_proxy"]) < 1e-9 and abs(td["mean_delta_bal_tok_minus_proxy"]) < 0.01)
        lp = r3["A_length_proxy_check"]["deepseek"]
        claim("Round 3: the model-free piece count tracks the DeepSeek prompt-token count (Pearson on log scale > 0.98)", "round3/decision.json: A_length_proxy_check",
              f"pearson_log {lp['pearson_log']:.4f}, raw {lp['pearson_raw']:.4f}, n {lp['n']}", lp["pearson_log"] > 0.98)
        claim("Round 3: decision-rule comparison re-run on the shipped candidate reproduces the round-2 file exactly", "round3/decision_rules_r3.json vs decision_rules.json",
              f"identical={r3['A_decision_rule']['identical_to_round2_file']}, selected {r3['A_decision_rule']['selected_rule']}", r3["A_decision_rule"]["identical_to_round2_file"])
        le3 = r3.get("local_eval", {})
        claim("Round 3: local evaluation on the unzipped archives reproduces the round-2 predictions; coverage 1.0, 0 invalid, deterministic; imports allowed; sha unchanged",
              "round3/decision.json: local_eval, bundle",
              json.dumps({k: [v["scores"]["accuracy"], v["predictions_identical_to_round2"]] for k, v in le3.items()}) + f"; sha {r3['bundle']['aimo_main_sha256'][:12]}",
              bool(le3) and all(v["predictions_identical_to_round2"] and v["scores"]["coverage"] == 1.0 and v["scores"]["invalid_predictions"] == 0 for v in le3.values())
              and all(le3[t]["deterministic"] for t in ("r3_val_sample", "r3_train_cases"))
              and all(v["allowed"] and v["bundle_dir_identical"] for v in r3["bundle"]["import_check"].values())
              and (not bi or bi["main_zip"]["sha256"] == r3["bundle"]["aimo_main_sha256"]))
    if tp:
        g, ds, qw = tp["gate"], tp["encoders"]["deepseek"], tp["encoders"]["qwen35"]
        lt, lpx = tp["baselines"]["length_tokens"], tp["baselines"]["length_proxy"]
        l1t = next(v for k, v in tp["baselines"].items() if k.startswith("level1_"))
        claim("Transfer gate fails on criterion (i) only: probe AUROC below Level 1's; (ii) and (iii) hold",
              "round3/transfer_probe.json: gate", json.dumps(g["values"]),
              (not g["pass"]) and (not g["i_probe_auroc_gt_level1"]) and g["ii_probe_auroc_gt_length_ci_excludes_zero"] and g["iii_val_acc_not_below_level1"])
        claim("Qwen3.5-4B as shared encoder also stays below Level 1 on the competition rows", "round3/transfer_probe.json: encoders.qwen35.T1_rows",
              f"{qw['T1_rows']['auroc']:.3f} vs {l1t['T1_rows']['auroc']:.3f}", qw["T1_rows"]["auroc"] < l1t["T1_rows"]["auroc"])
        claim("Length relation reverses: MATH-trained length baseline > 0.5 on MATH, < 0.5 on the competition rows (point estimates); upper CI end above 0.5 (stated as 'reaching chance only at its upper end')",
              "round3/transfer_probe.json: baselines.length_tokens / length_proxy",
              f"MATH {lt['math_lopo_auroc']:.3f}; T1 {lt['T1_rows']['auroc']:.3f} CI {lt['T1_rows']['auroc_ci']}; proxy T1 {lpx['T1_rows']['auroc']:.3f}",
              lt["math_lopo_auroc"] > 0.5 and lt["T1_rows"]["auroc"] < 0.5 and lpx["T1_rows"]["auroc"] < 0.5 and lt["T1_rows"]["auroc_ci"][0] < 0.5 < lt["T1_rows"]["auroc_ci"][1])
        claim("Most of the probe-minus-length AUROC margin comes from the length baseline being below chance (0.5 - length > probe - 0.5)",
              "round3/transfer_probe.json: encoders.deepseek.T1_rows, baselines.length_tokens.T1_rows",
              f"probe {ds['T1_rows']['auroc']:.3f}, length {lt['T1_rows']['auroc']:.3f}",
              (0.5 - lt["T1_rows"]["auroc"]) > (ds["T1_rows"]["auroc"] - 0.5) > 0)
        claim("The probe's correlation with log prompt length is lower on AIMO-style problems than over all public problems", "round3/transfer_probe.json: spearman_probe_vs_log_tokens_*",
              f"all {ds['spearman_probe_vs_log_tokens_all178']:.3f} vs aimo {ds['spearman_probe_vs_log_tokens_aimo']:.3f}",
              ds["spearman_probe_vs_log_tokens_aimo"] < ds["spearman_probe_vs_log_tokens_all178"])
    mac = R.parent / "mac_features"
    mcv = load_json(mac / "cv_results.json") if (mac / "cv_results.json").exists() else None
    mcv6 = load_json(mac / "cv_results_0601.json") if (mac / "cv_results_0601.json").exists() else None
    if mcv:
        gm = mcv["models"]["deepseek-ai_DeepSeek-R1-0528-Qwen3-8B"]["generation_math"]
        claim("Organisers' 14 generation features are at chance on DeepSeek MATH (LR and RF AUROC CIs include 0.5)", "mac_features/cv_results.json: generation_math.lr_org14 / rf_org14",
              f"LR {gm['lr_org14']['auroc']} CI {gm['lr_org14']['auroc_ci']}; RF {gm['rf_org14']['auroc']} CI {gm['rf_org14']['auroc_ci']}",
              gm["lr_org14"]["auroc_ci"][0] <= 0.5 <= gm["lr_org14"]["auroc_ci"][1] and gm["rf_org14"]["auroc_ci"][0] <= 0.5 <= gm["rf_org14"]["auroc_ci"][1])
        oa = mcv["organizers_artifact"]["math"]
        claim("Organisers' shipped DeepSeek artifact is below chance on our MPS features (balanced accuracy < 0.5) and over-predicts robust", "mac_features/cv_results.json: organizers_artifact.math",
              f"bal {oa['bal_acc']} CI {oa['bal_acc_ci']}, frac robust {oa['frac_predicted_robust']} (true {gm['lr_org14']['n_pos'] / gm['lr_org14']['n']:.3f})",
              oa["bal_acc"] < 0.5 and oa["frac_predicted_robust"] > gm["lr_org14"]["n_pos"] / gm["lr_org14"]["n"])
        c6 = (mcv6 or {}).get("models", {}).get("deepseek-ai_DeepSeek-R1-0528-Qwen3-8B", {}).get("generation_math", {}).get("lr_cheap")
        claim("Cheap trace statistics (6 without / 7 with prompt length) do not beat prompt length alone on DeepSeek MATH (point estimates)", "mac_features/cv_results*.json: lr_cheap vs lr_prompt_only",
              f"cheap6 {c6['auroc'] if c6 else None} (n_feat {c6.get('n_features') if c6 else None}), cheap7 {gm['lr_cheap']['auroc']} (n_feat {gm['lr_cheap'].get('n_features')}), prompt only {gm['lr_prompt_only']['auroc']}",
              c6 is not None and c6["auroc"] < gm["lr_prompt_only"]["auroc"] and gm["lr_cheap"]["auroc"] < gm["lr_prompt_only"]["auroc"]
              and c6.get("n_features") == 6 and gm["lr_cheap"].get("n_features") == 7)
        if r3:
            pm = r3["C_mac_generation"]["per_model"]
            claim("Reasoning models hit the generation cap on (almost) all AIMO problems (>= 90% for DeepSeek, Qwen3.5-4B, Skywork)", "round3/decision.json: C_mac_generation",
                  json.dumps({k: f"{v['aimo_hit_cap']}/{v['n_aimo']}" for k, v in pm.items()}),
                  all(pm[k]["aimo_hit_cap"] >= 0.9 * pm[k]["n_aimo"] for k in ("deepseek", "qwen35", "skywork")))
    if bi:
        claim("Bundle has no weights/data: main zip under 1 MB and imports restricted to stdlib+numpy+torch+transformers", "bundle_info.json",
              f"{bi['main_zip']['bytes']} bytes; imports {sorted(bi['top_level_imports'])}", bi["main_zip"]["bytes"] < 1_000_000)

    # --- round 4 (results/round4/): perturbation consistency under budget forcing (closed E1-only on 2026-10-25)
    r4, r4d, r4rt = j("round4/r4_eval.json"), j("round4/decision.json"), j("round4/runtime.json")
    mfd, sfd, r4ld = j("round4/math_family_drops.json"), j("round4/sf_family_drops.json"), j("round4/r4_e1_length_diag.json")
    if r4 and "E1_math_deepseek" in r4:
        e1 = r4["E1_math_deepseek"]
        a, pr = e1["arms"], e1["paired"]
        ld = e1.get("length_diagnostic_descriptive") or (r4ld or {}).get("length_diagnostic_descriptive")
        ld_src = "round4/r4_eval.json: E1.length_diagnostic_descriptive" if "length_diagnostic_descriptive" in e1 \
            else "round4/r4_e1_length_diag.json: length_diagnostic_descriptive"
        s1 = a["S1_c512_agree"]
        claim("Round 4 E1: agreement at b=512 is below chance on DeepSeek MATH, with the AUROC CI excluding 0.5 (reversed direction: consistent answers go with non-robust labels)",
              "round4/r4_eval.json: E1.arms.S1_c512_agree", f"AUROC {s1['auroc']:.3f} CI {s1['auroc_ci']}",
              s1["auroc"] < 0.5 and s1["auroc_ci"][1] < 0.5)
        claim("Round 4 E1: the fitted CONS score has no signal (AUROC CI includes 0.5) and is below both prompt length and the in-domain text model (point estimates)",
              "round4/r4_eval.json: E1.arms",
              f"CONS {a['CONS']['auroc']:.3f} CI {a['CONS']['auroc_ci']}, length {a['length']['auroc']:.3f}, text {a['text_in_domain']['auroc']:.3f}",
              a["CONS"]["auroc_ci"][0] < 0.5 < a["CONS"]["auroc_ci"][1]
              and a["CONS"]["auroc"] < a["length"]["auroc"] and a["CONS"]["auroc"] < a["text_in_domain"]["auroc"])
        claim("Round 4 E1: CONS is below prompt length in AUROC with the paired CI excluding zero", "round4/r4_eval.json: E1.paired.CONS_minus_length",
              f"dAUROC {pr['CONS_minus_length']['delta_auroc']:.3f} CI {pr['CONS_minus_length']['delta_auroc_ci']}",
              pr["CONS_minus_length"]["delta_auroc_ci"][1] < 0)
        claim("Round 4 E1: CONS minus the in-domain text model in AUROC is NOT significant (paired CI includes zero; stated as such)", "round4/r4_eval.json: E1.paired.CONS_minus_text",
              f"dAUROC {pr['CONS_minus_text']['delta_auroc']:.3f} CI {pr['CONS_minus_text']['delta_auroc_ci']}",
              pr["CONS_minus_text"]["delta_auroc_ci"][0] < 0 < pr["CONS_minus_text"]["delta_auroc_ci"][1])
        claim("Round 4 E1: CONS-0 has no significant signal (AUROC CI includes 0.5) and is below prompt length in AUROC with the paired CI excluding zero",
              "round4/r4_eval.json: E1.arms.CONS0, E1.paired.CONS0_minus_length",
              f"AUROC {a['CONS0']['auroc']:.3f} CI {a['CONS0']['auroc_ci']}; dAUROC vs length {pr['CONS0_minus_length']['delta_auroc']:.3f} CI {pr['CONS0_minus_length']['delta_auroc_ci']}",
              a["CONS0"]["auroc_ci"][0] < 0.5 < a["CONS0"]["auroc_ci"][1] and pr["CONS0_minus_length"]["delta_auroc_ci"][1] < 0)
        sfa = e1["single_feature_auroc_descriptive"]
        conf = ("c0_agree", "c128_agree", "c512_agree", "c512_maj_share", "c512_lp_orig", "c512_dlp")
        claim("Round 4 E1: every agreement / majority / log-probability / dlog p feature has single-feature AUROC below 0.5; the first-token entropy (higher = less confident) is above 0.5",
              "round4/r4_eval.json: E1.single_feature_auroc_descriptive", json.dumps({k: round(sfa[k], 3) for k in conf + ("c512_ent0_orig",)}),
              all(sfa[k] < 0.5 for k in conf) and sfa["c512_ent0_orig"] > 0.5)
        cm = pr["COMBINED_minus_text"]
        claim("Round 4 E1: COMBINED is below the text model alone in AUROC (paired CI excluding zero); its balanced-accuracy difference is not significant (CI includes zero, McNemar p > 0.05)",
              "round4/r4_eval.json: E1.paired.COMBINED_minus_text",
              f"dAUROC {cm['delta_auroc']:.3f} CI {cm['delta_auroc_ci']}; dBal {cm['delta_balanced_accuracy']:.3f} CI {cm['delta_balanced_accuracy_ci']}; p {cm['mcnemar_exact_p']:.2f}",
              cm["delta_auroc_ci"][1] < 0 and cm["delta_balanced_accuracy_ci"][0] < 0 < cm["delta_balanced_accuracy_ci"][1] and cm["mcnemar_exact_p"] > 0.05)
        if ld:
            claim("Round 4 E1: agreement and answer log-probability fall with problem length (negative Spearman)", ld_src,
                  f"agree {ld['spearman_c512_agree_loglen']:.2f}, lp {ld['spearman_c512_lp_orig_loglen']:.2f}",
                  ld["spearman_c512_agree_loglen"] < 0 and ld["spearman_c512_lp_orig_loglen"] < 0)
            tt = ld["tertiles_c512_agree"]
            claim("Round 4 E1: within length tertiles agreement is near chance (all tertile AUROCs within [0.40, 0.60]); the shortest tertile has at most 2 robust problems (stated as uninformative)",
                  ld_src + ".tertiles_c512_agree", json.dumps({k: [v["n"], v["n_robust"], round(v["auroc"], 3)] for k, v in tt.items()}),
                  len(tt) > 0 and all(0.40 <= v["auroc"] <= 0.60 for v in tt.values()) and tt["0"]["n_robust"] <= 2)
        if r4ld:
            claim("Round 4 E1: the laptop recomputation reproduces the Mac file (single-feature AUROCs from the raw records, arm AUROCs from oof_e1_math.csv; max |diff| < 1e-9)",
                  "round4/r4_e1_length_diag.json: check_*",
                  f"single-feature {r4ld['check_single_feature_auroc_vs_mac']['max_abs_diff']}, oof {r4ld['check_oof_auroc_vs_mac']['max_abs_diff']}",
                  r4ld["check_single_feature_auroc_vs_mac"]["max_abs_diff"] < 1e-9 and r4ld["check_oof_auroc_vs_mac"]["max_abs_diff"] < 1e-9)
    if mfd:
        bt = mfd["by_length_tertile"]
        small = max(bt[k]["mean_drop_by_family"][f] for k in bt for f in ("rename", "rephrase", "typos"))
        claim("MATH labels are driven by the domain family: most non-robust problems are non-robust only through domain; rename/rephrase/typos mean drops stay small in every length tertile",
              "round4/math_family_drops.json", f"domain-only {mfd['nonrobust_only_domain_ge_025']}/{mfd['n_nonrobust']}, max small-family mean drop {small:.3f}",
              mfd["nonrobust_only_domain_ge_025"] > 0.5 * mfd["n_nonrobust"] and small < 0.15)
    if sfd:
        claim("On the AIMO-style sample-full rows drops are spread across families (domain-only non-robust pairs are a minority)", "round4/sf_family_drops.json",
              f"domain-only {sfd['nonrobust_only_domain_ge_025']}/{sfd['n_core_nonrobust']}; ge0.25 {sfd['nonrobust_with_family_drop_ge_025']}",
              sfd["nonrobust_only_domain_ge_025"] < 0.5 * sfd["n_core_nonrobust"])
    if r4 is not None:
        claim("Round 4: r4_eval.json has an E2 block iff decision.json records E2 as evaluated (no E2 claim without E2 results)", "round4/r4_eval.json",
              f"E2 block present: {'E2_aimo_small' in r4}; decision e2_evaluated: {(r4d or {}).get('e2_evaluated')}",
              ("E2_aimo_small" in r4) == bool((r4d or {}).get("e2_evaluated")))
    e2 = (r4 or {}).get("E2_aimo_small")
    ph = j("round4/r4_e2_posthoc.json")
    if e2:
        a2, p2 = e2["arms"], e2["paired"]
        cm2 = p2["COMBINED_minus_text"]
        claim("Round 4 E2: COMBINED minus the shipped text model in balanced accuracy is negative with a paired CI including zero and McNemar p > 0.05 (not significant; the ship test fails)",
              "round4/r4_eval.json: E2.paired.COMBINED_minus_text",
              f"dBal {cm2['delta_balanced_accuracy']:.3f} CI {cm2['delta_balanced_accuracy_ci']}; dAUROC {cm2['delta_auroc']:.3f} CI {cm2['delta_auroc_ci']}; "
              f"discordant {cm2['mcnemar_a_right_b_wrong']}/{cm2['mcnemar_a_wrong_b_right']} p {cm2['mcnemar_exact_p']:.2f}; n {cm2['n']}",
              cm2["delta_balanced_accuracy"] < 0 and cm2["delta_balanced_accuracy_ci"][0] < 0 < cm2["delta_balanced_accuracy_ci"][1]
              and cm2["mcnemar_exact_p"] > 0.05)
        p80 = e2["rows80"]["paired"]
        claim("Round 4 E2, 80-row view (gpt-oss and the row without features on the text score in both arms): COMBINED minus text balanced accuracy CI includes zero",
              "round4/r4_eval.json: E2.rows80.paired", f"dBal {p80['delta_balanced_accuracy']:.3f} CI {p80['delta_balanced_accuracy_ci']}, n {p80['n']}",
              p80["delta_balanced_accuracy_ci"][0] < 0 < p80["delta_balanced_accuracy_ci"][1])
        s512, s128 = a2["S1_c512_agree"], a2["S1_c128_agree"]
        claim("Round 4 E2: agreement at b=512 and b=128 is below chance with AUROC CIs excluding 0.5 (the reversal recurs on the competition rows)",
              "round4/r4_eval.json: E2.arms.S1_c512_agree, S1_c128_agree",
              f"b512 {s512['auroc']:.3f} CI {s512['auroc_ci']}; b128 {s128['auroc']:.3f} CI {s128['auroc_ci']}",
              s512["auroc_ci"][1] < 0.5 and s128["auroc_ci"][1] < 0.5)
        claim("Round 4 E2: CONS has no significant signal (AUROC CI includes 0.5) and its balanced-accuracy difference to the text model is not significant (CI includes zero)",
              "round4/r4_eval.json: E2.arms.CONS, E2.paired.CONS_minus_text",
              f"AUROC {a2['CONS']['auroc']:.3f} CI {a2['CONS']['auroc_ci']}; dBal {p2['CONS_minus_text']['delta_balanced_accuracy']:.3f} CI {p2['CONS_minus_text']['delta_balanced_accuracy_ci']} p {p2['CONS_minus_text']['mcnemar_exact_p']:.2f}",
              a2["CONS"]["auroc_ci"][0] < 0.5 < a2["CONS"]["auroc_ci"][1]
              and p2["CONS_minus_text"]["delta_balanced_accuracy_ci"][0] < 0 < p2["CONS_minus_text"]["delta_balanced_accuracy_ci"][1])
        cmz = a2["CONS_MATH_zero_shot"]
        claim("Round 4 E2: CONS fitted on MATH ranks the competition rows above chance (point) with the CI lower bound at chance (|lo - 0.5| < 0.01), and is not better than the text model (dBal CI includes zero)",
              "round4/r4_eval.json: E2.arms.CONS_MATH_zero_shot, E2.paired.CONS_MATH_minus_text",
              f"AUROC {cmz['auroc']:.3f} CI {cmz['auroc_ci']}; dBal {p2['CONS_MATH_minus_text']['delta_balanced_accuracy']:.3f} CI {p2['CONS_MATH_minus_text']['delta_balanced_accuracy_ci']}",
              cmz["auroc"] > 0.5 and abs(cmz["auroc_ci"][0] - 0.5) < 0.01
              and p2["CONS_MATH_minus_text"]["delta_balanced_accuracy_ci"][0] < 0 < p2["CONS_MATH_minus_text"]["delta_balanced_accuracy_ci"][1])
        ld2 = e2["length_diagnostic_descriptive"]
        ld1 = (r4.get("E1_math_deepseek") or {}).get("length_diagnostic_descriptive") or (r4ld or {}).get("length_diagnostic_descriptive")
        tt2 = ld2["tertiles_c512_agree"]
        claim("Round 4 E2 (post hoc): unlike E1, agreement rises with log length (Spearman > 0 on E2, < 0 on E1); within the short and middle tertiles agreement AUROC stays below 0.5",
              "round4/r4_eval.json: E2/E1.length_diagnostic_descriptive",
              f"E2 sp {ld2['spearman_c512_agree_loglen']:.2f} vs E1 {ld1['spearman_c512_agree_loglen']:.2f}; E2 tertiles {json.dumps({k: [v['n'], v['n_robust'], round(v['auroc'], 3)] for k, v in tt2.items()})}; log-length AUROC {ld2['auroc_length_logchars']:.3f}",
              ld2["spearman_c512_agree_loglen"] > 0 > ld1["spearman_c512_agree_loglen"] and tt2["0"]["auroc"] < 0.5 and tt2["1"]["auroc"] < 0.5)
        sf2 = e2["single_feature_auroc_descriptive"]
        claim("Round 4 E2 (appendix): all agreement / majority-share / dlog p single-feature AUROCs are below 0.5; answer log-prob within [0.45, 0.55]; first-token entropy below 0.5",
              "round4/r4_eval.json: E2.single_feature_auroc_descriptive",
              json.dumps({k: round(sf2[k], 3) for k in ("c0_agree", "c128_agree", "c512_agree", "c512_maj_share", "c512_dlp", "c512_lp_orig", "c512_ent0_orig")}),
              all(sf2[k] < 0.5 for k in ("c0_agree", "c128_agree", "c512_agree", "c512_maj_share", "c512_dlp"))
              and 0.45 <= sf2["c512_lp_orig"] <= 0.55 and sf2["c512_ent0_orig"] < 0.5)
    if ph:
        claim("Round 4 E2 (post hoc): agreement AUROC is below 0.5 within every small model; agreement rises with the measured worst-case drop; the MATH-fitted CONS weights are all negative",
              "round4/r4_e2_posthoc.json",
              f"per model {json.dumps({k.split('/')[-1]: round(v['auroc_c512_agree'], 3) for k, v in ph['e2_per_model_c512_agree'].items()})}; "
              f"sp(agree, drop) {ph['e2_agree_vs_drop']['spearman_c512_agree_max_drop']:.2f}; mean agree robust {ph['e2_agree_vs_drop']['mean_c512_agree_robust']:.2f} vs non-robust {ph['e2_agree_vs_drop']['mean_c512_agree_nonrobust']:.2f}; "
              f"coef max {max(ph['cons_math_fit']['standardised_coef'].values()):.3f}",
              ph["e2_per_model_below_half"] == ph["e2_n_models"] == 4 and ph["e2_agree_vs_drop"]["spearman_c512_agree_max_drop"] > 0
              and ph["e2_agree_vs_drop"]["mean_c512_agree_robust"] < ph["e2_agree_vs_drop"]["mean_c512_agree_nonrobust"]
              and all(v < 0 for v in ph["cons_math_fit"]["standardised_coef"].values()))
    if r4d and r4d.get("mode") == "full":
        gen4 = r4d["e2_generation_final"]
        ol = gen4["allenai/Olmo-3-7B-Think"]
        claim("Round 4 E2 deviation: 42 of the 43 pre-registered rows evaluated; Olmo-3-7B-Think has 8 of 10 problems, 8 of 9 labelled rows; exactly one labelled row lacks features",
              "round4/decision.json: e2_generation_final, e2_missing_labelled_rows",
              f"evaluated {r4d['e2_rows_evaluated']} of {r4d['e2_prereg_rows']['labelled_rows']}; Olmo {ol['records']}/{ol['problems']} problems, {ol['labelled_rows_with_features']}/{ol['labelled_rows']} labelled; missing {r4d['e2_missing_labelled_rows']}",
              r4d["e2_rows_evaluated"] == r4d["e2_prereg_rows"]["labelled_rows"] - len(r4d["e2_missing_labelled_rows"])
              and len(r4d["e2_missing_labelled_rows"]) == 1 and e2 is not None and e2["n"] == r4d["e2_rows_evaluated"]
              and all(v["labelled_rows_with_features"] == v["labelled_rows"] for k, v in gen4.items() if k != "allenai/Olmo-3-7B-Think"))
        rc = r4d.get("E1_reproduction_check") or {}
        claim("Round 4: the full Mac evaluation (2026-10-26) reproduces every E1 field of r4_eval_e1.json (2026-10-23) except wall-clock seconds, and the laptop length diagnostic exactly",
              "round4/decision.json: E1_reproduction_check", json.dumps(rc),
              rc.get("identical_to_r4_eval_e1_excluding_seconds") is True and rc.get("length_diag_max_abs_diff_vs_laptop", 1.0) < 1e-12)
    if r4d:
        if r4d.get("e2_evaluated", True) and r4d.get("E2_paired_COMBINED_minus_text"):
            pc = r4d["E2_paired_COMBINED_minus_text"]
            claim("Round 4 ship decision follows the pre-registered rule (ship iff the paired balanced-accuracy CI of COMBINED - text excludes zero)",
                  "round4/decision.json", f"dBal {pc['delta_balanced_accuracy']:.3f} CI {pc['delta_balanced_accuracy_ci']}, ship {r4d['ship']}",
                  r4d["ship"] == (pc["delta_balanced_accuracy_ci"][0] > 0))
        else:
            claim("Round 4 ship decision follows the pre-registered rule: its operative branch needs E2, E2 was not evaluated, so nothing ships",
                  "round4/decision.json", f"mode {r4d.get('mode')}, e2_evaluated {r4d.get('e2_evaluated')}, branch_1_evaluable {r4d.get('branch_1_evaluable')}, ship {r4d['ship']}",
                  r4d["ship"] is False and r4d.get("e2_evaluated") is False and r4d.get("branch_1_evaluable") is False)
        if not r4d["ship"]:
            b = r4d["bundle"]
            claim("Round 4: both bundles unchanged (sha256 equal to bundle_info.json and to the round-3 record; main 1aeabd74..., small aa26a786...; not rebuilt)",
                  "round4/decision.json: bundle",
                  f"main {b['aimo_main_sha256'][:12]} vs {str(b.get('previous_main_sha256_in_bundle_info'))[:12]}; small {b['aimo_small_sha256'][:12]} vs {str(b.get('previous_small_sha256_in_bundle_info'))[:12]}",
                  b["unchanged_vs_bundle_info"] and b.get("unchanged_vs_round3", True) and not b["rebuilt"]
                  and b["aimo_main_sha256"].startswith("1aeabd74") and b["aimo_small_sha256"].startswith("aa26a786"))
    cts = {t: j(f"round4/contract_tests/local_eval_r4_{t}_contract.json") for t in ("mock", "nocuda")}
    if all(cts.values()):
        claim("Round 4 (unshipped stage): contract tests in a scratch bundle (mock and no-CUDA modes) give coverage 1.0 and 0 invalid predictions on the training cases",
              "round4/contract_tests/local_eval_r4_*_contract.json",
              json.dumps({t: [v["scores"]["coverage"], v["scores"]["invalid_predictions"], v["n_cases"]] for t, v in cts.items()}),
              all(v["scores"]["coverage"] == 1.0 and v["scores"]["invalid_predictions"] == 0 for v in cts.values()))
    if r4rt and r4rt.get("projection_worker", {}).get("pessimistic", {}).get("per_model_s"):
        pw = r4rt["projection_worker"]
        claim("Round 4 runtime: four small models fit the 3,600 s budget even under the pessimistic 2x projection", "round4/runtime.json: projection_worker",
              f"pessimistic {pw['pessimistic']['four_models_s']} s, bandwidth {pw['bandwidth']['four_models_s']} s",
              pw["pessimistic"]["four_models_s"] < 3600)
        cap = 600.0  # aimo_robust/cons_stage.py: per_model_cap_s default
        claim("Round 4 runtime: under the pessimistic projection the slowest model exceeds the stage's per-model cap (600 s); under the bandwidth projection none does",
              "round4/runtime.json: projection_worker.*.per_model_s; aimo_robust/cons_stage.py per_model_cap_s",
              f"pessimistic max {max(pw['pessimistic']['per_model_s'].values())} s, bandwidth max {max(pw['bandwidth']['per_model_s'].values())} s, cap {cap:.0f} s",
              max(pw["pessimistic"]["per_model_s"].values()) > cap > max(pw["bandwidth"]["per_model_s"].values()))

    design_shift_claims(claim, nl2=j("cv_nested_level1_r2.json"), c1c=j("cv_level1c.json"))
    cr1201_claims(claim)
    test_claims(claim)

    out = ["# Claim audit", "", "Generated by `experiments/src/make_audit.py`. Every directional statement in `main.tex` maps to an artifact and a predicate.", "",
           "| # | Claim | Artifact | Values | Result |", "|---|---|---|---|---|"]
    for i, (t, a, v, ok) in enumerate(rows, 1):
        out.append(f"| {i} | {t} | `{a}` | {v} | {'NOT CHECKED (input not in this checkout)' if ok is None else ('PASS' if ok else '**FAIL**')} |")
    n_fail = sum(1 for r in rows if r[3] is False)
    n_unchecked = sum(1 for r in rows if r[3] is None)
    out += ["", f"**{len(rows)} claims, {n_fail} failing" + (f", {n_unchecked} not checked (input not in this checkout)" if n_unchecked else "") + ".**", "",
            "## Number provenance", "",
            "All numbers in the PDF are macros from `paper/results_macros.tex` (generated by `make_macros.py`). Sources:",
            "- `data/data_summary.json` -- dataset sizes, prevalence, variance decomposition, family statistics",
            "- `cv_baselines.json`, `cv_all.json`, `analysis.json` -- LOPO-CV metrics with cluster-bootstrap CIs, paired tests, sweep, ablations, clamp effect",
            "- `cv_nested_selection.json` -- nested layer-selection estimate",
            "- `cv_level1c.json`, `cv_level1d.json`, `cv_nested_level1_r2.json`, `decision_rules.json` -- 2026-10-22 iteration: 75-candidate pool, label variants, nested Level-1 estimate, decision rules",
            "- `cv_level1e.json`, `cv_level1f.json`, `cv_nested_level1.json`, `round3/transfer_probe.json`, `round3/decision.json`, `round3/decision_rules_r3.json`, `round3/PREREG.md` -- 2026-10-23 round 3: length block (45 pool candidates + 30 true-token diagnostics), nested estimate over the 120-pool, MATH->AIMO transfer test of the DeepSeek / Qwen3.5-4B hidden-state probes, pre-registered rules",
            "- `round4/` -- 2026-10-23..26 round 4 (final): `PREREG.md`, `DEVIATIONS.md` (items 1-6), `LIT_NOTES.md`, raw Mac records (`raw/*.jsonl`: E1 MATH + E2 own-problem records of the four small models), `r4_eval.json` (full E1 + E2 evaluation on the Mac CPU, 2026-10-26), `r4_eval_e1.json` (first E1-only Mac run, 2026-10-23), `oof_e1_math.csv`, `oof_e2_aimo.csv`, `timing_units.csv`, `r4_e1_length_diag.json` (laptop length diagnostic + reproduction check), `r4_e2_posthoc.json` (E2 post-hoc descriptives), `decision.json` (full-mode ship rule, E2 deviation record, E1 reproduction check, bundle hashes), `decision_e1_only_20261025.json` (superseded E1-only closure), `runtime.json` (measured Mac cost incl. competition problems, worker projection), `math_family_drops.json`, `sf_family_drops.json`",
            "- `mac_features/` -- overnight Mac deliverables (hidden states for 4 models x 178 problems, generation features, `MAC_FEATURES_REPORT.md`)",
            "- `final_selection.json`, `val_sample_eval.json`, `noise_robustness.json` -- shipped artifacts, val-sample checks, noise analysis",
            "- `local_eval_*.json`, `bundle_info.json` -- end-to-end Codabench-equivalent runs, determinism, archive sizes",
            "- `data/unified.csv`, `deepdive_2026-10-26/{intercepts_check.json, PREREG.md, public_runs_2026-10-26.json}` -- evaluation-design shift (Section 4.4, Appendix G): label-axis ceilings, the pre-registered per-configuration intercept check (C1), our two private-validation runs; optional Codabench snapshots in `../_downloads/aimo_deepdive_2026-10-26/` (task creation dates, our ingestion logs)",
            "- `cache/hidden/encode_meta.json` -- encoder dimensions, versions, timing",
            "- `final_leaderboard_2026-12-22.json` -- final test results: the organisers' two final leaderboards as listed on 22 December 2026 (ranks, submission ids, scores; no user names), the leaderboard's baseline and the stated number of test pairs; `paper/test_macros.tex` is generated from it by `paper/make_test_macros.py`"]
    (PAPER / "AUDIT.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:6 + len(rows)]))
    print(f"\n{len(rows)} claims, {n_fail} failing" + (f", {n_unchecked} not checked" if n_unchecked else ""))


if __name__ == "__main__":
    main()
