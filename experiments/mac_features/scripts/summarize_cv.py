"""Render cv_results.json (and the feature JSONLs) as markdown tables for MAC_FEATURES_REPORT.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from common import MODELS, WORK, read_jsonl, safe_model_id  # noqa: I001

path = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "cv_results.json"
R = json.loads(path.read_text())


def fmt(m: dict | None, key: str) -> str:
    if not m or key not in m or m[key] is None:
        return "-"
    ci = m.get(f"{key}_ci")
    v = m[key]
    if isinstance(v, str):
        return v
    if ci and ci[0] is not None:
        return f"{v:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    return f"{v:.3f}"


def row(name: str, m: dict | None) -> str:
    if not m or "acc" not in m:
        return f"| {name} | {m.get('n', '-') if m else '-'} | skipped | | |"
    return f"| {name} | {m.get('n','-')} ({m.get('n_pos','-')}+/{m.get('n_neg','-')}-) | {fmt(m,'acc')} | {fmt(m,'bal_acc')} | {fmt(m,'auroc')} |"


hdr = "| setting | n (robust+/non-) | accuracy [95% CI] | balanced acc [95% CI] | AUROC [95% CI] |\n|---|---|---|---|---|"

print(f"Generated {R.get('generated_at')}; protocol: {R.get('protocol')}\n")
print("## Completed (model, problem) pairs\n")
print("| model | generation rows | AIMO (41) | MATH (137) | hit cap | hidden pairs |\n|---|---|---|---|---|---|")
for m in MODELS:
    sid = safe_model_id(m)
    rows = read_jsonl(WORK / "features" / f"{sid}.jsonl")
    aimo = sum(r["bucket"] < 3 for r in rows)
    math = sum(r["bucket"] == 3 for r in rows)
    cap = sum(r["hit_cap"] for r in rows)
    hid = len(read_jsonl(WORK / "hidden" / sid / "index.jsonl"))
    print(f"| {m} | {len(rows)} | {aimo}/41 | {math}/137 | {cap}/{len(rows)} | {hid}/356 |")

print("\n## (a) Generation features, per model, LOPO logistic regression\n")
print(hdr)
for m in MODELS:
    sid = safe_model_id(m)
    res = R["models"].get(sid, {})
    for scope in ("generation_train", "generation_math", "generation_train_plus_math"):
        g = res.get(scope)
        if not g:
            continue
        label = scope.replace("generation_", "")
        if "skipped" in g:
            print(f"| {sid} {label} | {g.get('n_with_features')} labelled w/ features | skipped ({g['skipped']}) | | |")
            continue
        print(row(f"{sid} {label}: majority", g.get("majority_baseline")))
        for fs in ("prompt_only", "org14", "extras", "cheap", "all"):
            print(row(f"{sid} {label}: LR {fs} ({g.get(f'lr_{fs}',{}).get('n_features','?')} feats) LOPO", g.get(f"lr_{fs}")))
            if f"lr_{fs}_rep3fold" in g:
                print(row(f"{sid} {label}: LR {fs} rep. 3-fold x20", g.get(f"lr_{fs}_rep3fold")))
            if f"rf_{fs}" in g:
                print(row(f"{sid} {label}: RandomForest {fs} LOPO", g.get(f"rf_{fs}")))

print("\n## (b) Hidden-state probes, per model (PCA<=32 + L2-logistic; nested layer choice)\n")
print("| model / label set | variant | pooling | n | nested-choice bal acc | nested-choice AUROC [CI] | best single layer (optimistic) | its AUROC |\n|---|---|---|---|---|---|---|---|")
for m in MODELS:
    sid = safe_model_id(m)
    hid = R["models"].get(sid, {}).get("hidden", {})
    for key, h in hid.items():
        if "nested_layer_choice" not in h:
            print(f"| {sid} {key} | {h.get('variant')} | {h.get('pooling')} | {h.get('n_with_hidden')} | skipped | | | |")
            continue
        nc = h["nested_layer_choice"]
        bl = h["best_layer_optimistic"]
        print(f"| {sid} {key.rsplit('_',1)[-1] if key.count('_')>=2 else key} | {h['variant']} | {h['pooling']} | {nc['n']} | "
              f"{fmt(nc,'bal_acc')} | {fmt(nc,'auroc')} | L{bl['layer']} (chosen: {nc.get('chosen_layers')}) | {bl['auroc']:.3f} |")

print("\n## (c) Pooled across models (generation features + one-hot model id), LOPO grouped by problem\n")
print(hdr)
for k, v in R.get("pooled", {}).items():
    print(row(k, v))
    for mm, pm in (v.get("per_model") or {}).items():
        print(row(f"&nbsp;&nbsp;{k} -> {mm}", pm))

print("\n## Transfer checks\n")
print(hdr)
for k, v in R.get("transfer", {}).items():
    if k.endswith("consensus_labels"):
        continue
    if "metrics" in v:
        print(row(f"{k} (train n={v['n_train']})", v["metrics"]))
    else:
        print(f"| {k} | {v.get('n_test')} | skipped ({v.get('skipped')}) | | |")

print("\n## Organizers' DeepSeek artifact scored on our MPS features\n")
oa = R.get("organizers_artifact", {})
print(json.dumps({k: v for k, v in oa.items() if k not in ("selected_params",)}, indent=1)[:3000])
