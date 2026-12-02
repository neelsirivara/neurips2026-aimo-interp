"""Before/after record for the ':' -> '@' OOF file-name change.

Usage: python -I compare_colon_fix.py <before results dir> <after results dir> <regen dir> <out.json>

A. suite regeneration: cv_level{1c,1d,1e,1f}.json (committed) vs cv_regen_level*.json (fresh cv.py run),
   compared value by value; the per-candidate wall-clock field 'seconds' is reported, not compared.
B. OOF CSVs: every before file vs its after file (colon candidates: '<a>__<b>.csv' -> '<a>@<b>.csv'),
   byte-identical? value-identical? Lists files that exist only on one side.
C. every result JSON under the before tree vs the same path after (value comparison; the only string
   rewrite allowed is '__' -> '@' inside OOF file names, of which there are none in practice).
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

before, after, regen, out_path = (Path(a) for a in sys.argv[1:5])
VOLATILE = {"seconds"}


def walk_diff(a, b, path="", ignore=frozenset(), out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ignore:
                continue
            if k not in a or k not in b:
                out.append({"path": f"{path}/{k}", "before": a.get(k, "<absent>"), "after": b.get(k, "<absent>")})
            else:
                walk_diff(a[k], b[k], f"{path}/{k}", ignore, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path, "before": f"list[{len(a)}]", "after": f"list[{len(b)}]"})
        for i, (x, y) in enumerate(zip(a, b)):
            walk_diff(x, y, f"{path}[{i}]", ignore, out)
    else:
        same = a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        if not same:
            out.append({"path": path, "before": a, "after": b})
    return out


def collect(d, key, acc):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key and isinstance(v, (int, float)):
                acc.append(v)
            collect(v, key, acc)
    return acc


res = {"before_root": str(before), "after_root": str(after), "regen_root": str(regen)}

# ---- A
A = {}
for s in ("level1c", "level1d", "level1e", "level1f"):
    b = json.loads((before / f"cv_{s}.json").read_text(encoding="utf-8"))
    rp = regen / f"cv_regen_{s}.json"
    if not rp.exists():
        A[s] = {"status": "not regenerated"}
        continue
    r = json.loads(rp.read_text(encoding="utf-8"))
    diffs = walk_diff(b, r, ignore=frozenset(VOLATILE))
    A[s] = {"n_candidates_before": len(b), "n_candidates_regen": len(r), "n_value_differences": len(diffs),
            "value_differences": diffs[:50], "n_with_colon": sum(":" in k for k in r),
            "seconds_before_total": round(sum(collect(b, "seconds", [])), 1),
            "seconds_regen_total": round(sum(collect(r, "seconds", [])), 1)}
res["A_suite_regeneration"] = A

# ---- B
names = set(json.loads((before / "cv_all.json").read_text(encoding="utf-8")))
colon = {n for n in names if ":" in n}
B = {}
for sub in ("oof", "oof_val"):
    bdir, adir = before / sub, after / sub
    bfiles = {p.name for p in bdir.glob("*.csv")}
    afiles = {p.name for p in adir.glob("*.csv")}
    mapping = {}
    for f in sorted(bfiles):
        stem = f[:-4]
        cand = [n for n in colon if n.replace(":", "__") == stem]
        mapping[f] = (cand[0].replace(":", "@") + ".csv") if cand else f
    rows = {"byte_identical": 0, "value_identical_not_bytes": [], "different": [], "missing_after": [],
            "renamed_colon_files": 0}
    for f, g in mapping.items():
        if g != f:
            rows["renamed_colon_files"] += 1
        if not (adir / g).exists():
            rows["missing_after"].append(g)
            continue
        bb, ab = (bdir / f).read_bytes(), (adir / g).read_bytes()
        if bb == ab:
            rows["byte_identical"] += 1
            continue
        x, y = pd.read_csv(bdir / f), pd.read_csv(adir / g)
        if x.equals(y):
            rows["value_identical_not_bytes"].append(g)
        else:
            md = float((x.score - y.score).abs().max()) if "score" in x and len(x) == len(y) else None
            rows["different"].append({"file": g, "max_abs_score_diff": md,
                                      "pred_differs": int((x.pred != y.pred).sum()) if len(x) == len(y) else None})
    rows["only_after"] = sorted(afiles - set(mapping.values()))
    rows["n_before"], rows["n_after"] = len(bfiles), len(afiles)
    rows["after_names_with_double_underscore_from_colon"] = sorted(a for a in afiles if any(n.replace(":", "__") + ".csv" == a for n in colon))
    rows["after_names_with_at"] = sum("@" in a for a in afiles)
    B[sub] = rows
res["B_oof_csvs"] = B

# ---- C
C = {"n_json": 0, "identical_bytes": 0, "value_identical_not_bytes": [], "different": {}, "missing_after": []}
for p in sorted(before.rglob("*.json")):
    rel = p.relative_to(before)
    q = after / rel
    C["n_json"] += 1
    if not q.exists():
        C["missing_after"].append(rel.as_posix())
        continue
    if p.read_bytes() == q.read_bytes():
        C["identical_bytes"] += 1
        continue
    try:
        a = json.loads(p.read_text(encoding="utf-8"))
        b = json.loads(q.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        C["different"][rel.as_posix()] = f"parse error {e}"
        continue
    d = walk_diff(a, b)
    if d:
        C["different"][rel.as_posix()] = d[:30]
    else:
        C["value_identical_not_bytes"].append(rel.as_posix())
C["only_after"] = sorted(q.relative_to(after).as_posix() for q in after.rglob("*.json")
                         if "cache" not in q.parts and not (before / q.relative_to(after)).exists())
res["C_result_jsons"] = C

# inventory of all files (not just JSON / OOF)
inv = {}
for p in sorted(before.rglob("*")):
    if p.is_file():
        inv[p.relative_to(before).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
inv_after = {}
for p in sorted(after.rglob("*")):
    if p.is_file() and "cache" not in p.relative_to(after).parts:
        inv_after[p.relative_to(after).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
res["D_inventory"] = {
    "n_before": len(inv), "n_after": len(inv_after),
    "changed_same_path": sorted(k for k in inv if k in inv_after and inv[k] != inv_after[k]),
    "only_before": sorted(set(inv) - set(inv_after)), "only_after": sorted(set(inv_after) - set(inv)),
}
res["verdict"] = {
    "suite_values_identical": all(v.get("n_value_differences", 1) == 0 for v in A.values()),
    "oof_all_byte_identical": all(not r["different"] and not r["value_identical_not_bytes"] and not r["missing_after"] for r in B.values()),
    "result_jsons_value_identical": not C["different"] and not C["missing_after"],
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
print(json.dumps({"verdict": res["verdict"],
                  "A": {k: {kk: vv for kk, vv in v.items() if kk != "value_differences"} for k, v in A.items()},
                  "B": {k: {kk: (vv if not isinstance(vv, list) or len(vv) < 8 else f"{len(vv)} items") for kk, vv in v.items()} for k, v in B.items()},
                  "C": {k: (v if not isinstance(v, (list, dict)) or len(v) < 8 else f"{len(v)} items") for k, v in C.items()},
                  "D": {k: (v if not isinstance(v, list) or len(v) < 12 else f"{len(v)} items") for k, v in res["D_inventory"].items()}},
                 indent=1, default=str))
