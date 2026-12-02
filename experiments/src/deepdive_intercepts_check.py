"""Re-run the pre-registered per-configuration-intercept check of the 2026-10-26 deep dive (candidate C1).

Pre-registration: ``results/deepdive_2026-10-26/PREREG.md``; committed result:
``results/deepdive_2026-10-26/intercepts_check.json``.  Both arms (the shipped spec ``L1c_tfidf4000_train+sf_C30``
and C1 = the same spec with ``intercepts=True``) are rebuilt from the ``spec`` entries recorded in that JSON and
run through ``cv.run_spec`` (leave-one-family-out on the 80 training rows + leave-one-val-family-out on the 24
val-sample rows, seed ``common.SEED``, 2000 cluster-bootstrap resamples), exactly as in the original run.

Writes ``<out>/intercepts_check.json`` and ``<out>/oof{,_val}/<spec>.csv`` -- never the committed files -- and
compares the new JSON value for value with the committed one (only the wall-clock ``seconds`` fields and the
committed free-text ``note`` are not compared) and the OOF CSVs byte for byte.  Exit status 1 on any difference.

Usage: python -I deepdive_intercepts_check.py [--out DIR]     (default: a new temporary directory)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import math
import tempfile

import pandas as pd

import cv as cvmod
from common import RESULTS, SEED

DD = RESULTS / "deepdive_2026-10-26"
COMMITTED = DD / "intercepts_check.json"
# val-sample groups of the two competition configurations it contains (public alias names; descriptive only)
COMPETITION_VAL_GROUPS = ("aimo|gpt-oss-120b:low|low", "aimo|qwen3-8b:low|low")
VOLATILE = {"seconds"}


def spec_from_record(d: dict) -> cvmod.Spec:
    return cvmod.Spec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'new' if k not in a else 'committed'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif not (a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))):
        out.append(f"{path}: committed {a!r} vs new {b!r}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="output directory (default: a new temporary directory)")
    args = ap.parse_args()
    out = _Path(args.out).resolve() if args.out else _Path(tempfile.mkdtemp(prefix="aimo-intercepts-"))
    if out == DD.resolve():
        raise SystemExit("refusing to write over the committed deep-dive folder")
    out.mkdir(parents=True, exist_ok=True)
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    specs = [spec_from_record(v["spec"]) for v in committed["results"].values()]
    inc, c1 = specs                                     # incumbent first, C1 second (as recorded)
    assert not inc.intercepts and c1.intercepts and {**inc.to_dict(), "name": "", "intercepts": True} == {**c1.to_dict(), "name": ""}

    cvmod.OOF_DIR, cvmod.OOF_VAL_DIR = out / "oof", out / "oof_val"   # run_spec writes its CSVs here
    df = cvmod.load_rows()
    feats = cvmod.Features(df)
    res = {}
    for s in specs:
        res[s.name] = cvmod.run_spec(s, df, feats)
        r, v = res[s.name], res[s.name]["val_oof"]
        print(f"{s.name:45s} train bal={r['balanced_accuracy']:.3f} acc={r['accuracy']:.3f} auc={r['auroc']:.3f} "
              f"robust={r['frac_pred_robust']:.2f} | val acc={v['accuracy']:.3f} bal={v['balanced_accuracy']:.3f}", flush=True)
    sub = {}
    for s in specs:
        o = pd.read_csv(cvmod.oof_file(cvmod.OOF_VAL_DIR, s.name))
        m = o.group.isin(COMPETITION_VAL_GROUPS)
        sub[s.name] = {"n": int(m.sum()), "correct": int((o.pred[m] == o.y[m]).sum()), "groups": sorted(o.group[m].unique())}
    a, b = res[inc.name], res[c1.name]
    rule = {"train_bal_inc": a["balanced_accuracy"], "train_bal_c1": b["balanced_accuracy"],
            "val_acc_inc": a["val_oof"]["accuracy"], "val_acc_c1": b["val_oof"]["accuracy"]}
    rule["check1_not_worse"] = rule["train_bal_c1"] >= rule["train_bal_inc"] - 1e-12
    rule["check2_not_worse"] = rule["val_acc_c1"] >= rule["val_acc_inc"] - 1e-12
    rule["check3_strictly_better"] = (rule["train_bal_c1"] > rule["train_bal_inc"] + 1e-12) or (rule["val_acc_c1"] > rule["val_acc_inc"] + 1e-12)
    rule["pass"] = bool(rule["check1_not_worse"] and rule["check2_not_worse"] and rule["check3_strictly_better"])
    new = json.loads(json.dumps({"results": res, "val_competition_subset": sub, "rule": rule,
                                 "seed": SEED, "n_boot": cvmod.N_BOOT}, default=_json_default))
    (out / "intercepts_check.json").write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")

    # ---- comparison with the committed record
    problems = diff({k: v for k, v in committed.items() if k != "note"}, {k: v for k, v in new.items() if k not in ("seed", "n_boot")})
    csv_report = {}
    for sub_dir in ("oof", "oof_val"):
        for s in specs:
            p_new, p_old = cvmod.oof_file(out / sub_dir, s.name), cvmod.oof_file(DD / sub_dir, s.name)
            same = p_old.exists() and p_new.read_bytes() == p_old.read_bytes()
            same_values = same or (p_old.exists() and pd.read_csv(p_new).equals(pd.read_csv(p_old)))
            csv_report[f"{sub_dir}/{p_new.name}"] = "byte-identical" if same else ("value-identical" if same_values else "DIFFERENT")
            if not same_values:
                problems.append(f"{sub_dir}/{p_new.name} differs from the committed CSV")
    print(json.dumps({"rule": rule, "val_competition_subset": sub}, indent=1))
    print("OOF CSVs vs committed:", json.dumps(csv_report, indent=1))
    print(f"wrote {out / 'intercepts_check.json'}")
    if problems:
        print(f"MISMATCH with {COMMITTED.relative_to(RESULTS.parent.parent)}: {len(problems)} differences")
        for p in problems[:40]:
            print("  ", p)
        raise SystemExit(1)
    print(f"MATCH: every value of {COMMITTED.relative_to(RESULTS.parent.parent).as_posix()} reproduced "
          f"(ignoring {sorted(VOLATILE)} and the committed 'note'); OOF CSVs as listed above")


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    main()
