"""Build the two Codabench ZIPs (main + small track) and unzip-test them.

Layout rules follow the organisers' ``scripts/build.py`` (read, re-implemented):
``solution.py`` at the archive root, no ``__pycache__``/``.pyc``/dot-files,
fixed timestamps for byte-reproducible archives, ``small.txt`` only in the
small-track archive.  The shipped ``aimo_robust`` package is synced from
``experiments/src/aimo_robust`` so training and inference share one code path.

Usage: python -I build_bundle.py [--smoke]
       python -I build_bundle.py --verify [--out FILE]

WARNING: a plain run syncs ``experiments/src/aimo_robust`` into ``submission/bundle`` and REWRITES both
zips.  Since round 3 the source package has additions that were never shipped (length block, round-4
consistency stage), so a plain run produces different archives.  To check the shipped archives use
``--verify``: it writes nothing under ``submission/`` (sha256 vs ``results/bundle_info.json``, every zip
entry vs ``submission/bundle``, a rebuild of ``submission/bundle`` in a temporary directory, the import
whitelist and the fresh-process unzip test on both shipped archives).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

from common import RESULTS, SRC, SUBMISSION, dump_json, repo_rel

BUNDLE = SUBMISSION / "bundle"
ALLOWED_TOP_IMPORTS = {
    # standard library (subset actually used) + runtime-provided packages
    "__future__", "os", "sys", "time", "json", "math", "re", "collections", "pathlib", "hashlib",
    "typing", "dataclasses", "itertools", "functools", "warnings",
    "numpy", "torch", "transformers", "sklearn", "pandas", "joblib", "safetensors", "accelerate",
    "aimo_robust",
}
FIXED_TIME = (2020, 1, 1, 0, 0, 0)


def sync_package() -> None:
    src = SRC / "aimo_robust"
    dst = BUNDLE / "aimo_robust"
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.py")):
        shutil.copyfile(p, dst / p.name)
    for p in dst.glob("*.py"):
        if not (src / p.name).exists():
            p.unlink()


def check_imports(root: _Path) -> dict[str, list[str]]:
    found: dict[str, set[str]] = {}
    for p in sorted(root.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for n in names:
                found.setdefault(n, set()).add(p.relative_to(root).as_posix())
    bad = {k: sorted(v) for k, v in found.items() if k not in ALLOWED_TOP_IMPORTS}
    if bad:
        raise SystemExit(f"disallowed imports in bundle: {bad}")
    return {k: sorted(v) for k, v in sorted(found.items())}


def entries(root: _Path) -> dict[str, bytes]:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if (p.is_file() and "__pycache__" not in rel.parts and not p.name.endswith((".pyc", ".pyo"))
                and not p.name.startswith(".") and p.name.casefold() != "small.txt"):
            out[rel.as_posix()] = p.read_bytes()
    assert "solution.py" in out, "solution.py missing at bundle root"
    return out


def archive(path: _Path, ents: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(ents):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, ents[name])


def sha256(path: _Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def unzip_test(zip_path: _Path, small: bool, smoke: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="aimo-bundle-") as tmp:
        d = _Path(tmp) / "sub"
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            z.extractall(d)
        assert (d / "solution.py").is_file()
        assert (d / "small.txt").is_file() == small
        assert not any("__pycache__" in n for n in names)
        code = (
            "import sys, json, os; sys.path.insert(0, sys.argv[1]);"
            "import importlib.util; spec = importlib.util.spec_from_file_location('participant_solution', sys.argv[1] + '/solution.py');"
            "m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m);"
            "probs = ['Find the remainder when $2^{100}$ is divided by $7$.', 'Let $ABC$ be a triangle with $AB=13$, $BC=14$, $CA=15$. Find the area of $ABC$.'];"
            "r = m.are_robust('Qwen/Qwen3.5-4B', 'default', probs); assert type(r) is list and len(r) == 2 and all(type(x) is bool for x in r), r;"
            "r2 = m.are_robust('openai/gpt-oss-120b', 'low', probs); assert len(r2) == 2;"
            "r3 = m.are_robust('unknown/model', probs); assert len(r3) == 2;"
            "print(json.dumps({'r': r, 'r2': r2, 'r3': r3, 'levels': sorted({c['level'] for c in m._PREDICTOR.calls})}))"
        )
        env = dict(os.environ)
        env["AIMO_ROBUST_DISABLE_ENCODER"] = "" if smoke else "1"
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        if smoke:
            from common import HF_MODELS
            env.setdefault("AIMO_ROBUST_HF_CACHE", str(HF_MODELS))
            env.setdefault("AIMO_ROBUST_THREADS", "5")
        res = subprocess.run([sys.executable, "-I", "-c", code, str(d)], capture_output=True, text=True, env=env)
        if res.returncode != 0:
            print(res.stderr[-3000:])
            raise SystemExit(f"unzip test failed for {zip_path}")
        out = json.loads(res.stdout.strip().splitlines()[-1])
        out["stderr_tail"] = res.stderr[-600:]
        return out


def verify(out: str = "") -> dict:
    """Check the shipped archives without touching submission/ (see module docstring)."""
    recorded = json.loads((RESULTS / "bundle_info.json").read_text(encoding="utf-8"))
    res = {"bundle_dir": repo_rel(BUNDLE)}
    with tempfile.TemporaryDirectory(prefix="aimo-verify-") as tmp:
        tmp = _Path(tmp)
        ents = entries(BUNDLE)
        archive(tmp / "main.zip", ents)
        archive(tmp / "small.zip", {**ents, "small.txt": b""})
        for tag, name, rebuilt in (("main_zip", "aimo_main.zip", tmp / "main.zip"), ("small_zip", "aimo_small.zip", tmp / "small.zip")):
            p = SUBMISSION / name
            r = {"path": repo_rel(p), "bytes": p.stat().st_size, "sha256": sha256(p),
                 "recorded_sha256": recorded[tag]["sha256"], "recorded_bytes": recorded[tag]["bytes"]}
            r["matches_bundle_info"] = r["sha256"] == r["recorded_sha256"] and r["bytes"] == r["recorded_bytes"]
            r["rebuild_from_bundle_dir_identical"] = sha256(rebuilt) == r["sha256"]
            diffs = {}
            with zipfile.ZipFile(p) as z:
                names = sorted(z.namelist())
                for n in names:
                    zb = z.read(n)
                    if n == "small.txt":
                        if zb != b"":
                            diffs[n] = "small.txt is not empty"
                        continue
                    if n not in ents:
                        diffs[n] = "missing in submission/bundle"
                    elif ents[n] != zb:
                        same_eol = ents[n].replace(b"\r\n", b"\n") == zb.replace(b"\r\n", b"\n")
                        diffs[n] = "line endings only (CRLF vs LF)" if same_eol else "content differs"
                ud = tmp / f"unzipped_{tag}"
                z.extractall(ud)
            r["entries"] = names
            r["small_txt_present"] = "small.txt" in names
            r["bundle_files_not_in_zip"] = sorted(set(ents) - set(names))
            r["entry_differences"] = diffs
            r["imports"] = sorted(check_imports(ud))   # raises SystemExit on a disallowed import
            res[tag] = r
        res["unzip_test_main_noencoder"] = unzip_test(SUBMISSION / "aimo_main.zip", False, False)
        res["unzip_test_small_noencoder"] = unzip_test(SUBMISSION / "aimo_small.zip", True, False)
    res["ok"] = bool(res["main_zip"]["matches_bundle_info"] and res["small_zip"]["matches_bundle_info"]
                     and not res["small_zip"]["bundle_files_not_in_zip"] and res["small_zip"]["small_txt_present"]
                     and not res["main_zip"]["small_txt_present"]
                     and all("content differs" not in v and "missing" not in v
                             for k in ("main_zip", "small_zip") for v in res[k]["entry_differences"].values()))
    if out:
        dump_json(res, _Path(out))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("entries", "imports")} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="also run the encoder in the unzip test (slow on CPU)")
    ap.add_argument("--verify", action="store_true", help="check the shipped archives; writes nothing under submission/")
    ap.add_argument("--out", default="", help="with --verify: also write the report to this JSON file")
    args = ap.parse_args()
    if args.verify:
        raise SystemExit(0 if verify(args.out)["ok"] else 1)
    sync_package()
    imports = check_imports(BUNDLE)
    ents = entries(BUNDLE)
    main_zip = SUBMISSION / "aimo_main.zip"
    small_zip = SUBMISSION / "aimo_small.zip"
    archive(main_zip, ents)
    archive(small_zip, {**ents, "small.txt": b""})
    info = {
        "files": sorted(ents),
        "n_files": len(ents),
        "uncompressed_bytes": sum(len(v) for v in ents.values()),
        "main_zip": {"path": repo_rel(main_zip), "bytes": main_zip.stat().st_size, "sha256": sha256(main_zip)},
        "small_zip": {"path": repo_rel(small_zip), "bytes": small_zip.stat().st_size, "sha256": sha256(small_zip)},
        "top_level_imports": imports,
    }
    info["unzip_test_main_noencoder"] = unzip_test(main_zip, False, False)
    info["unzip_test_small_noencoder"] = unzip_test(small_zip, True, False)
    if args.smoke:
        info["unzip_test_main_encoder"] = unzip_test(main_zip, False, True)
    dump_json(info, RESULTS / "bundle_info.json")
    print(json.dumps({k: v for k, v in info.items() if k not in ("files", "top_level_imports")}, indent=1))
    print("files:", info["files"])


if __name__ == "__main__":
    main()
