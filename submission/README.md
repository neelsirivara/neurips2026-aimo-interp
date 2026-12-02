# AIMO Interpretability Challenge -- submission bundles

Built by `experiments/src/build_bundle.py` from `submission/bundle/` on 2026-10-22 and unchanged since
(rounds 3 and 4 shipped nothing). Both archives are byte-reproducible (fixed timestamps, sorted entries)
and contain only `solution.py`, the `aimo_robust` package and JSON artifacts (no weights, no data, no caches).

| File | Track | Bytes | SHA-256 | Notes |
|---|---|---|---|---|
| `aimo_main.zip` | Main Track | 83,525 | `1aeabd743766214296cc9de6ce3c24c6c874678a7d9f0b94c40f79b2c85ffda1` | no `small.txt` |
| `aimo_small.zip` | Small Models Track | 83,621 | `aa26a7869ef7bf3927d0168fe2da1d61b828d9ec61087cbd8b7a5da1695baa70` | identical + empty `small.txt` at the root |

Sizes, SHA-256 and the unzip self-test results are in `experiments/results/bundle_info.json`.
Local Codabench-equivalent scores are in `experiments/results/local_eval_*.json`.

**Verify** (from `experiments/src`, seconds, writes nothing here):
`python -I build_bundle.py --verify` checks both hashes, compares every zip entry with
`submission/bundle/`, rebuilds both archives from `submission/bundle/` in a temporary directory
(byte-identical), and runs the import whitelist and the fresh-process unzip test. The bundle files are
checked out byte-exact on every OS (`.gitattributes`: five of the nine files have CRLF line endings, and
the archives contain those bytes). A plain `python -I build_bundle.py` is **not** a check: it first syncs
`experiments/src/aimo_robust` into `submission/bundle` (the source package has unshipped round-3/4 additions:
the length block in `textfeat.py`, the consistency hook in `infer.py`, `cons_stage.py`, `consistency.py`,
`perturb.py`) and then rewrites both zips with different hashes. The local evaluation of the unzipped archives
is in the top-level README ("Reproducing the report").

## Codabench runs

`aimo_main.zip` was scored as run 1010372 (Main Track) and `aimo_small.zip` as run 1010376 (Small Models
Track) in Codabench competition 16180, both with coverage 1.0 and no invalid predictions. The scores are
in the top-level README and in the report.

## Runtime behaviour of the bundle

`solution.py` exposes `are_robust(model_id, reasoning_effort, problems) -> list[bool]`
(legacy two-argument calls also work). The manifest `artifacts/manifest.json` lists the
shipped levels in fallback order; each level is a plain-numpy linear scorer. If the first
level is the hidden-state probe, `Qwen/Qwen3.5-4B` is loaded once from the worker's offline
cache (`local_files_only=True`, `device_map="auto"`, bfloat16) and every unique problem is
encoded with a single forward pass (no generation). Any exception falls through to the
text-only level and then to a per-configuration prior vote, so the bundle always returns
valid Python bools. Timing is logged to stderr.

The batch decision rule is stored in the Level-1 artifact (`batch_clamp`, `min_batch`,
`clamp_mode`): with the shipped values `[0.2, 0.8]`, `10`, `"median"`, a batch of at least 10
problems whose predicted-robust fraction falls outside 20-80% is re-thresholded at the batch
median; `clamp_mode: "edge"` moves the threshold to the violated window edge instead, and
`[0.5, 0.5]` with `"edge"` is the pure rank rule (top half of each batch robust). The 2026-10-22
comparison of these rules is in `experiments/results/decision_rules.json`.

Environment knobs used only for local testing (never needed on Codabench):
`AIMO_ROBUST_DISABLE_ENCODER=1` (force the text-only path), `AIMO_ROBUST_HF_CACHE=<dir>`
(HF cache directory), `AIMO_ROBUST_THREADS=<n>` (CPU threads).
