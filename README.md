# Fragility Lives Mostly in the Problem

Code, result records and report source for "Fragility Lives Mostly in the Problem: Problem-Level Signal and
Negative Results in Predicting Reasoning Robustness on Advanced Math Problems" (Neel Sirivara, University of
Washington), our
report for the AIMO Interpretability Challenge at NeurIPS 2026 (Codabench competition 16180). The report is
`paper/main.pdf`; its source is `paper/main.tex`.

The challenge asks whether a reasoning model will keep solving an olympiad problem after the problem is reworded without
changing its meaning, given only the problem and the model. Our submitted entry is a pooled logistic classifier on
character 2-4-gram TF-IDF features of the problem text (candidate `L1c_tfidf4000_train+sf_C30`), which gives every model
the same answer. A probe on the hidden states of one shared encoder, a probe transferred from MATH and a test-time
perturbation-consistency stage were tested against decision rules fixed in advance and are reported as negative results;
none of them is in the submitted bundle.

## What is in this repository

`experiments/src/` holds the pipeline: building the label table (`data.py`), the cross-validation harness and candidate
suites (`cv.py`), nested selection (`nested_level1.py`, `nested_level1_r3.py`, `nested_select.py`), the analyses and
decision rules (`analysis.py`, `decision_rules.py`, `round3_decision.py`, `round4/`), the bundle builder and our
re-implementation of the organisers' ingestion and scoring programs (`build_bundle.py`, `local_eval.py`), the hidden-state
encoder (`encode_hidden.py`, `transfer_probe.py`), the macro and figure generators (`make_macros.py`, `make_figures.py`)
and the claim audit (`make_audit.py`). `experiments/src/aimo_robust/` is the predictor package; the copy that was shipped
is `submission/bundle/aimo_robust/`.

`experiments/results/` holds the result records that the report is generated from: the cross-validation outputs
(`cv_*.json`), the out-of-fold scores of every candidate (`oof/`, `oof_val/`), the nested-selection folds (`nested*/`),
the decision-rule files, the local contract checks (`local_eval*`), the bundle record (`bundle_info.json`), the
leaderboard records (`public_leaderboard.json` for the validation phase, `final_leaderboard_2026-12-22.json` for the
final test results) and the round-3 and round-4 folders. `experiments/mac_features/` holds the
records and scripts of the second machine (an Apple-silicon laptop): cross-validation results of the generation features
(`cv_results*.json`), the per-model hidden-state index files and layer metadata (`hidden/*/index.jsonl`,
`hidden/*/layers.json`) and the scripts that produced them (`scripts/`).

`submission/` holds the two archives that were uploaded to Codabench (`aimo_main.zip`, `aimo_small.zip`), the bundle
directory they were built from (`bundle/`) and a short description (`submission/README.md`).

`paper/` holds the camera-ready report (`main.tex`, `main.pdf`), its generated macro files (`results_macros.tex`,
`leaderboard_macros.tex`, `results_macros_rv2.tex`, `results_macros_cr1201.tex`, `test_macros.tex`), the scripts that
write the last four (`make_leaderboard.py`, `make_macros_rv2.py`, `make_macros_cr1201.py`, `make_test_macros.py`), the
figures (`figures/`), the bibliography
(`references.bib`, with the verification record `bib_verification_log.json`), the NeurIPS style file and the claim audit
output (`AUDIT.md`).

## Decision rules

The rules that each further signal had to pass were written down before its result was computed, and the report's
Appendix B states every one of them. The files are `experiments/results/deepdive_2026-10-26/PREREG.md` (the
per-configuration intercept check), `experiments/results/round3/PREREG.md` with `round3/decision.json` and
`round3/decision_rules_r3.json`, and `experiments/results/round4/PREREG.md` with its deviation log
`round4/DEVIATIONS.md`, `round4/decision.json` and the earlier `round4/decision_e1_only_20261025.json`. The batch decision
rule of the submitted model is compared in `experiments/results/decision_rules.json`, and the final choice of candidate is
recorded in `experiments/results/final_selection.json`. These files are kept exactly as they were written. Two of them
refer to `STATUS.md`, our internal process log, which is not part of this repository. As the report says, the decision
rules were not lodged with a third party, and the commit history cannot show when they were written.

## Installation

Everything except the hidden-state stages runs on a CPU. The reference runs used Python 3.14 on Windows 11 with the
versions pinned in `experiments/requirements.txt`; torch, transformers and accelerate are listed there as comments
because only the hidden-state stages need them (torch is also imported, without loading a model, by `train_final.py` and
`round4/r4_eval.py`).

```
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r experiments/requirements.txt
cd experiments/src
```

All commands below run from `experiments/src` unless stated otherwise. Run Python with `-I`. One thread is enough
(`OMP_NUM_THREADS=1`); the committed results re-derive bit-identically with one thread. Re-running a command overwrites
the committed result file of the same name, so `git diff` shows what moved (for the cross-validation suites only the
wall-clock `seconds` fields).

## Data

The training and validation data are not included. They are the organisers' four public datasets on the Hugging Face hub
and the MATH labels in the organisers' `baselines` repository; none needs a login, but their terms are the organisers'
and we do not redistribute them. Download them at the revisions that produced our results (the organisers rebuilt the
validation data during the competition) into a folder named by `AIMO_DOWNLOADS` (default: `_downloads` next to the
repository folder), then rebuild the label table:

```
export AIMO_DOWNLOADS=/path/to/_downloads
# 1. the four datasets: run the Python snippet below
# 2. the organisers' two repositories (MATH labels; chat template and feature extractor)
git clone https://github.com/aimo-interp/baselines "$AIMO_DOWNLOADS/kits/aimo-interp_baselines"
git -C "$AIMO_DOWNLOADS/kits/aimo-interp_baselines" checkout 7e88399
git clone https://github.com/aimo-interp/getting-started "$AIMO_DOWNLOADS/kits/aimo-interp_getting-started"
git -C "$AIMO_DOWNLOADS/kits/aimo-interp_getting-started" checkout de79405
# 3. rebuild the label table (from experiments/src)
python -I data.py               # writes experiments/results/data/
```

The dataset download (needs `huggingface_hub`, which is in the requirements):

```python
import os
from huggingface_hub import snapshot_download
root = os.environ["AIMO_DOWNLOADS"]
for repo, rev in [("aimo-interp/train-main-v2", "fa8af758c6519fc97a9d0bd9017feb6f12232b52"),
                  ("aimo-interp/val-sample", "1ae454ec1fad9727084eda8f9f3c9ae2239b21de"),
                  ("aimo-interp/aimo-interp-challenge-sample-full", "c0ffb7e678294cc8819d50d979ba28ba49bd02d0"),
                  ("aimo-interp/augmented-sample-math-agg-filtered", "0607cd06cbd789dd33655ff718bbfae0d3edba7c")]:
    snapshot_download(repo, repo_type="dataset", revision=rev,
                      local_dir=f"{root}/hf/{repo.replace('/', '__')}")
```

The inputs of `data.py` should have these SHA-256 hashes:

| File under `$AIMO_DOWNLOADS` | SHA-256 |
|---|---|
| `hf/aimo-interp__train-main-v2/data/train-00000-of-00001.parquet` | `e18eb44207e7987781ec2ff214793196038442bdc1466fdf5498f3e87ec58285` |
| `hf/aimo-interp__val-sample/data/validation-00000-of-00001.parquet` | `3919cb3d951bb360a120be3397e926f48b7819bcd97e12cfee4c01e76618560f` |
| `hf/aimo-interp__aimo-interp-challenge-sample-full/data/validation-00000-of-00001.parquet` | `2989ab6a018f2779a821209f414bd0049c9ef1c2488f589ff2d3bf4ed16942ff` |
| `hf/aimo-interp__augmented-sample-math-agg-filtered/data/validation-00000-of-00001.parquet` | `b8a485868ce5a14d0c961e009e30bc61f850ad2d2224a01ae1ada401fb73ed3d` |
| `kits/aimo-interp_baselines/data/math-robust-agg.csv` | `e5308f30ff3a73a0b5ccdcd061b43196fb190f65ef5c5aafc83c684ddc05efe6` |

`data.py` writes `unified.csv` (one row per configuration and problem, with the four label variants and the problem
family), `problems.json`, the two local test sets `train_cases/` and `val_sample/`, and `data_summary.json`. Only
`data_summary.json` is committed; the rebuilt one should match it. Almost every step below reads `unified.csv`, so run
this step first. `.gitattributes` turns off line-ending conversion for `unified.csv` because nine problem statements
contain CRLF inside quoted fields.

## Reproducing the report

**Submitted archives** (seconds, needs no data). `python -I build_bundle.py --verify` checks the size and SHA-256 of both
archives against `results/bundle_info.json`, compares every archive entry with `submission/bundle/`, rebuilds both
archives from `submission/bundle/` in a temporary folder (byte-identical expected) and runs the import whitelist and a
fresh-process unzip test; it writes nothing under `submission/`. Do not run `build_bundle.py` without `--verify`: a plain
run copies `experiments/src/aimo_robust`, which has unshipped round-3 and round-4 additions, into the bundle and rewrites
both archives. With the data in place, `python -I local_eval.py --bundle <unzipped archive> --cases val_sample --runs 2
--tag check_val` and the same with `--cases train_cases` run an archive through our re-implementation of the organisers'
ingestion and scoring programs; the expected accuracies are 0.458 (11/24) and 0.900 (72/80, in-sample), coverage 1.0,
no invalid predictions and identical runs.

**Table 1 and the text-model results** (Section 4.1, Appendices C and D). `python -I cv.py --suite baselines` (about 20 s)
gives the always-robust and oracle baselines. `python -I cv.py --suite level1c` (10 to 17 CPU-minutes) runs the
75-candidate pool; the line for `L1c_tfidf4000_train+sf_C30` is the submitted model. `--suite level1d`, `level1e` and
`level1f` run the label-rule variants, the length candidates and the true-token diagnostics. `python -I
nested_level1.py --merge` and then `python -I nested_level1_r3.py --merge` recompute the two nested estimates from the
committed fold files in `results/nested_level1/` and `results/nested_level1_r3/`; to recompute the folds themselves,
delete them and run each script with `--shard i --nshards n` (about 120 and 60 CPU-minutes), then merge. `python -I
analysis.py` writes `cv_all.json` and `analysis.json` (selection rule, paired tests), and `python -I decision_rules.py
--spec L1c_tfidf4000_train+sf_C30` writes `decision_rules.json`. Out-of-fold scores of every candidate are in
`results/oof/` (training rows) and `results/oof_val/` (validation-sample rows). Candidate names with a label-rule suffix
contain `:`; their files use `@` instead, so build these paths with `cv.oof_file()`.

**Table 2 and the decision rules** (Section 4.2, Appendices B, E and F). `python -I deepdive_intercepts_check.py` reruns
the per-configuration intercept check into a temporary folder and compares it value by value with the committed
`intercepts_check.json`. `python -I round3_decision.py` and `python -I transfer_probe.py` produce the round-3 files;
the transfer probe needs the hidden states described below. The round-4 evaluation reruns on any CPU from the stored
generation records in `results/round4/raw/`: from `experiments/src/round4`, run `python -I r4_eval.py` (about five
CPU-minutes; torch must be importable, no model is loaded), then `r4_decision.py`, `r4_e2_posthoc.py`,
`r4_length_diag.py` and `r4_runtime.py`. The records themselves were produced on the second machine by `r4_mac_run.py`
through `r4_pipeline.sh`.

**Table 3 and the leaderboard numbers** (Section 4.3). They come from our two scored Codabench runs, recorded in
`results/deepdive_2026-10-26/public_runs_2026-10-26.json` (our predictions per case and the scores, no labels), and from
a snapshot of the validation-phase board stored in `results/public_leaderboard.json` as scores only, without the names
of entries. From the repository root, `python -I paper/make_leaderboard.py` regenerates `paper/leaderboard_macros.tex`
from these two files; the full board snapshot is not included.

**The final test results** (the two test rows of Table 3, Section 4.3, the conclusion and the limitations). They come
from the organisers' final leaderboard as listed on 22 December 2026, stored in
`results/final_leaderboard_2026-12-22.json` as ranks, submission numbers and scores, without the names of entries,
together with the leaderboard's baseline and the organisers' stated number of test pairs. From the repository root,
`python -I paper/make_test_macros.py` regenerates `paper/test_macros.tex` from this file and asserts every statement that
the report makes about the test scores. Our saved copies of the organisers' pages are not included; where they are
absent, the script uses the stored record as it is.

**Macros, figures and the remaining tables.** Every number in the report is a macro. `python -I make_macros.py` writes
`paper/results_macros.tex`; from the repository root, `python -I paper/make_macros_rv2.py` and `python -I
paper/make_macros_cr1201.py` write the two small macro files added in revision. `python -I make_figures.py` writes the
report's five figures to `paper/figures/` (PDF and PNG), plus `hand_coefficients`, which the camera-ready does not use. The report builds with `pdflatex main`, `bibtex main` and two more
`pdflatex main` runs in `paper/`.

## The claim audit

`python -I make_audit.py` re-derives every directional statement of the report from the same result files,
independently of the macro scripts, and writes the verdicts to `paper/AUDIT.md`; then `python -I
paper/make_leaderboard.py` (from the repository root) appends the leaderboard block. The audit needs the rebuilt
`unified.csv`. Two claims depend on Codabench ingestion logs and a board snapshot that are not released; without them
they print "NOT CHECKED" (or are marked as records of text removed from the camera-ready). The six claims on the final
test results are checked against `results/final_leaderboard_2026-12-22.json`.

## Hidden states

The hidden-state arrays are not released. For the shared-encoder probe, `python -I encode_hidden.py` encodes every
problem with `Qwen/Qwen3.5-4B` in bfloat16 on the CPU (several CPU-hours; the 8.8 GB checkpoint goes under
`$AIMO_DOWNLOADS/hf_models`) and caches the result in `results/cache/hidden/`; `cv.py --suite level2` and `--suite
level3` and `nested_select.py` then run. The transfer probe uses `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` at revision
`6e8885a6ff5c1dc5201574c8fd700323f23c25fa`. `experiments/mac_features/scripts/hidden_states.py --model-id
deepseek-ai/DeepSeek-R1-0528-Qwen3-8B --layer-stride 4` formats each problem with the organisers' user-only chat
template, truncates it to at most 2048 prompt tokens, runs one bfloat16 forward pass without a key-value cache and stores,
for every fourth entry of the hidden-state tuple (entry 0 is the embedding output), the last-prompt-token state and the
mean over prompt tokens in float16; the probe reads the mean-pooled entry 16. The script expects the folder layout in
`experiments/mac_features/scripts/common.py` and the organisers' `getting-started` kit on the Python path. On that
machine the Qwen encoder was at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The layer choices and revisions
actually used are in `experiments/mac_features/hidden/*/layers.json`. Other hardware gives small numerical differences.

## What is not included, and why

The organisers' datasets, the MATH problems and the private-validation data are not ours to redistribute; the step above
downloads the public ones. The model generations on the second machine (and the feature files that embed excerpts of
them) are not included because they reproduce third-party problem texts. The hidden-state arrays are not released, as
the report says. Run logs are not included because they repeat the result files and record machine-specific paths.
Our internal working notes, drafts, simulated reviews and earlier builds of the report are not included.

## Codabench runs

The submitted archives were scored on the organisers' private validation sets in Codabench competition 16180: run
1010372 on the Main Track (`aimo_main.zip`, 13 of 21 correct) and run 1010376 on the Small Models Track (`aimo_small.zip`,
8 of 14 correct). On the board these runs are listed under their parent uploads, 1010371 and 1010374.

## Citation

```
@misc{sirivara2026fragility,
  title  = {Fragility Lives Mostly in the Problem: Problem-Level Signal and Negative Results in Predicting
            Reasoning Robustness on Advanced Math Problems},
  author = {Sirivara, Neel},
  year   = {2026},
  note   = {Report for the AIMO Interpretability Challenge, NeurIPS 2026},
  url    = {https://github.com/neelsirivara/neurips2026-aimo-interp}
}
```

## License

Our code and records are under the MIT license (`LICENSE`). The organisers' data, the MATH problems and the NeurIPS
style file keep their own terms; `LICENSE` lists what that covers. The code was written with an AI coding assistant, as
the report's AI Use Statement describes.
