# Round 3 pre-registration (written 2026-10-23 ~08:00 PDT, before any new result was computed)

Builder: integration round for the AIMO Interpretability Challenge entry. Inputs available when
these rules were fixed: everything in `STATUS.md` (iterations 1-2), the Mac deliverables in
`experiments/mac_features/` (hidden states for 4 models x 178 problems, DeepSeek MATH probe
findings, prompt-length confound), and one label-free descriptive check made while writing this
file: a model-free token proxy (count of letter runs + single digits + single non-space symbols
on the whitespace-normalised text) correlates with the DeepSeek-R1-0528-Qwen3-8B prompt token
count at Pearson 0.991 on log scale (0.998 raw; residual sd 5.5 tokens; 178 problems), and
0.990 with the Qwen3.5-4B count. Consequently no tokenizer is shipped; the proxy is the length
feature. Seeds: `SEED = 20261021` everywhere; cluster bootstrap over problem families, 2000
resamples, 95% percentile CIs, as in rounds 1-2.

## A. Prompt length as an explicit Level-1 feature

Hypothesis under test: the shipped TF-IDF model (l2-normalised rows, sublinear tf) encodes problem
length only weakly, while length alone reached AUROC 0.70 on the DeepSeek MATH labels.

1. New feature block `len` (model-free, 3 columns, computed in `aimo_robust/textfeat.py`):
   `log(1 + chars)` of the whitespace-normalised statement, `log(1 + whitespace tokens)`,
   `log(1 + pieces)` with pieces = regex `[A-Za-z]+|\d|[^\sA-Za-z\d]` matches (the token proxy).
2. Pool extension (eligible to ship): feature sets {len, len+tfidf1000, len+tfidf4000} x the five
   training-row/label-rule settings of the 2026-10-22 pool x C in {0.3, 3, 30}, no per-configuration
   intercepts -> 45 new candidates named `L1c_len*`; the pool becomes 120 candidates. The hand block
   already contains log chars / log words, so `len+hand` combinations are not added.
3. Diagnostic only (never shipped): 30 candidates {lentok, lentok+tfidf4000} x 5 x 3 with the TRUE
   DeepSeek prompt-token count (from the Mac `index.jsonl`, organisers' user-only template) as a
   fourth length column, named `L1t_*`, plain LOFO. Purpose: quantify what the proxy loses.
4. Evaluation protocol unchanged from round 2: leave-one-family-out on the 80 labelled competition
   rows (27 families) and leave-one-val-family-out on the 24 val-sample rows, for every candidate.
5. Nested estimate of the selection procedure over the 120-candidate pool: the rule "max inner LOFO
   balanced accuracy, tie AUROC" applied inside each of the 27 outer folds. The inner tables of the 75
   old candidates are reused from `results/nested_level1/fold_*.json` (identical code path,
   deterministic solver); the 45 new candidates' inner tables are computed with the same functions.
   Output `cv_nested_level1.json` (120-pool); the 75-pool result is preserved as
   `cv_nested_level1_r2.json`.
6. Ship rule (identical to round 2, incumbent = the 2026-10-22 shipped candidate
   `L1c_tfidf4000_train+sf_C30`): the 120-pool winner (max LOFO balanced accuracy on the 80 rows, tie
   AUROC) replaces the incumbent iff it is not worse on train LOFO balanced accuracy AND not worse on
   val-sample leave-one-val-family-out accuracy, and strictly better on at least one. If the pool
   winner is the incumbent, nothing changes. Paired cluster-bootstrap difference and McNemar are
   reported either way. The decision-rule comparison (`decision_rules.py`) is re-run on the shipped
   candidate with its pre-stated rule (max train-OOF bal. acc. among rules not worse on val OOF acc.;
   ties keep `clamp_median_20_80`).

## B. Shared-encoder hidden-state probe: MATH -> AIMO transfer test

Hypothesis under test: a probe trained on DeepSeek mean-pooled hidden states with the 137 MATH labels
transfers to AIMO problems; the Mac could not test this (10 labelled DeepSeek AIMO rows).

1. Features: Mac float16 mean-pooled hidden states, organisers' user-only template ("user" variant),
   DeepSeek-R1-0528-Qwen3-8B, stored hidden_states indices {0,4,...,36}. Repeat with Qwen3.5-4B
   ({0,4,...,32}) as the shared encoder for the same DeepSeek labels.
2. Probe: StandardScaler -> PCA(k = min(32, n_train - 1)) -> L2 logistic regression (C = 0.1,
   class_weight balanced, lbfgs) -- the Mac protocol. Training set: the 137 MATH problems only.
3. Layer choice: among stored mid-layer indices {8, 12, 16, 20, 24, 28} (DeepSeek) / {8, 12, 16, 20, 24}
   (Qwen3.5-4B), the layer with the highest leave-one-problem-out AUROC on the MATH training set.
   No AIMO label is used for this choice. All layers are reported as a sensitivity row.
4. Test sets (the probe outputs one score per problem):
   T1  the 80 labelled competition rows (36 problems, 27 families, 7 configurations), per-row AUROC,
       balanced accuracy at p >= 0.5, accuracy, fraction predicted robust; cluster bootstrap over
       families.
   T1b the same rows with a per-configuration prevalence offset: for each held-out family, fit
       logit(y) = a * logit(p) + b_config on the other families' rows and predict the held-out rows.
   T1c problem level: 36 problems, label = majority of the labelled configurations (ties dropped).
   T1d the 10 DeepSeek rows alone (same model as the labels; reported with the n = 10 caveat).
   T2  the 24 labelled val-sample rows (8 problems, frontier models), per-row.
   T3  the 49 labelled sample-full rows with non-zero base accuracy (all-type max label), per-row.
5. Baselines on the same rows, same training set, same protocol: (B1) log DeepSeek prompt tokens
   alone (StandardScaler + balanced logistic); (B1p) the model-free proxy; (B2) the shipped Level 1's
   leave-one-family-out OOF scores on T1 and leave-one-val-family-out scores on T2 (in-domain, not
   zero-shot -- stated as such). Paired cluster-bootstrap differences probe - length and probe - L1
   for AUROC and balanced accuracy on T1.
6. Integration gate (all must hold, T1 per-row, DeepSeek encoder): (i) probe AUROC > shipped Level 1
   LOFO AUROC (point estimate); (ii) probe AUROC > length-baseline AUROC with the paired bootstrap
   CI of the difference excluding zero; (iii) probe val-sample (T2) accuracy at p >= 0.5 not below the
   shipped Level 1 leave-one-val-family-out accuracy. If the gate passes: a combined scorer
   (mean of the z-scored Level-1 logit and probe logit, z-scores from the training rows) is
   evaluated LOFO on the 80 rows and ships only under the Part-A ship rule; at evaluation time the
   bundle runs ONE DeepSeek forward pass per unique problem (local_files_only, device_map auto, bf16,
   output_hidden_states, mean over prompt tokens at the chosen layer), scores with PCA + logistic
   weights stored as plain JSON arrays, with a wall-clock guard and fallback to Level 1 on any
   exception. If the gate fails: nothing hidden-state ships; the result is reported as the transfer
   test the Mac could not run, with the length confound stated.
7. Runtime: estimated from the Mac `index.jsonl` per-problem forward-pass times and the organisers'
   worker description; a new Mac forward pass is run only if the gate passes.

## C. Cheap trace features (generation)

Default decision, fixed now: do NOT ship generation-based features. They are reconsidered only if
Part B ships AND leaves more than 1,500 s of the 3,600 s budget. Reasons recorded regardless: AUROC
0.66 on DeepSeek MATH vs 0.70 for prompt length alone (no gain), no AIMO transfer evidence, one
4,096-token batch per model (about 800 s for four models on the worker, batch-order sensitive),
MPS-vs-CUDA numerical shift of trace statistics, and a deterministic failure of the organisers'
feature code on 1 of 137 problems.

## D. Rebuild and reporting

`train_final.py` -> both bundles -> `local_eval.py` on train_cases (with and without encoder) and
val_sample, 2 runs each (determinism, coverage 1.0, 0 invalid) -> import-restriction check ->
`make_audit.py` / `make_macros.py` / `make_figures.py` -> `paper/main.pdf` with 0 `??` -> review pass 3
-> `STATUS.md` Round 3 with before/after numbers. Non-significant differences are reported as such.
