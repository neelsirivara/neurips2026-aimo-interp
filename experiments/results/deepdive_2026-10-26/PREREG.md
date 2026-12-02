# Deep-dive check (2026-10-26, written before the run)

**Question.** The organisers reportedly rebuilt the hidden validation and test sets (v8, 2026-09-16) so that labels are
balanced per problem and per model. The shipped model is a function of the problem text only, so it cannot separate two
models on the same problem. The cheapest model-aware change is to add per-configuration intercepts (one-hot
`domain|model_id|effort` dummies) to the shipped spec.

**Candidate C1.** The shipped spec `L1c_tfidf4000_train+sf_C30` (char 2-4-gram TF-IDF, 4000 features, train + sample-full
rows with the all-type max label, C = 30, balanced class weights) with `intercepts=True` (group_scale 1.0). Nothing else
changes.

**Incumbent.** The shipped spec. Its stored numbers are train LOFO balanced accuracy 79.8 and val-sample
leave-one-val-family-out accuracy 41.7 (`cv_level1c.json`). Both arms are re-run here with the same code and seed so the
comparison is like for like.

**Rule (the rule of rounds 2 and 3, unchanged).** C1 becomes a candidate bundle only if:
1. its train LOFO balanced accuracy (80 rows, 27 families) is not below the incumbent's;
2. its val-sample leave-one-val-family-out accuracy (24 rows) is not below the incumbent's;
3. it is strictly better on at least one of the two.

Point estimates decide, as in rounds 2 and 3. If C1 fails, no bundle is built.

**Stated before the run.**
- Check 2 is confounded. The frontier-model groups in val-sample receive intercepts learned from sample-full rows of the
  same models on other problems, so check 2 can pass on model priors that never occur in the competition.
- The competition-config subset of val-sample is reported for description only and does not gate: `gpt-oss-120b:low`
  (7 rows) and `qwen3-8b:low` = DeepSeek (1 row).
- Neither check measures the within-problem contrast that the v8 sets reward. `train-main-v2` has 1 mixed-label problem
  out of 16 with two or more labelled rows. Passing is necessary, not sufficient.

Compute: laptop, 1 thread, no model loaded. Outputs go to this folder only.
