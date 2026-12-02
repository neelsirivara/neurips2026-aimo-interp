# Round 4 pre-registration -- perturbation consistency under budget forcing

Written 2026-10-23 ~21:00 PDT, **before any consistency feature was compared with a label**. At the time
of writing, the only consistency outputs that existed were two smoke-test problems and a 6-problem
throughput test (DeepSeek on MATH; inspected for format/timing only, never joined with labels). Seeds:
`SEED = 20261021` for all evaluation code (cluster bootstrap, 2000 resamples, 95% percentile CIs, as in
rounds 1-3); generation is greedy (`torch.manual_seed(0)` set anyway).

## Idea

The label is behavioural (accuracy drop under meaning-preserving perturbations), so measure behaviour:
run the judged model on the original problem and on K rule-generated, answer-preserving perturbations,
force an answer after a short reasoning prefix (budget forcing, s1 arXiv:2501.19393), and measure how
much the forced answers and their probabilities move. No ground truth answer is used.

## Protocol (code: `experiments/src/aimo_robust/{perturb,consistency}.py`, runner `src/round4/r4_mac_run.py`)

1. Perturbations (`perturb.make_variants`, stdlib only, seeded from the problem text): original +
   `rename` (person names -> other names; else one free lower-case math variable -> unused letter; else one
   everyday noun; else one upper-case math letter), `distract_pre` (irrelevant sentence with a number,
   prepended), `distract_mid` (a different one, before the last sentence not inside quoted speech),
   `typos` (adjacent-letter swaps in 1-4 words of >= 5 letters outside math), `rephrase` (one phrase
   template per text segment, e.g. Find <-> Determine; else a neutral lead-in), `format` (`$..$` -> `\(..\)`,
   "Problem:" header). K = 6. A variant identical to the original is dropped from the features
   (greedy decoding would agree trivially).
2. Judged model: bf16, greedy, organisers' user-only chat template, thinking block opened explicitly
   (`<think>\n` appended where the template does not), tokenizer `PreTrainedTokenizerFast` first (the
   organisers' loader; `AutoTokenizer` mis-tokenises DeepSeek-R1-0528-Qwen3-8B whitespace on transformers 5.20).
3. Budget: `t_max = 512` greedy reasoning tokens per variant; checkpoints `b in {0, 128, 512}`
   (b = 0 is the zero-reasoning variant). At each checkpoint the reasoning is cut at b tokens (or at the
   model's own `</think>`), `"\n</think>\n\nThe final answer is $\boxed{"` is appended and up to 24 answer
   tokens are decoded greedily; the answer is the text up to the matching `}`.
4. The original's forced answer (+ `}$`) is also scored teacher-forced under every variant's context.
5. Features per checkpoint b (`consistency.problem_features`, 9 per checkpoint): `agree` (share of
   variants whose normalised answer equals the original's; rename variables mapped back), `pair_agree`,
   `maj_share`, `lp_orig` (mean log-prob of the original answer in its own context), `ent0_orig` (entropy
   of the first answer token), `dlp` (mean over variants of the teacher-forced log-prob of the original
   answer minus `lp_orig`), `p0_orig`, `finished`, `closed`.

## Pre-registered scores (nothing else is eligible to ship)

- **S1 (no fitting):** `c512_agree` (higher = robust). `c0_agree` and `c128_agree` reported descriptively.
- **CONS (fitted):** StandardScaler -> L2 logistic (C = 0.1, class_weight balanced, lbfgs) on the 6
  features {`c0_agree`, `c128_agree`, `c512_agree`, `c512_maj_share`, `c512_lp_orig`, `c512_dlp`}; median
  imputation (training fold) for NaN. Decision at logit >= 0.
- **CONS-0 (cheapest, secondary):** same estimator on {`c0_agree`, `c0_maj_share`, `c0_lp_orig`, `c0_dlp`}.
- **COMBINED (the ship candidate):** stacked L2 logistic (C = 0.1, balanced) on [text-model logit, the 6
  CONS features], everything standardised on the training fold.

## Evaluation

E1 -- DeepSeek-R1-0528-Qwen3-8B on the 137 MATH problems (labels `qwen3-8b:low`, robust 36 / 137).
Leave-one-problem-out; bootstrap over problems. Arms on the same rows: (a) prompt length (model-free
`len` block, 3 columns, same logistic); (b) in-domain text model = the shipped spec (char 2-4 TF-IDF
4000, C = 30, balanced) fitted LOPO on the MATH rows; (c) S1; (d) CONS; (e) CONS-0; (f) COMBINED with the
text logit of training rows from an inner 10-fold CV (fixed seed) and the test row's from the outer fit.
Paired bootstrap differences (d)-(a), (d)-(b), (f)-(b) for AUROC and balanced accuracy; McNemar.

E2 -- competition rows, small models: the 43 labelled `train-main-v2` rows of Qwen3.5-4B (12),
Skywork-OR1-Math-7B (12), Olmo-3-7B-Think (9), DeepSeek-R1-0528-Qwen3-8B (10), each row's features computed
with ITS OWN model. Leave-one-family-out (the round 1-3 families), cluster bootstrap over families.
Arms: (a) the shipped text model `L1c_tfidf4000_train+sf_C30`, its existing LOFO OOF scores restricted to
these rows; (b) S1 (no fitting); (c) CONS fitted LOFO on the other families' small-model rows;
(c') CONS-MATH: CONS fitted on DeepSeek MATH (E1 data) only, applied zero-shot (no AIMO label used);
(d) COMBINED, nested LOFO: for every outer family F the text logits of the training rows come from an
inner LOFO over the remaining families (text model refitted on train+sf without F and without the inner
family; same spec), the held-out rows get the outer LOFO text score, and the stacker is fitted on the
small-model rows without F. Also reported on all 80 rows with the gpt-oss rows scored by the text model in
both arms (the bundle would do exactly that).

## Ship rule (fixed now)

COMBINED is integrated into `solution.py` (small models only; gpt-oss-120b keeps the text model; time
guard + full fallback) **only if** on E2 its balanced accuracy beats the shipped text model with the
paired cluster-bootstrap CI of the difference excluding zero, **or** it is not worse there and better
on the val sample. The val sample has no labelled small-model rows except one `qwen3-8b:low` row, so the
second branch cannot be evaluated and the first branch is the operative rule. Otherwise nothing ships and
the result is reported as measured, including a negative one.

## Runtime feasibility (reported regardless of the decision)

Worker: 1x RTX PRO 6000 (96 GB), 3,600 s for all models and problems, HF transformers 5.13, no vLLM.
Estimate = (sequences x tokens) / measured or bandwidth-scaled throughput with batching (all 7 variants
of all ~30 problems of one model in one or two generation batches), plus forced-answer passes, plus
load. Guard design: per model, check elapsed time before starting; a share of the remaining budget per
model; problems without features fall back to the text model. gpt-oss-120b: text model by default.

## Compute plan (Mac, MPS; <= 6 CPU threads; resumable per (model, problem))

A. DeepSeek, 137 MATH problems (E1). B. the 4 models on their own AIMO training problems (E2: 49 pairs,
43 labelled). C. if time allows, all 36 AIMO problems per model (diagnostic: a problem-level "panel"
consistency for the gpt-oss rows, never shipped). Deviations from this file are logged in
`results/round4/DEVIATIONS.md` with the reason.
