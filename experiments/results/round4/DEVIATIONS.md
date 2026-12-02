# Round 4 deviations from PREREG.md

All entries below were made **before any consistency feature had been compared with a label**.

1. **Teacher-forced continuation (2026-10-23 ~20:52 PDT, before the main launch).** PREREG item 4 says the
   original's forced answer is scored "+ `}$`". A smoke test on the three other models showed that the
   terminator tokenises differently per model (`}`, `}$`, `}$.`), which put a model-dependent penalty on the
   score (Skywork / Qwen3.5-4B: mean log-prob -0.9 generated vs -1.7 / -1.5 teacher-forced for the same answer). The
   continuation is now the answer content only (`consistency.CLOSE = ""`), so `lp_orig` and `dlp` compare the
   same token sequence across contexts. Nothing else in the feature definitions changed.

2. **Perturbation generator v2 (2026-10-23 ~21:00 PDT, 15 MATH problems finished).** Reading the diffs of the
   36 AIMO training problems revealed three implementation bugs that could change the answer of a variant:
   (a) the variable rename also renamed the column specification of `\begin{array}{|c|c|...}`; (b) a letter was
   renamed where it stood alone but not where it was part of a letter run (`ABC`, `xy`), which changes the
   problem; (c) a typo could turn a number word into another word ("three" -> "there"). A fourth bug made the
   everyday-noun fallback of `rename` a no-op (a regex word boundary had been written as a backspace character).
   Fixes: array/tabular column specs are protected; a letter is renamed only if it never occurs inside a letter
   run (the same holds for the target letter); number and ordinal words are never typo'd; the noun regex uses
   `\b`. 40 of the 178 problems get different variants (18 MATH, 22 AIMO/val/sf; families `rename` 28, `typos` 17).
   The pipeline was stopped, the records of changed problems dropped (none of the 15 finished MATH problems was
   affected, so all 15 were kept: their variants are byte-identical under v2), and the pipeline restarted with v2.
   The old generator is not used for any reported number.

3. **Perturbation generator v3 (2026-10-23 ~21:05 PDT).** The v2 diff review found the reverse of bug (c): a swap
   inside "there" produced "three". A swap whose result is a number / ordinal word is now skipped. This changes the
   variants of 2 problems, both sample-full problems that are neither MATH nor competition-training problems, so the
   running DeepSeek MATH job (v2 in memory) is unaffected; every later job starts a new process and loads v3.
   v1 -> v3: 41 of 178 problems differ (18 MATH, none of them among the 15 records kept from the v1 run).

## Round 4 resume (2026-10-26), E2 -- written before any E2 consistency feature was compared with a label

4. **E2 runs on 42 of the 43 pre-registered labelled rows (Olmo-3-7B-Think: 8 of its 10 problems).** The Mac
   rebooted at ~22:38 PDT 2026-10-23 during the Olmo `aimo_own` job, after 4 of its 5 generation units (2 problems
   each) had been written; all four E2 files end in a complete JSON line (Qwen3.5-4B 14, Skywork-OR1-Math-7B 15,
   DeepSeek-R1-0528-Qwen3-8B 10, Olmo 8 records; no torn line). On 2026-10-26 11:04 PDT the remaining Olmo unit was
   restarted alone under `~/neurips/GPU_LOCK` (owner `aimo_r4_olmo`; wrapper `~/neurips/aimo/r4/r4_olmo_finish.sh`; the
   diagnostic `aimo_all` runs were not started). The coordinator stopped it at 11:05 PDT (SIGTERM, rc 143) because Mac
   free memory fell to 15% within ~50 s of loading (Olmo's full-attention KV cache took ~30 GB in earlier runs; the Mac
   had already panicked once from memory overload), and the compute policy was tightened the same day to <= 16 GB peak
   and 4B-class models only, which excludes Olmo-7B. No further GPU work is done for this round. The killed process wrote
   nothing: the Olmo file is byte-identical to the backup taken before the restart (sha256 `b3bad33a1d62...`).
   Consequence: one labelled row has no features -- Olmo-3-7B-Think on problem `b93905359e1ad28d` (family 122; its
   label was seen when the missing row was identified, no feature was involved) -- plus one unlabelled Olmo problem
   (`4b85dfb90ce0313a`). `r4_eval.py` is run unchanged: it evaluates the rows that have features (`has_cons`), so E2 has
   42 rows; in the 80-row view the missing row keeps the text score in both arms, which is also what the bundle would do
   for a problem without features (text-score fallback). The pre-registered rule is applied to these 42 rows as written.

5. **Diagnostic panel (`aimo_all`, PREREG compute plan C, "if time allows") not run.** `panel_gptoss_diagnostic` in
   `r4_eval.json` is therefore computed from the own-problem records only (fewer models per problem than planned); it is
   descriptive, never shipped, and not part of the rule.

6. **Evaluation date / host.** The E2 records are the original 2026-10-23 generations (nothing regenerated). The full
   evaluation (`r4_eval.py`, unchanged since 2026-10-23; same code, data and shipped OOF file on both machines, checked by
   sha256) is run on 2026-10-26 on the Mac CPU (4 threads, no model loaded) as in `r4_eval_mac.sh`, so that the E1
   block can be checked for value equality (all fields except the wall-clock `seconds`) against `r4_eval_e1.json`
   written there on 2026-10-23.
