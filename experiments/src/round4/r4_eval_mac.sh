#!/bin/bash
# Run the round-4 evaluation on the Mac (CPU, <= 4 threads) against the current records.
set -u
M="$HOME/neurips/aimo/r4eval/aimo_interp/experiments"
cp "$HOME"/neurips/aimo/r4/out/*__t512.jsonl "$M/results/round4/raw/"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
cd "$M/src" && "$HOME/neurips/mlenv/bin/python" round4/r4_eval.py "$@" > "$HOME/neurips/logs/aimo_r4_eval.log" 2>&1
echo "EVAL_DONE rc=$?" >> "$HOME/neurips/logs/aimo_r4_eval.log"
