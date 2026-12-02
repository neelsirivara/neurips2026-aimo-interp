#!/bin/bash
# Pull the round-4 Mac records and logs into experiments/results/round4/ (raw/ and logs/).
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
R4="$HERE/../../results/round4"
mkdir -p "$R4/raw" "$R4/logs"
scp -q 'mac:~/neurips/aimo/r4/out/*__t512.jsonl' "$R4/raw/"
scp -q 'mac:~/neurips/logs/aimo_r4_*.log' "$R4/logs/"
wc -l "$R4"/raw/*.jsonl
