#!/bin/bash
# Re-ordered resumable pipeline: waits for any running gen_features.py to finish, then alternates
# DeepSeek-MATH (137 labelled problems; the only large labelled set) with Olmo's AIMO problems, with
# no-op passes over the already-finished models. Settings hot-reload from bs.json (see run_pipeline.sh).
set -u
PY="$HOME/neurips/mlenv/bin/python"
W="$HOME/neurips/aimo/work"
L="$HOME/neurips/logs"
DL="$L/download_models.log"
export HF_HOME="$HOME/neurips/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MAXTOK="${MAXTOK:-4096}"
BS="${BS:-4}"
SLICE_S="${SLICE_S:-4500}"
PASSES="${PASSES:-8}"
cd "$W" || exit 1

sid() { echo "$1" | sed -e 's#[^A-Za-z0-9._-]#_#g'; }
plog() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$L/pipeline.log"; }
cfg_get() {
  "$PY" -c "import json,sys,os; d=json.load(open('bs.json')) if os.path.exists('bs.json') else {}; print(d.get(sys.argv[1], sys.argv[2]))" "$1" "$2"
}
wait_model() { until grep -q "done $1 " "$DL"; do plog "waiting for download of $1"; sleep 60; done; }
run_gen() {  # model buckets
  local m="$1" b="$2" s dl bs slice maxtok rc
  s="$(sid "$m")"
  wait_model "$m"
  bs="$(cfg_get "$s" "$BS")"
  slice="$(cfg_get slice_s "$SLICE_S")"
  maxtok="$(cfg_get max_new_tokens "$MAXTOK")"
  if [ "$(cfg_get pause 0)" = "1" ]; then plog "paused via bs.json; skipping $m"; return; fi
  if [ "$(cfg_get "skip_$s" 0)" = "1" ]; then plog "skip_$s set in bs.json; skipping $m"; return; fi
  dl=$(( $(date +%s) + slice ))
  plog "GEN start model=$m buckets=$b maxtok=$maxtok bs=$bs slice=${slice}s"
  "$PY" gen_features.py --model-id "$m" --buckets "$b" --max-new-tokens "$maxtok" --batch-size "$bs" \
      --deadline-epoch "$dl" >> "$L/gen_$s.log" 2>&1
  rc=$?
  plog "GEN end   model=$m buckets=$b rc=$rc $(grep -c '"problem_id"' "$W/features/$s.jsonl" 2>/dev/null || echo 0) rows in features/$s.jsonl"
}

plog "PIPELINE2 start (waiting for any running gen_features.py)"
while pgrep -f "gen_features.py" > /dev/null; do sleep 30; done
plog "PIPELINE2 no generation running; proceeding"
DS="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
OL="allenai/Olmo-3-7B-Think"
run_gen "Skywork/Skywork-OR1-Math-7B" 0,1,2   # finish any remainder (no-op if done)
for p in $(seq 1 "$PASSES"); do
  plog "PASS2 $p"
  run_gen "$DS" 3
  run_gen "$OL" 0,1,2
  run_gen "Qwen/Qwen3.5-4B" 0,1,2
  run_gen "Skywork/Skywork-OR1-Math-7B" 0,1,2
done
for p in 1 2 3; do
  for m in "Qwen/Qwen3.5-4B" "Skywork/Skywork-OR1-Math-7B" "$OL"; do run_gen "$m" 3; done
done
plog "PIPELINE2_DONE"
