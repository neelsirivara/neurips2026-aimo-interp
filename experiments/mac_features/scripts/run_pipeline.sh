#!/bin/bash
# Resumable round-robin generation pipeline for the Mac (bash; run with nohup).
#   MAXTOK   max_new_tokens (default 4096)
#   BS       batch size (default 2)
#   SLICE_S  per-(model,bucket-set) time slice in seconds before moving to the next model (default 5400)
#   PASSES   number of round-robin passes (default 8)
# Each gen_features.py call is itself resumable and exits immediately when nothing is left to do.
set -u
PY="$HOME/neurips/mlenv/bin/python"
W="$HOME/neurips/aimo/work"
L="$HOME/neurips/logs"
DL="$L/download_models.log"
export HF_HOME="$HOME/neurips/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MAXTOK="${MAXTOK:-4096}"
BS="${BS:-2}"
SLICE_S="${SLICE_S:-5400}"
PASSES="${PASSES:-8}"
MODELS=("Qwen/Qwen3.5-4B" "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B" "Skywork/Skywork-OR1-Math-7B" "allenai/Olmo-3-7B-Think")
cd "$W" || exit 1

sid() { echo "$1" | sed -e 's#[^A-Za-z0-9._-]#_#g'; }
plog() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$L/pipeline.log"; }
wait_model() {
  until grep -q "done $1 " "$DL"; do plog "waiting for download of $1"; sleep 60; done
}
cfg_get() {  # key default  -- hot-reloadable settings from bs.json (edited while the pipeline runs)
  "$PY" -c "import json,sys; d=json.load(open('bs.json')) if __import__('os').path.exists('bs.json') else {}; print(d.get(sys.argv[1], sys.argv[2]))" "$1" "$2"
}
run_gen() {  # model buckets
  local m="$1" b="$2" s dl bs slice maxtok rc
  s="$(sid "$m")"
  wait_model "$m"
  bs="$(cfg_get "$s" "$BS")"
  slice="$(cfg_get slice_s "$SLICE_S")"
  maxtok="$(cfg_get max_new_tokens "$MAXTOK")"
  if [ "$(cfg_get pause 0)" = "1" ]; then plog "paused via bs.json; skipping $m"; return; fi
  dl=$(( $(date +%s) + slice ))
  plog "GEN start model=$m buckets=$b maxtok=$maxtok bs=$bs slice=${slice}s"
  "$PY" gen_features.py --model-id "$m" --buckets "$b" --max-new-tokens "$maxtok" --batch-size "$bs" \
      --deadline-epoch "$dl" >> "$L/gen_$s.log" 2>&1
  rc=$?
  plog "GEN end   model=$m buckets=$b rc=$rc $(grep -c '"problem_id"' "$W/features/$s.jsonl" 2>/dev/null || echo 0) rows in features/$s.jsonl"
}

plog "PIPELINE start MAXTOK=$MAXTOK BS=$BS SLICE_S=$SLICE_S PASSES=$PASSES"
for p in $(seq 1 "$PASSES"); do
  plog "PASS $p"
  for m in "${MODELS[@]}"; do run_gen "$m" 0,1,2; done
  run_gen "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B" 3
done
# lowest priority: MATH problems for the models without MATH labels
for p in 1 2 3; do
  for m in "Qwen/Qwen3.5-4B" "Skywork/Skywork-OR1-Math-7B" "allenai/Olmo-3-7B-Think"; do run_gen "$m" 3; done
done
plog "PIPELINE_DONE"
