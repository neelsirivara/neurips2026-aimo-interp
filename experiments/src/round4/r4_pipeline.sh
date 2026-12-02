#!/bin/bash
# Round 4 Mac pipeline (resumable): DeepSeek MATH, then each model's own AIMO training problems,
# then all 36 AIMO training problems per model. <= 6 CPU threads; logs in ~/neurips/logs/aimo_r4_*.log
set -u
PY="$HOME/neurips/mlenv/bin/python"
R4="$HOME/neurips/aimo/r4"
L="$HOME/neurips/logs"
export HF_HOME="$HOME/neurips/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
cd "$R4" || exit 1
plog() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$L/aimo_r4_pipeline.log"; }
run() {  # model set gen_batch force_batch
  local s; s=$(echo "$1" | sed -e 's#[^A-Za-z0-9._-]#_#g')
  if [ -f "$R4/PAUSE" ]; then plog "PAUSE file present; skipping $1 $2"; return; fi
  plog "RUN start $1 set=$2 gb=$3 fb=$4"
  "$PY" r4_mac_run.py --model-id "$1" --set "$2" --t-max 512 --checkpoints 0,128,512 --gen-batch "$3" --force-batch "$4" --threads 6 >> "$L/aimo_r4_${s}.log" 2>&1
  plog "RUN end   $1 set=$2 rc=$? rows=$(cat "$R4"/out/${s}__$2__t512.jsonl 2>/dev/null | wc -l)"
}
DS="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"; QW="Qwen/Qwen3.5-4B"; SK="Skywork/Skywork-OR1-Math-7B"; OL="allenai/Olmo-3-7B-Think"
plog "PIPELINE start"
run "$DS" math 21 21
run "$QW" aimo_own 21 21
run "$SK" aimo_own 21 21
run "$DS" aimo_own 21 21
run "$OL" aimo_own 14 14
run "$QW" aimo_all 21 21
run "$SK" aimo_all 21 21
run "$DS" aimo_all 21 21
run "$OL" aimo_all 14 14
plog "PIPELINE_DONE"
