#!/bin/bash
# Stage 3 for all four models (waits for each download), resumable.
set -u
PY="$HOME/neurips/mlenv/bin/python"
W="$HOME/neurips/aimo/work"
L="$HOME/neurips/logs"
DL="$L/download_models.log"
export HF_HOME="$HOME/neurips/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MODELS=("Qwen/Qwen3.5-4B" "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B" "Skywork/Skywork-OR1-Math-7B" "allenai/Olmo-3-7B-Think")
cd "$W" || exit 1
sid() { echo "$1" | sed -e 's#[^A-Za-z0-9._-]#_#g'; }
for m in "${MODELS[@]}"; do
  until grep -q "done $m " "$DL"; do echo "$(date) waiting for $m"; sleep 60; done
  s="$(sid "$m")"
  echo "$(date) HIDDEN start $m"
  "$PY" hidden_states.py --model-id "$m" --layer-stride 4 >> "$L/hidden_$s.log" 2>&1
  echo "$(date) HIDDEN end $m rc=$?"
done
echo "$(date) HIDDEN_ALL_DONE"
