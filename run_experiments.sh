#!/usr/bin/env bash
# Run every experiment of the study (finished runs are skipped, so it can be restarted at any time).
# CPU models run in parallel with the GPU queue. Full run: several hours on an Apple M4.
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
mkdir -p results/logs
python src/download_data.py
python src/classical.py                      >> results/logs/classical.log 2>&1 &

# main results first, then ablations; a run that fails (GPU memory) is retried in the next pass
for pass in 1 2 3; do
  ok=1
  for stage in main ablation; do
    for model in roberta setfit; do
      python src/neural.py "$model" "$stage"  >> "results/logs/$model.log" 2>&1 || ok=0
    done
  done
  [ "$ok" = 1 ] && break
done
wait
echo "ALL EXPERIMENTS DONE"
