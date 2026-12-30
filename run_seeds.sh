#!/usr/bin/env bash
# Trains both DistilBERT + LoRA systems on seeds 1 to 5 (10 models) and writes reports/seeds.md.
# Only the seed changes. Each run uses its own copy of the code and data in .seed_runs/, so the
# published seed 7 adapters and reports are not touched. Safe to run again: finished runs are kept.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-$PWD/.venv/bin/python}"
[ -x "$PY" ] || { echo "Run run.sh first to create .venv, or set PYTHON"; exit 1; }
export PY OMP_NUM_THREADS="${THREADS:-2}" TOKENIZERS_PARALLELISM=false

one() {
  system=$1 seed=$2 dir=.seed_runs/$1_$2
  [ -f "$dir/done" ] && { echo "$system seed $seed: already done"; return; }
  mkdir -p "$dir"
  cp -R common.py train_encoder.py train_lora.py evaluate.py data "$dir/"
  cd "$dir"
  if [ "$system" = encoder_casual ]; then
    set -- --casual --out adapter_encoder_casual
  else
    set -- --out adapter_encoder
  fi
  echo "$system seed $seed: started"
  { "$PY" train_encoder.py --seed "$seed" "$@" && "$PY" evaluate.py "$system"; } > log.txt 2>&1 \
    || { echo "$system seed $seed: FAILED, see $dir/log.txt"; return 1; }
  touch done
  echo "$system seed $seed: finished"
}
export -f one

for seed in 1 2 3 4 5; do echo "encoder $seed"; echo "encoder_casual $seed"; done |
  xargs -P "${JOBS:-2}" -L 1 bash -c 'one "$0" "$1"'
"$PY" seeds.py
