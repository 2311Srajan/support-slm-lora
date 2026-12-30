#!/usr/bin/env bash
# Trains DistilBERT + LoRA with the casual, Marathi and Tamil tickets on seeds 1 to 5, then scores it
# against the models from run_seeds.sh. Settings are the same as there. Finished runs are kept.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-$PWD/.venv/bin/python}"
[ -x "$PY" ] || { echo "Run run.sh first to create .venv, or set PYTHON"; exit 1; }
[ -f .seed_runs/encoder_casual_5/done ] || { echo "Run run_seeds.sh first"; exit 1; }
export PY OMP_NUM_THREADS="${THREADS:-2}" TOKENIZERS_PARALLELISM=false

one() {
  dir=.seed_runs/encoder_regional_$1
  [ -f "$dir/done" ] && { echo "seed $1: already done"; return; }
  mkdir -p "$dir"
  cp -R common.py train_encoder.py data "$dir/"
  cd "$dir"
  echo "seed $1: started"
  "$PY" train_encoder.py --regional --seed "$1" --out adapter_encoder_regional > log.txt 2>&1 \
    || { echo "seed $1: FAILED, see $dir/log.txt"; return 1; }
  touch done
  echo "seed $1: finished"
}
export -f one

printf '%s\n' 1 2 3 4 5 | xargs -P "${JOBS:-2}" -L 1 bash -c 'one "$0"'
"$PY" regional.py
