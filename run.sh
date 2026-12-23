#!/usr/bin/env bash
# Trains and compares everything. Safe to run again: Gemini continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Needs Python 3.10 or newer: https://www.python.org/downloads/"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
[ -f data/train.jsonl ] || python prepare_data.py
python -m pytest -q tests
python evaluate.py tfidf
python evaluate.py tfidf_casual
[ -f adapter_encoder/adapter_config.json ] || python train_encoder.py
python evaluate.py encoder
[ -f adapter_encoder_casual/adapter_config.json ] || python train_encoder.py --casual --out adapter_encoder_casual
python evaluate.py encoder_casual
python evaluate.py base
[ -f adapter/adapter_config.json ] || python train_lora.py
python evaluate.py lora
if [ -n "${GEMINI_API_KEY:-${GOOGLE_API_KEY:-}}" ]; then
  python evaluate.py gemini --pause 5
else
  echo "No GEMINI_API_KEY set, so Gemini was skipped."
fi
python compare.py
