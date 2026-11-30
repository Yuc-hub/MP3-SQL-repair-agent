#!/bin/sh
set -eu
split=${1:-test}
output=${2:-outputs/reproduction-test}
config=${3:-experiments/grounded.json}
: "${MP3_BASE_MODEL:?Set the local Qwen base path}"
: "${MP3_ADAPTER_DIR:?Set the extracted adapter path}"
export PYTHONPATH="$PWD/submission:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MP3_MODEL_DEVICE="${MP3_MODEL_DEVICE:-cpu}" MP3_MODEL_LOG="$output-gen.jsonl"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$(dirname "$output")"
test ! -e "$MP3_MODEL_LOG"
python experiments/measure.py "$split" "$output" "$config"
