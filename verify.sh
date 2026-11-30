#!/bin/sh
set -eu
cd /mnt/f/MP3/MP3_SQL_student_package
. /opt/mp3-lora-venv/bin/activate
d=/mnt/f/MP3/submission-ready-190
export PYTHONPATH="$d/source/submission:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export MP3_BASE_MODEL="$PWD/local-models/qwen" MP3_ADAPTER_DIR="$d/adapter-check"
export MP3_MODEL_DEVICE=cuda MP3_MODEL_LOG="$d/source/outputs/ablation-no-model-repair-gen.jsonl"
python -m mp3_sql.predict --split validation --workers 1 --method "$d/source/submission/grounded_agent.py" --checkpoint "$d/source/experiments/no-model-repair.json" --output "$d/source/outputs/ablation-no-model-repair.json" > "$d/verify.log" 2>&1
python -m mp3_sql.score --split validation --predictions "$d/source/outputs/ablation-no-model-repair.json" --output "$d/source/outputs/ablation-no-model-repair-score.json" >> "$d/verify.log" 2>&1
export MP3_MODEL_DEVICE=cpu MP3_MODEL_LOG="$d/source/outputs/test-gen.jsonl"
python "$d/measure.py" "$d" >> "$d/verify.log" 2>&1
