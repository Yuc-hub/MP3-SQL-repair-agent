#!/bin/sh
set -eu
: "${MP3_BASE_MODEL:?Set the pinned local Qwen base model path}"
export PYTHONPATH="$PWD/submission:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset MP3_INIT_ADAPTER MP3_REPAIR_DATA MP3_VERIFIED_TEACHING MP3_REVIEW_TRAIN_ROOT MP3_BALANCE_REVIEW
test ! -e outputs/retrained-base
test ! -e outputs/retrained-final
EPOCHS=3 RANK=16 MP3_LORA_LR=0.0002 OUT=outputs/retrained-base python -u lora/train_full.py > outputs/retrained-base.log 2>&1
MP3_INIT_ADAPTER=outputs/retrained-base/ep2 MP3_VERIFIED_TEACHING=training/verified-teaching.jsonl EPOCHS=3 RANK=16 MP3_LORA_LR=0.00005 OUT=outputs/retrained-final python -u lora/train_full.py > outputs/retrained-final.log 2>&1
