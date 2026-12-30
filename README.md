# LoRA fine-tuning and tool use for SQL repair

**DASE7506 · MP3** — When should a SQL repair agent call a language model? The agent checks the draft and cached hints, tries schema-based fixes, then asks a LoRA-tuned Qwen3-0.6B for alternatives when needed. It uses execution feedback to select a query within eight charged tool calls. The agent invoked the model on **32 of 240** public test tasks and passed **190 of 240 (79.17%)** across the full set.

## Reproduce the results

Use Linux and Python 3.12. The repository includes the [agent](source/submission/grounded_agent.py), [LoRA adapter](adapter-check/) and [saved predictions](source/outputs/test.json). You also need the **official DASE7506 MP3 student package** with `mp3_sql/`, the Spider-derived databases and the official scorer. These files are distributed separately by the course.

### 1. Score the saved predictions

This route requires neither a GPU nor the base model. Replace the package path below with the directory containing `mp3_sql/`. Use a fresh directory for this checkout.

```bash
git clone https://github.com/Yuc-hub/MP3-SQL-repair-agent.git
cd MP3-SQL-repair-agent
export REPO="$PWD"
export PACKAGE=/absolute/path/to/MP3_SQL_student_package
mkdir work
cp -R "$PACKAGE/mp3_sql" work/
cp -R source/. work/
cd work
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m mp3_sql.check_data
python -m mp3_sql.score --split test \
  --predictions outputs/test.json --output outputs/replayed-score.json
```

Compare `correct`, `n` and `mean_tool_calls` with [test-score.json](test-score.json). The scorer replays the recorded tool calls and checks each final query on three database instances.

### 2. Generate new predictions

Continue from `work/` with the same shell and environment. Install dependencies and fetch the [pinned base model](source/training/base-provenance.json) before running offline.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-model.txt
export MP3_BASE_MODEL="$PWD/qwen"
export MP3_ADAPTER_DIR="$REPO/adapter-check"
export MP3_MODEL_DEVICE=cpu
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir=os.environ["MP3_BASE_MODEL"],
    allow_patterns=["*.json", "model.safetensors"],
)
PY
sh experiments/evaluate.sh test outputs/reproduced-test
```

The [evaluation script](source/experiments/evaluate.sh) writes new predictions, a generation log, timing data and `outputs/reproduced-test-score.json`. Choose a new output prefix on subsequent runs. The [report](report.md) describes GPU training and validation ablations.

## Task and approach

Each task supplies a question, a draft SQL query and one example result. A query can match that example by accident, particularly when the result is empty. The agent has up to **eight charged tool calls** to find a repair.

1. **Check the draft and hints.** Execute the draft and distinct cached suggestions. Rank checked candidates by example agreement, execution success, output shape and other cues.
2. **Repair with the schema.** Use SQLGlot and schema information to revise joins, projections, grouping and ordering. Recheck suspicious join keys even if a query matched the example.
3. **Generate alternatives when needed.** Give Qwen the schema, question, draft and failed check. Filter four beam candidates and test promising repairs through the read-only executor. If the model produces no verified improvement, retain the checked rule-based choice.

The [rank-16 LoRA adapter](source/training/provenance.json) was trained on 480 tasks, then refined on six repairs drawn from those training tasks. The controller invoked the model on **32 of 240** test tasks.

## Results

| Run | Passed all three instances | Accuracy | Mean charged calls |
| --- | ---: | ---: | ---: |
| [Validation without join review](source/outputs/ablation-no-review-score.json) | 102/120 | 85.00% | 3.892 |
| [Validation with join review](source/outputs/validation-score.json) | 103/120 | 85.83% | 4.225 |
| [Final CPU test](test-score.json) | **190/240** | **79.17%** | **4.188** |

Join review recovered one additional validation task at the cost of about one extra call per three tasks. The test benchmark was public and informed development. These figures describe the supplied Spider-derived benchmark, not a hidden evaluation or the official Spider leaderboard.

[Full report](report.md) · [CPU verification record](verification.json) · [Dataset and model credits](source/NOTICE)
