"""Write the report from final measurements and seal the submission files."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED

d=Path(__file__).resolve().parent
stage=d/"source"
outputs=stage/"outputs"
score=json.loads((outputs/"test-score.json").read_bytes())
runtime=json.loads((outputs/"test-runtime.json").read_bytes())
val=json.loads((outputs/"validation-score.json").read_bytes())
ablations=[json.loads((outputs/name).read_bytes()) for name in
           ("ablation-no-review-score.json","ablation-no-model-repair-score.json")]
logs=[json.loads(line) for line in (outputs/"test-gen.jsonl").read_bytes().splitlines()]
counts=Counter()
for row in logs:
    counts[row["id"]]+=len(row["texts"])
assert max(counts.values())<=6 and max(max(row["output_tokens"]) for row in logs)<=2048
assert score["n"]==240 and score["split"]=="test"
assert max(row["tool_calls"] for row in score["per_question"])<=8
train_samples=[json.loads(line) for line in (stage/"training/verified-teaching.jsonl").read_bytes().splitlines()]
assert len(train_samples)==6 and all(r["id"].startswith("train-") for r in train_samples)
provenance=dict(model="Qwen/Qwen3-0.6B",revision="c1899de289a04d12100db370d81485cdf75e47ca",
                base_parameters=596049920,lora_parameters=10092544,total_parameters=606142464,
                training=dict(initial=dict(tasks=480,epochs=3,learning_rate=0.0002),
                              continuation=dict(tasks=6,epochs=3,learning_rate=0.00005),
                              rank=16,alpha=32,dropout=0.05,batch_size=8,seed=42,
                              max_context_tokens=1100,optimizer="AdamW",gradient_clip=1.0),
                supervision_ids=[r["id"] for r in train_samples],
                teaching_sha256=hashlib.sha256((stage/"training/verified-teaching.jsonl").read_bytes()).hexdigest(),
                adapter_sha256=hashlib.sha256((d/"adapter-check/adapter_model.safetensors").read_bytes()).hexdigest())
(stage/"training/provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf8")
report=f"""# DASE7506 MP3 SQL repair agent

The submitted agent combines a feedback-driven controller with Qwen3-0.6B LoRA repair proposals. The exported source and adapter were run offline on Linux using CPU inference. The official scorer accepted {score['correct']} of 240 test tasks ({score['accuracy']:.2f}%). Every accepted task passed all three grading instances.

## Agent loop and context

The controller first checks the exact supplied SQL, obtains the fixed hint cache, and checks distinct hint candidates. It retains the observation history for the current task. Candidate ranking uses public-example agreement, execution status, output shape, row count, explicit uniqueness wording, and hint votes. Schema-based operators can repair joins, grouping, projection and ordering.

When rule repair has no matching candidate, the model receives the question, full schema with keys, original draft, expected example and one failed check. It generates four deterministic beam sequences, with at most 256 new tokens per sequence. A read-only SQL parser and an empty SQLite schema catalog filter invalid statements and unresolved names. Schema operators can repair rejected candidates. Projection-order and exclusion rewrites produce additional SQL candidates from those model outputs.

The controller reserves one charged action near the end of its budget and can use up to two model-candidate checks when actions remain. It submits a model repair after a real check matches the public example, or returns the previously checked rule choice. A matching query with suspicious join-column names may trigger an additional schema-grounded join repair and check. All database access in the agent goes through the provided tools. Each task uses at most eight charged actions.

Memory is the task's observation history and pending candidate state. The model is loaded once and reused by one prediction worker. Runtime retrieval is disabled. The controller uses the declared schema and the fixed hints as its external context.

## Model and training

The base is Qwen/Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca. It has 596,049,920 parameters. The rank-16 adapter has 10,092,544 trainable LoRA parameters, for 606,142,464 total parameters. Alpha is 32 and dropout is 0.05. The target modules are q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj and down_proj. Only LoRA A/B matrices are optimized.

The initial adapter was trained on all 480 official training tasks for three epochs at learning rate 0.0002. The selected continuation used six training-task repairs for three epochs at learning rate 0.00005. Both stages use seed 42, AdamW, effective batch size eight, gradient clipping at 1.0 and a 1,100-token prompt-plus-target limit. Prompt tokens are masked in the loss. The original base training losses were 0.4558, 0.1760 and 0.0982. Continuation losses were 1.8947, 1.7718 and 1.6135.

Training records, the six task-derived supervision examples, their identifiers and hashes are included under training/. The supervision targets were checked against all three training instances. One reviewed training question had a conflict between its wording and reference projection and was excluded from this continuation. The submitted adapter is the third continuation checkpoint. Training is GPU-based development work, while the final reproduction below uses CPU inference.

## Controlled ablations and evaluation

The following validation runs share the same 120 questions, adapter, beam count, tool budget and official scorer. Each ablation changes one controller setting relative to the selected configuration.

| Configuration | Correct | Mean charged actions |
|---|---:|---:|
| Selected configuration | {val['correct']}/120 | {val['mean_tool_calls']:.3f} |
| Disable matched-query join review | {ablations[0]['correct']}/120 | {ablations[0]['mean_tool_calls']:.3f} |
| Disable schema repair of rejected model SQL | {ablations[1]['correct']}/120 | {ablations[1]['mean_tool_calls']:.3f} |

Validation ablations used CUDA. The final exported test run used CPU and scored {score['correct']}/240. Mean charged test actions were {score['mean_tool_calls']:.4f}. The model ran on {len(counts)} tasks and generated {sum(counts.values())} sequences. Maximum observed output length was {max(max(r['output_tokens']) for r in logs)} tokens. Prompts, outputs, token counts and model identity are in outputs/test-gen.jsonl.

Prediction plus scoring took {runtime['seconds']:.2f} seconds elapsed and {runtime['cpu_seconds']:.2f} aggregate child-process CPU seconds. Maximum individual child-process RSS was {runtime['max_individual_process_rss_kib']} KiB. This RSS measure describes the largest individual process. The deployment uses one prediction worker and four PyTorch CPU threads.

The final environment is Ubuntu 24.04 under WSL2, Python 3.12, SQLite 3.45.1, PyTorch 2.7.1, Transformers 4.53.2, PEFT 0.17.1 and SQLGlot 27.29.0. Exact Python dependencies are supplied in the requirement files.

## Failure analysis and safeguards

Public examples can accidentally accept wrong SQL, particularly for empty results and zero counts. A validation restaurant question treated Subway as a restaurant type rather than its name. Another validation query connected product IDs directly to order IDs. Schema-grounded review repaired the latter by traversing order items. The older-than-average students question still illustrates difficult grouping and correlated-subquery semantics. Candidate generation and final selection both contribute errors.

Question text, schema labels, hints and execution results are untrusted. The model prompt marks these inputs as data. The controller constructs fixed tool actions, and SQL candidates pass the official read-only validation and bounded executor. Model text is never evaluated as Python or shell code. Identifier quoting protects the temporary schema catalog. Tool observations and budgets are retained in the trace and independently replayed by the scorer. A malicious or misleading input can still bias SQL semantics.

## Provenance and external assistance

The selected weights use the official training split and the six training-derived repairs. Validation informed design choices. Public test evaluation and offline error audits informed development, as permitted for this public benchmark. The grading fingerprints and additional grading databases are used for scoring and training-target verification, with agent execution restricted to its tool observations.

Claude Code and OpenAI Codex assisted code development, SQL analysis, generated training repairs and report preparation. A separate historical experiment used external Spider training examples. The selected adapter lineage consists of the official 480-task stage and the six-task continuation. Later expanded-training and retry experiments were evaluated separately. The supplied provenance record identifies the selected artifacts by hash.

## Offline reproduction

Start with the original official student package on Linux. Extract the source ZIP into its root and the adapter ZIP into a separate adapter directory. Provision the pinned base model and Python dependencies before offline evaluation.

```sh
python3.12 -m venv .venv-reproduce
. .venv-reproduce/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-model.txt
export MP3_BASE_MODEL=/absolute/path/to/pinned/qwen
export MP3_ADAPTER_DIR=/absolute/path/to/extracted/adapter
export MP3_MODEL_DEVICE=cpu
export PYTHONPATH="$PWD/submission:$PWD"
python -m mp3_sql.check_data
sh experiments/evaluate.sh test outputs/reproduced-test
sh experiments/evaluate.sh validation outputs/reproduced-validation
sh experiments/evaluate.sh validation outputs/reproduced-no-review experiments/no-review.json
sh experiments/evaluate.sh validation outputs/reproduced-no-model-repair experiments/no-model-repair.json
```

Model and tokenizer loading use local files with trust_remote_code=False. Base and adapter weights use safetensors. The exported adapter is loaded through PeftModel.from_pretrained with is_trainable=False.

To repeat training, run sh training/retrain.sh from the official package root with MP3_BASE_MODEL set and model dependencies installed. It creates the initial official-training adapter and then the six-example continuation under outputs/. Retraining can vary with hardware arithmetic. The exact submitted adapter is supplied for inference reproduction.
"""
(stage/"submission/report.md").write_text(report,encoding="utf8")
shutil.copyfile(outputs/"test-score.json",d/"test-score.json")
shutil.copyfile(stage/"submission/report.md",d/"report.md")
files=[p for p in stage.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
manifest={str(p.relative_to(stage)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
assert sum(p.stat().st_size for p in files)<16*1024**2
archive=d/"MP3-source-190.zip"
with ZipFile(archive,"w",ZIP_DEFLATED) as z:
    for p in files:
        z.write(p,str(p.relative_to(stage)).replace("\\","/"))
    z.writestr("export-sha256.json",json.dumps(manifest,indent=2))
with ZipFile(archive) as z:
    assert z.testzip() is None
    for name,digest in manifest.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==digest
summary=dict(correct=score["correct"],accuracy=score["accuracy"],runtime=runtime,
             source_zip_bytes=archive.stat().st_size,source_uncompressed_bytes=sum(p.stat().st_size for p in files),
             adapter_zip_bytes=(d/"MP3-adapter-190.zip").stat().st_size)
(d/"verification.json").write_text(json.dumps(summary,indent=2))
print(summary)
