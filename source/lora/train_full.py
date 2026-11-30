"""LoRA (A/B only) on Qwen3-0.6B using train split only: gold SQL given question+schema+draft+example."""
import json, os, random, time
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from mp3_sql.common import load_bank, read_jsonl, digest
from qwen_prompt import messages

EPOCHS = int(os.environ.get("EPOCHS", 3)); RANK = int(os.environ.get("RANK", 16))
LR = float(os.environ.get("MP3_LORA_LR", 2e-4))
OUT = Path(os.environ.get("OUT", "outputs/qwen-adapter-v2"))
torch.manual_seed(42); random.seed(42)
torch.set_num_threads(4)
base = os.environ["MP3_BASE_MODEL"]
tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                                             use_safetensors=True, torch_dtype=torch.bfloat16)
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
initial_adapter = os.environ.get("MP3_INIT_ADAPTER")
if initial_adapter:
    model = PeftModel.from_pretrained(model, initial_adapter, is_trainable=True, use_safetensors=True)
    RANK = model.peft_config["default"].r
else:
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2*RANK, lora_dropout=.05, bias="none",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM"))
assert all("lora_A" in n or "lora_B" in n for n, p in model.named_parameters() if p.requires_grad)
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
model.to(device).train()
for n, p in model.named_parameters():
    if p.requires_grad: p.data = p.data.float()
rows, man, _ = load_bank("train")
gold = {r["id"]: r["gold_sql"] for r in map(json.loads, open("mp3_sql/data/train_memory.jsonl"))}
data = []
dataset = os.environ.get("MP3_REPAIR_DATA")
if os.environ.get("MP3_VERIFIED_TEACHING"):
    samples = read_jsonl(os.environ["MP3_VERIFIED_TEACHING"])
    databases = {row["id"]: row["db_id"] for row in rows}
    from mp3_sql.score import load_cases
    from mp3_sql.sqlite_tool import execute_sql
    from mp3_sql.common import result_fingerprint
    _, _, folder = load_bank("train")
    cases, case_root = load_cases("train", folder)
    row_by_id = {r["id"]: r for r in rows}
    for sample in samples:
        tid = sample["id"]
        assert databases[tid] == sample["db_id"]
        tables = [t["name"] for t in man["databases"][databases[tid]]["schema"]]
        for case in cases["tasks"][tid]:
            result = execute_sql(case_root/case["path"], sample["gold_sql"], tables)
            assert result["ok"] and result_fingerprint(result,row_by_id[tid]["ordered"]) == case["expected"]
elif os.environ.get("MP3_REVIEW_TRAIN_ROOT"):
    from review_training import samples as review_samples
    samples = review_samples(os.environ["MP3_REVIEW_TRAIN_ROOT"], rows, man, gold)
elif dataset:
    samples = read_jsonl(dataset)
    databases = {row["id"]: row["db_id"] for row in rows}
    for sample in samples:
        if (sample["id"] not in databases or sample["db_id"] != databases[sample["id"]]
                or sample["gold_sql"] != gold[sample["id"]].strip()):
            raise ValueError("Repair data must use official training rows and gold labels")
else:
    samples = [
        dict(messages=messages(r["question"], r["issue_sql"], r["example"],
                              man["databases"][r["db_id"]]["schema"]),
             gold_sql=" ".join(gold[r["id"]].split()))
        for r in rows
    ]
balance_review = os.environ.get("MP3_BALANCE_REVIEW") == "1"
for sample in samples:
    p = tok.apply_chat_template(sample["messages"], tokenize=True,
                                add_generation_prompt=True, enable_thinking=False)
    a = tok.encode(sample["gold_sql"], add_special_tokens=False) + [tok.eos_token_id]
    decision = balance_review and sample.get("kind") in {"keep", "repair"}
    if len(p) + len(a) <= 1100: data.append((p, a, decision))
if not data:
    raise ValueError("No training examples fit the context limit")
print(dict(n=len(data), source_examples=len(samples), seed=42, epochs=EPOCHS, rank=RANK,
           device=device, learning_rate=LR, initial_adapter=initial_adapter, balance_review=balance_review,
           dataset_sha256=digest(dataset) if dataset else None,
           parameters=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)), flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
BS = 8; steps = EPOCHS * ((len(data) + BS - 1) // BS); step = 0; t0 = time.time()
for ep in range(EPOCHS):
    random.shuffle(data); tot = 0
    for i in range(0, len(data), BS):
        batch = data[i:i+BS]
        for p, a, decision in batch:
            ids = torch.tensor([p + a], device=device)
            lab = torch.tensor([[-100]*len(p) + a], device=device)
            output = model(input_ids=ids, labels=lab, use_cache=False)
            loss = output.loss
            if decision:
                # Equal decision weight for a short KEEP and a long SQL target.
                logits = output.logits[0, len(p)-1:-1].float()
                tokens = torch.nn.functional.cross_entropy(logits, ids[0, len(p):], reduction="none")
                loss = (tokens[0] + tokens[1:].mean()) / 2
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss in epoch {ep}, step {step + 1}")
            (loss / len(batch)).backward(); tot += float(loss.detach())
            del output, loss
            if decision:
                del logits, tokens
        for g in opt.param_groups: g["lr"] = LR * min(1, (step+1)/5) * (1 - step/steps)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
        if step % 2 == 0: print(f"ep{ep} step{step}/{steps} loss{tot/(i+len(batch)):.3f} t{time.time()-t0:.0f}s", flush=True)
    print(f"epoch {ep} mean_loss {tot/len(data):.4f}", flush=True)
    model.save_pretrained(OUT / f"ep{ep}", safe_serialization=True, save_embedding_layers=False)
