"""Rule controller with an optional Qwen3-0.6B LoRA fallback."""
import json
import os
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from sqlglot import exp

from mp3_sql.sqlite_tool import validate_sql
from qwen_prompt import messages
from submission import RepairAgent

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SQLITE_CASE_FOLD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


@lru_cache(maxsize=1)
def load_model(adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    base = os.environ["MP3_BASE_MODEL"]
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype="auto", low_cpu_mem_usage=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, use_safetensors=True)
    if sum(p.numel() for p in model.parameters()) > 10**9:
        raise ValueError("Parameter budget exceeded")
    device = os.environ.get("MP3_MODEL_DEVICE", "cpu")
    if device not in {"cpu", "cuda"}:
        raise ValueError("MP3_MODEL_DEVICE must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for model evaluation but is unavailable")
    return tok, model.to(device).eval()


def clean(raw):
    sql = re.sub(r"^\s*<think>\s*</think>\s*", "", raw).strip()
    fenced = re.fullmatch(r"```(?:sql)?[ \t]*\n?(.*?)```", sql, re.I | re.S)
    return fenced[1].strip() if fenced else sql


def candidate_key(sql):
    tree = validate_sql(sql)
    for identifier in tree.find_all(exp.Identifier):
        # SQLite can interpret an unresolved double-quoted name as a string.
        if not identifier.quoted:
            identifier.set("this", identifier.name.translate(SQLITE_CASE_FOLD))
    return tree.sql(dialect="sqlite", comments=False)


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def filter_candidates(texts, schema, known_sql):
    seen = set()
    for sql in known_sql:
        try:
            seen.add(candidate_key(sql))
        except ValueError:
            pass

    accepted, outcomes = [], []
    with closing(sqlite3.connect(":memory:")) as catalog:
        # Build empty stubs from the schema tool. No benchmark data is opened.
        for table in schema:
            name = quote_identifier(table["name"])
            columns = ", ".join(quote_identifier(c["name"]) for c in table["columns"])
            catalog.execute(f"CREATE TABLE {name} ({columns})")
        catalog.execute("PRAGMA query_only=ON")
        for raw in texts:
            sql = clean(raw)
            try:
                fingerprint = candidate_key(sql)
            except ValueError as error:
                outcomes.append({"status": "invalid_sql", "error": str(error)})
                continue
            if fingerprint in seen:
                outcomes.append({"status": "duplicate"})
                continue
            seen.add(fingerprint)
            try:
                catalog.execute("EXPLAIN " + sql)
            except sqlite3.Error as error:
                # The evaluator may run a different SQLite build with other functions.
                if not str(error).startswith("no such function:"):
                    outcomes.append({"status": "sqlite_prepare_error", "error": str(error)})
                    continue
            accepted.append(sql)
            outcomes.append({"status": "accepted"})
    return accepted, outcomes


class LoraAgent(RepairAgent):
    def __init__(self, adapter, beams=2, max_model_checks=1, feedback_prompt=False,
                 mixed_sampling=False, review_weak_match=False, reserved_checks=None, **kw):
        super().__init__(**kw)
        if not 1 <= beams <= 6:
            raise ValueError("beams must be between 1 and 6")
        if not 1 <= max_model_checks <= beams:
            raise ValueError("max_model_checks must be between 1 and beams")
        self.adapter = adapter
        self.beams = beams
        self.max_model_checks = max_model_checks
        self.reserved_checks = max_model_checks if reserved_checks is None else reserved_checks
        if not 1 <= self.reserved_checks <= max_model_checks:
            raise ValueError("reserved_checks must be between 1 and max_model_checks")
        self.feedback_prompt = feedback_prompt
        self.mixed_sampling = mixed_sampling
        self.review_weak_match = review_weak_match
        self.generated = False
        self.pool = iter(())
        self.rule_action = None
        self.model_checks = 0

    def prompt_messages(self, obs, schema, check):
        return messages(obs["task"]["question"], obs["issue_sql"], obs["example"], schema, check=check)

    def select_candidates(self, texts, schema, known_sql, check):
        return filter_candidates(texts, schema, known_sql)

    def generate(self, obs, schema, known_sql, check=None):
        import torch

        tok, model = load_model(self.adapter)
        ids = tok.apply_chat_template(
            self.prompt_messages(obs, schema, check),
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = torch.tensor([ids], device=next(model.parameters()).device)
        with torch.inference_mode():
            shared = dict(attention_mask=torch.ones_like(inputs), max_new_tokens=256,
                          pad_token_id=tok.eos_token_id)
            if self.mixed_sampling:
                torch.manual_seed(42)
                greedy = model.generate(inputs, **shared, do_sample=False)[:, len(ids):]
                generated = greedy.tolist()
                if self.beams > 1:
                    samples = model.generate(inputs, **shared, do_sample=True, temperature=0.7,
                                             top_p=0.9, num_beams=1,
                                             num_return_sequences=self.beams-1)[:, len(ids):]
                    generated.extend(samples.tolist())
            else:
                generated = model.generate(inputs, **shared, do_sample=False,
                                           num_beams=self.beams, num_return_sequences=self.beams
                                           )[:, len(ids):].tolist()
        texts = tok.batch_decode(generated, skip_special_tokens=True)
        accepted, outcomes = self.select_candidates(texts, schema, known_sql, check)
        log = os.environ.get("MP3_MODEL_LOG")
        if log:
            stop = {model.generation_config.eos_token_id} if isinstance(
                model.generation_config.eos_token_id, int
            ) else set(model.generation_config.eos_token_id or ())
            lengths = [
                next((i + 1 for i, token in enumerate(row) if token in stop), len(row))
                for row in generated
            ]
            with open(log, "a", encoding="utf-8") as f:
                print(json.dumps(dict(
                    id=obs["task"]["id"], prompt=tok.decode(ids), input_tokens=len(ids),
                    texts=texts, output_tokens=lengths, model=MODEL, revision=REVISION,
                    adapter=self.adapter, beams=self.beams, outcomes=outcomes,
                )), file=f)
        return accepted

    def act(self, obs):
        history = obs["history"]
        checks = [entry for entry in history if entry["tool"] == "check"]
        if self.rule_action is None:
            action = super().act(obs)
            last_check = action["tool"] == "check" and obs["remaining"] <= self.reserved_checks
            if not checks or not obs["remaining"] or (action["tool"] != "submit" and not last_check):
                return action
            matches = [entry for entry in checks if entry["observation"]["matches_example"]]
            weak_match = (self.review_weak_match and action["tool"] == "submit"
                          and len({entry["sql"] for entry in checks}) > 1
                          and (obs["example"]["row_count"] == 0 or obs["example"]["rows"] == [[0]]))
            if self.generated or (matches and not weak_match):
                return action
            schema = next((entry["observation"] for entry in history if entry["tool"] == "schema"), None)
            if schema is None:
                return {"tool": "schema"} if obs["remaining"] > 1 else action
            known_sql = [entry["sql"] for entry in checks]
            rule_choice = super().act({**obs, "remaining": 0}) if last_check else action
            self.generated = True
            if self.feedback_prompt:
                check = next(entry for entry in reversed(checks) if entry["sql"] == rule_choice["sql"])
                candidates = self.generate(obs, schema, known_sql, check=check)
            else:
                candidates = self.generate(obs, schema, known_sql)
            if not candidates:
                return action
            self.rule_action = rule_choice
            self.pool = iter(candidates)
        elif self.model_checks and checks[-1]["observation"]["matches_example"]:
            return {"tool": "submit", "sql": checks[-1]["sql"]}

        if obs["remaining"] and self.model_checks < self.max_model_checks:
            sql = next(self.pool, None)
            if sql is not None:
                self.model_checks += 1
                return {"tool": "check", "sql": sql}
        return self.rule_action


def create_agent(checkpoint=None):
    cfg = json.loads(Path(checkpoint).read_text()) if checkpoint else {}
    adapter = os.environ["MP3_ADAPTER_DIR"] if cfg.pop("adapter", True) else None
    return LoraAgent(adapter, **cfg)
