"""Rank viable model repairs before spending a real check."""
import os
import re
import json
from pathlib import Path
from sqlglot import exp
from lora_agent import LoraAgent, filter_candidates
from repair_ops import parse


def instruct(chat):
    return [{"role":"system","content":chat[0]["content"] +
             " Check returns execution feedback on one example. Use declared keys, "
             "preserve the requested column order, and distinguish inclusion from exclusion."}, chat[1]]


def label(value):
    return re.sub(r'[\s"`\[\]]|\b\w+\.', '', value.lower())


class RankedAgent(LoraAgent):
    def __init__(self,*args,rewrite=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.rewrite = rewrite

    def prompt_messages(self, obs, schema, check):
        return instruct(super().prompt_messages(obs, schema, check))

    def generate(self, obs, schema, known_sql, check=None):
        pool = super().generate(obs, schema, known_sql, check)
        if self.rewrite:
            extra = [variant for sql in pool for variant in rewrites(sql,obs)]
            extra,_ = filter_candidates(extra,schema,[*known_sql,*pool])
            pool = extra + pool
        return rank_pool(pool, obs["example"]["columns"], obs["task"]["question"])


def rewrites(sql,obs):
    tree = parse(sql)
    if not isinstance(tree,exp.Select) or tree.args.get("with"):
        return
    expected = list(map(label,obs["example"]["columns"]))
    cols = tree.expressions
    names = [label(col.unalias().sql(dialect="sqlite")) for col in cols]
    positional = any(clause and clause.find(exp.Literal) for clause in
                     (tree.args.get("order"),tree.args.get("group")))
    if not positional and names!=expected and sorted(names)==sorted(expected):
        revised = tree.copy()
        pending = list(zip(names,cols))
        fields = []
        for name in expected:
            index = next(i for i,(key,_) in enumerate(pending) if key==name)
            fields.append(pending.pop(index)[1].copy())
        revised.set("expressions",fields)
        yield revised.sql(dialect="sqlite")
    if not re.search(r"\b(not compatible|without|never)\b",obs["task"]["question"],re.I):
        return
    source = tree.args.get("from")
    where = tree.args.get("where")
    if (not source or not isinstance(source.this,exp.Table) or not tree.args.get("joins")
            or not where or not isinstance(where.this,exp.EQ)
            or any(tree.args.get(k) for k in ("group","having","limit","order"))
            or not all(isinstance(c,exp.Column) and c.table==source.this.alias_or_name for c in cols)):
        return
    outer = exp.select(*(c.copy() for c in cols)).from_(source.this.copy())
    yield exp.Except(this=outer,expression=tree,distinct=True).sql(dialect="sqlite")


def rank_pool(pool, columns, question):
    expected = list(map(label, columns))
    exclusion = bool(re.search(r"\b(not compatible|without|except|never)\b",
                               question, re.I))
    def score(sql):
        tree = parse(sql)
        if tree is None:
            return (-1, 0, 0)
        projected = [label(col.unalias().sql(dialect="sqlite")) for col in tree.selects]
        negative = bool(tree.find(exp.Except, exp.Not) or re.search(r"\bis null\b|!=",sql,re.I))
        return (len(projected)==len(expected), sum(a==b for a,b in zip(projected,expected)),
                exclusion and negative)
    return sorted(pool, key=score, reverse=True)


def create_agent(checkpoint=None):
    cfg = json.loads(Path(checkpoint).read_text()) if checkpoint else {}
    return RankedAgent(os.environ["MP3_ADAPTER_DIR"], beams=4, max_model_checks=2,
                       reserved_checks=cfg.get("reserved_checks",2), rewrite=cfg.get("rewrite",False),
                       feedback_prompt=True)
