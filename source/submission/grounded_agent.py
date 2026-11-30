"""Repair model column bindings with observed schema before charged SQL checks."""
import json
import os
from pathlib import Path

from lora_agent import LoraAgent, clean, filter_candidates
from ranked_lora import rank_pool, rewrites
from repair_ops import Schema, ground, parse, rejoin
from submission import edits
from sqlglot import exp


class GroundedAgent(LoraAgent):
    def __init__(self,adapter,repair_model=True,review_joins=False,selection=None,**kwargs):
        super().__init__(adapter,**kwargs)
        self.repair_model = repair_model
        self.review_joins = review_joins
        self.join_review = None
        self.selection = selection

    def select_candidates(self,texts,schema,known_sql,check):
        accepted,outcomes = filter_candidates(texts,schema,known_sql)
        if not self.repair_model:
            return accepted,outcomes
        catalog = Schema(schema)
        proposals = []
        for raw,status in zip(texts,outcomes):
            sql = clean(raw)
            tree = parse(sql)
            if not isinstance(tree,exp.Select):
                continue
            if status["status"] == "sqlite_prepare_error":
                grounded = ground(tree,catalog)
                proposals.extend(p for p in (grounded,rejoin(tree,catalog)) if p)
                if grounded:
                    joined = rejoin(parse(grounded),catalog)
                    if joined:
                        proposals.append(joined)
        repaired,_ = filter_candidates(proposals,schema,[*known_sql,*accepted])
        return accepted+repaired,outcomes

    def generate(self,obs,schema,known_sql,check=None):
        candidates = super().generate(obs,schema,known_sql,check)
        proposals = [variant for sql in candidates for variant in rewrites(sql,obs)]
        for sql in candidates:
            proposals.extend(edits(sql,schema,obs["example"],check["observation"] if check else {}))
        extras,_ = filter_candidates(proposals,schema,[*known_sql,*candidates])
        return rank_pool(extras+candidates,obs["example"]["columns"],obs["task"]["question"])

    def act(self,obs):
        if self.join_review:
            event = obs["history"][-1]
            if event["tool"]=="check":
                return {"tool":"submit","sql":event["sql"] if event["observation"]["matches_example"] else self.join_review}
        action = super().act(obs)
        if action["tool"]=="submit" and self.selection:
            action = {"tool":"submit","sql":select_final(action["sql"],obs["history"],obs["example"],self.selection)}
        if not self.review_joins or action["tool"]!="submit" or obs["remaining"]<1:
            return action
        history = obs["history"]
        current = next((e for e in reversed(history) if e["tool"]=="check" and e["sql"]==action["sql"]),None)
        tree = parse(action["sql"])
        if not current or not current["observation"]["matches_example"] or not isinstance(tree,exp.Select):
            return action
        joins = tree.args.get("joins",[])
        if not joins or tree.find(exp.Subquery) or tree.find(exp.Star):
            return action
        schema = next((e["observation"] for e in history if e["tool"]=="schema"),None)
        if schema is None:
            return {"tool":"schema"} if obs["remaining"]>1 else action
        # Repair joins only when equality columns have incompatible names and
        # the schema graph supplies a replacement.
        suspect = any(isinstance(on:=j.args.get("on"),exp.EQ) and
                      isinstance(on.this,exp.Column) and isinstance(on.expression,exp.Column) and
                      on.this.name.lower()!=on.expression.name.lower() for j in joins)
        if not suspect:
            return action
        proposal = rejoin(tree,Schema(schema))
        accepted,_ = filter_candidates([proposal] if proposal else [],schema,
                                       [e["sql"] for e in history if e["tool"]=="check"])
        if accepted:
            self.join_review = action["sql"]
            return {"tool":"check","sql":accepted[0]}
        return action


def select_final(current,history,example,mode):
    matches=[e["sql"] for e in history if e["tool"]=="check" and e["observation"]["matches_example"]]
    if current not in matches:
        return current
    def cost(sql):
        tree=parse(sql)
        if tree is None:
            return (10000,10000)
        joins=sum(1 for _ in tree.find_all(exp.Join))
        nodes=sum(1 for _ in tree.walk()) if mode=="complexity" else 0
        return (joins,nodes)
    # Stable ties retain the controller's existing choice.
    return min([current,*matches],key=cost)


def create_agent(checkpoint=None):
    cfg = json.loads(Path(checkpoint).read_text()) if checkpoint else {}
    return GroundedAgent(os.environ["MP3_ADAPTER_DIR"],beams=4,max_model_checks=2,
                         reserved_checks=1,feedback_prompt=True,**cfg)
