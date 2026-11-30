"""Feedback-driven SQLite query repair. Only act() observations supply task data."""
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

from repair_ops import Schema, operators, semantic_repair, shape_tags


def canon(s):
    try:
        return sqlglot.parse_one(s, read="sqlite").sql(dialect="sqlite")
    except sqlglot.errors.SqlglotError:
        return s


def key(sql):
    # Preserve quoted text, including case and spaces in string literals.
    return sql.strip().rstrip(";").strip()


def expression(label):
    # Accept identifiers and simple aggregates from the public column metadata.
    field = r"(?:[A-Za-z_]\w*\.)?([A-Za-z_]\w*|\*)"
    aggregate = re.fullmatch(r"(count|avg|max|min|sum|total)\(\s*(distinct\s+)?" + field + r"\s*\)", label, re.I)
    if aggregate:
        return aggregate[1].upper(), bool(aggregate[2]), aggregate[3]
    plain = re.fullmatch(field, label)
    if plain:
        return "", False, plain[1]


def edits(sql, schema, example, feedback):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return
    if not isinstance(tree, exp.Select):
        return
    tables = {t["name"].lower(): t for t in schema}
    source = tree.args.get("from")
    relations = [source.this] if source else []
    relations.extend(j.this for j in tree.args.get("joins", []))
    bindings = [(r.alias_or_name, tables[r.name.lower()]) for r in relations
                if isinstance(r, exp.Table) and r.name.lower() in tables]
    # Add a missing table only when it supplies a referenced field and has
    # a declared foreign key to a table already in the outer SELECT.
    present = {c["name"].lower() for _,t in bindings for c in t["columns"]}
    wanted = {c.name.lower() for c in tree.find_all(exp.Column)}
    for label in example["columns"]:
        spec = expression(label)
        if spec:
            wanted.add(spec[2].lower())
    missing = wanted - present - {"*"}
    for other in tables.values():
        if not missing.intersection(c["name"].lower() for c in other["columns"]):
            continue
        for alias, bound in bindings:
            edges = [(fk["from"], fk["to"]) for fk in bound["foreign_keys"]
                     if fk["table"].lower() == other["name"].lower()]
            edges += [(fk["to"], fk["from"]) for fk in other["foreign_keys"]
                      if fk["table"].lower() == bound["name"].lower()]
            for left, right in edges:
                if left and right:
                    relation = exp.to_table(other["name"])
                    on = exp.column(left,table=alias).eq(exp.column(right,table=other["name"]))
                    yield tree.join(relation,on=on).sql(dialect="sqlite")
    projects = []
    for label in example["columns"]:
        spec = expression(label)
        if not spec:
            break
        func, distinct, col = spec
        matches = [(alias,c["name"]) for alias,t in bindings for c in t["columns"]
                   if c["name"].lower() == col.lower()]
        if col == "*":
            node = exp.Star()
        elif matches:
            alias, actual = matches[0]
            node = exp.column(actual, table=alias, quoted=True)
        else:
            break
        if func:
            node = exp.func(func, exp.Distinct(expressions=[node]) if distinct else node)
        projects.append(node)
    variants = []
    if projects and len(projects) == len(example["columns"]):
        revised = tree.copy()
        revised.set("expressions", projects)
        if any(p.find(exp.AggFunc) for p in projects) and len(projects)==1 and not tree.args.get("having"):
            # An overall aggregate often acquires an unnecessary grouping in the draft.
            if tree.args.get("group") and example["row_count"] == 1:
                flat = revised.copy()
                flat.set("group", None)
                variants.append(flat)
        variants.append(revised)
    variants.append(tree)
    for candidate in variants:
        yield candidate.sql(dialect="sqlite")
        if feedback.get("ok") and feedback["row_count"] != example["row_count"]:
            changed = candidate.copy()
            changed.set("distinct", None if changed.args.get("distinct") else exp.Distinct())
            yield changed.sql(dialect="sqlite")
        if candidate.args.get("having") and len(projects)==1 and not projects[0].find(exp.AggFunc):
            grouped = candidate.copy()
            grouped.set("group", exp.Group(expressions=[projects[0].copy()]))
            yield grouped.sql(dialect="sqlite")


def summary_queries(question, labels, schema):
    """Construct grouped counts, modes and totals from visible column metadata."""
    if len(labels) != 1 or not (spec := expression(labels[0])):
        return
    func, distinct, field = spec
    question = question.lower()
    threshold = re.search(r"\b(at least|more than|at most|fewer than) (\d+|two|three|four|five|one)\b", question)
    mode = re.search(r"\b(most common|most frequent|least common|least frequent)\b", question)
    for table in schema:
        if field.lower() not in {c["name"].lower() for c in table["columns"]}:
            continue
        column = exp.column(field, quoted=True)
        source = exp.Table(this=exp.to_identifier(table["name"],quoted=True))
        base = exp.select(column).from_(source)
        if not func and threshold:
            op = {"at least":">=", "more than":">","at most":"<=","fewer than":"<"}[threshold[1]]
            n = {"one":"1","two":"2","three":"3","four":"4","five":"5"}.get(threshold[2],threshold[2])
            yield base.group_by(column).having(f"COUNT(*) {op} {n}").sql(dialect="sqlite")
        if not func and mode:
            direction = "ASC" if mode[1].startswith("least") else "DESC"
            yield base.group_by(column).order_by("COUNT(*) " + direction).limit(1).sql(dialect="sqlite")
        if func:
            arg = exp.Distinct(expressions=[column]) if distinct else column
            yield exp.select(exp.func(func,arg)).from_(source).sql(dialect="sqlite")


class RepairAgent:
    def __init__(self, hints=True, structural=True, ops=True, ops_on_match=False, retrieve=False,
                 semantic_repairs=True, targeted_ops=False):
        self.retrieve = retrieve
        self.hints = hints
        self.structural = structural
        self.ops = ops
        self.ops_on_match = ops_on_match
        self.targeted_ops = targeted_ops
        self.semantic_repairs = semantic_repairs
        self.semantic_candidate = None

    def act(self, obs):
        original = obs["issue_sql"]
        hist = obs["history"]
        checked = {e["sql"]:e["observation"] for e in hist if e["tool"]=="check"}
        tools = {e["tool"]:e["observation"] for e in hist}
        if not hist:
            return {"tool":"check","sql":original}
        if self.hints and "repair_hint" not in tools:
            return {"tool":"repair_hint"}
        hints = [s for s in tools.get("repair_hint",[]) if isinstance(s,str) and 0<len(s.encode())<=16000]
        votes = Counter(key(s) for s in hints)
        question = obs["task"]["question"].lower()
        wants_unique = bool(re.search(r"\b(distinct|different|unique)\b", question))
        def rank(item):
            sql, f = item
            return (bool(f.get("matches_example")), bool(f["ok"]),
                    len(f["columns"])==len(obs["example"]["columns"]),
                    -abs(f["row_count"]-obs["example"]["row_count"]),
                    bool(re.match(r"\s*select\s+distinct\b",sql,re.I)) == wants_unique,
                    votes[key(sql)])
        ordered = sorted(checked.items(),key=rank,reverse=True)
        best, feedback = ordered[0]
        if self.semantic_candidate in checked:
            if checked[self.semantic_candidate]["matches_example"]:
                best = self.semantic_candidate
            return {"tool":"submit","sql":best}
        if not obs["remaining"]:
            return {"tool":"submit","sql":best}
        seen = {key(s) for s in checked}
        for sql in sorted(hints,key=lambda s:-votes[key(s)]):
            if key(sql) not in seen:
                return {"tool":"check","sql":sql}
        if self.ops and (not feedback.get("matches_example") or self.ops_on_match):
            if "schema" not in tools:
                return {"tool":"schema"}
            tags = frozenset()
            if self.retrieve:
                if "retrieve" not in tools:
                    return {"tool":"retrieve","query":obs["task"]["question"]}
                tags = frozenset(shape_tags([r.get("gold_sql") for r in tools["retrieve"] if isinstance(r,dict)]))
            S = Schema(tools["schema"])
            seen_c = {canon(s) for s in checked}
            top = [sql for sql, _ in ordered[:3]]
            for name, proposal in itertools.chain.from_iterable(
                operators(q, S, obs["task"]["question"], tags,
                          obs["example"] if self.targeted_ops else None, checked[q]) for q in top
            ):
                if canon(proposal) not in seen_c and len(proposal.encode())<=16000:
                    return {"tool":"check","sql":proposal}
        if feedback.get("matches_example"):
            if self.semantic_repairs:
                needs_schema, proposal = semantic_repair(best, question, obs["ordered"], tools.get("schema"))
                if needs_schema and obs["remaining"] > 1:
                    return {"tool":"schema"}
                if proposal and len(proposal.encode()) <= 16000:
                    proposal_key = canon(proposal)
                    verified = next((sql for sql in checked if canon(sql) == proposal_key), None)
                    if verified is None:
                        self.semantic_candidate = proposal
                        return {"tool":"check","sql":proposal}
                    if checked[verified]["matches_example"]:
                        best = verified
            return {"tool":"submit","sql":best}
        if self.structural:
            if "schema" not in tools:
                return {"tool":"schema"}
            # Canonicalize checked queries so formatting changes don't consume calls.
            def canonical(s):
                try:
                    return sqlglot.parse_one(s,read="sqlite").sql(dialect="sqlite")
                except sqlglot.errors.SqlglotError:
                    return s
            seen = {canonical(s) for s in checked}
            for proposal in summary_queries(obs["task"]["question"],obs["example"]["columns"],tools["schema"]):
                if proposal not in seen:
                    return {"tool":"check","sql":proposal}
            for sql, f in ordered:
                for proposal in edits(sql,tools["schema"],obs["example"],f):
                    if proposal not in seen and len(proposal.encode())<=16000:
                        return {"tool":"check","sql":proposal}
        return {"tool":"submit","sql":best}


def create_agent(checkpoint=None):
    return RepairAgent(**(json.loads(Path(checkpoint).read_text()) if checkpoint else {}))
