"""Schema-grounded SQL edit operators. Pure functions of (sql, schema, question)."""
import difflib
import re
from collections import deque

import sqlglot
from sqlglot import exp

NEG_Q = re.compile(
    r"\b(never|without|neither|none|nobody)\b|\bno\b"
    r"|\b(?:do|does|did|have|has|had|are|is|were|was)(?:n't| not)\b"
    r"|\bnot (?:been|used|any|in any|participat\w*|appear\w*|hold\w*|have|having|taken|made"
    r"|related|associated|listed|assigned|located|enrolled|working|belong\w*)\b", re.I)
BOTH_Q = re.compile(r"\b(both|as well as|and also)\b", re.I)
ALPHABETICAL_ORDER = re.compile(
    r"\b(?:(reverse|descending|ascending) )?alphabetical order (?:of|by) "
    r"(?:(?:the|their) )?([a-z]+(?: [a-z]+){0,2})[?.]?\s*$", re.I)
FREQUENCY = re.compile(r"\b(most|least) (?:common|frequent) (?:type of )?([\w ]+)", re.I)


def parse(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None


class Schema:
    def __init__(self, schema):
        self.name, self.cols, self.pk, self.edges = {}, {}, {}, {}
        self.types = {}
        for t in schema:
            n = t["name"].lower()
            self.name[n] = t["name"]
            self.cols[n] = {c["name"].lower(): c["name"] for c in t["columns"]}
            self.types[n] = {c["name"].lower(): c.get("type", "").upper() for c in t["columns"]}
            pks = [c["name"] for c in t["columns"] if c.get("pk")]
            self.pk[n] = pks[0] if len(pks) == 1 else None
        for t in schema:
            n = t["name"].lower()
            for fk in t["foreign_keys"]:
                o = fk["table"].lower()
                to = fk.get("to") or self.pk.get(o)
                if o in self.name and o != n and fk.get("from") and to:
                    self.edges.setdefault(n, []).append((o, fk["from"], to))
                    self.edges.setdefault(o, []).append((n, to, fk["from"]))

    def path(self, connected, target):
        prev = {t: None for t in connected}
        queue = deque(connected)
        while queue:
            a = queue.popleft()
            if a == target:
                break
            for b, ac, bc in self.edges.get(a, []):
                if b not in prev:
                    prev[b] = (a, ac, bc)
                    queue.append(b)
        if target not in prev:
            return None
        steps, t = [], target
        while prev[t] is not None:
            a, ac, bc = prev[t]
            steps.append((a, ac, t, bc))
            t = a
        return steps[::-1]

    def has_column(self, name):
        return any(name in c for c in self.cols.values())


def top_columns(tree):
    return [c for c in tree.find_all(exp.Column) if c.find_ancestor(exp.Select) is tree]


def identifier_words(value):
    """Match words in question phrases to conventional SQL identifier names."""
    parts = re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value).lower())
    return tuple(
        word[:-2] if word.endswith("sses") else
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in parts
    )


def sort_column(tree, sources, S, field):
    """Resolve an alphabetical sort key in scope or across one declared FK."""
    def matches(table):
        return [col for col, kind in S.types[table].items()
                if any(text in kind for text in ("CHAR", "CLOB", "TEXT"))
                and identifier_words(S.cols[table][col]) in (field, (*field, "detail"))]

    choices = [(relation.alias_or_name, S.cols[table][col], None)
               for relation, table in sources for col in matches(table)]
    if not choices and not tree.args.get("distinct") and not tree.args.get("group"):
        bound = {table for _, table in sources}
        aliases = {relation.alias_or_name.lower() for relation, _ in sources}
        for relation, table in sources:
            for target, left, right in S.edges.get(table, []):
                if target in bound or target in aliases or right.lower() != S.pk[target]:
                    continue
                choices.extend((S.name[target], S.cols[target][col], (relation.alias_or_name, left, right))
                               for col in matches(target))
    if len(choices) == 1:
        return choices[0]


def semantic_repair(sql, question, ordered, schema):
    """Return whether schema is needed and one narrowly supported semantic edit."""
    alphabetical = ALPHABETICAL_ORDER.search(question) if ordered else None
    frequency = FREQUENCY.search(question)
    if not (alphabetical or frequency):
        return False, None
    tree = parse(sql)
    if not isinstance(tree, exp.Select) or tree.find(exp.Subquery):
        return False, None
    select_from = tree.args.get("from")
    joins = tree.args.get("joins", [])
    relations = [select_from.this, *(join.this for join in joins)] if select_from else []
    if not relations or not all(isinstance(r, exp.Table) and not r.db for r in relations):
        return False, None
    order = tree.args.get("order")
    if alphabetical and (not order or (len(order.expressions) == 1
                                       and isinstance(order.expressions[0].this, exp.Column))):
        field = identifier_words(alphabetical[2])
        want_desc = (alphabetical[1] or "").lower() in ("reverse", "descending")
        old = order.expressions[0] if order else None
        if (not old or identifier_words(old.this.name) not in (field, (*field, "detail"))
                or bool(old.args.get("desc")) != want_desc):
            if schema is None:
                return True, None
            S = Schema(schema)
            sources = [(r, r.name.lower()) for r in relations]
            if all(table in S.cols for _, table in sources):
                target = sort_column(tree, sources, S, field)
                if target:
                    alias, column, edge = target
                    if edge:
                        source, left, right = edge
                        relation = exp.Table(this=exp.to_identifier(alias, quoted=True))
                        predicate = exp.column(left, table=source, quoted=True).eq(
                            exp.column(right, table=alias, quoted=True))
                        tree.join(relation, on=predicate, copy=False)
                    tree.set("order", exp.Order(expressions=[exp.Ordered(
                        this=exp.column(column, table=alias, quoted=True), desc=want_desc,
                        nulls_first=not want_desc)]))
                    return False, tree.sql(dialect="sqlite")

    limit = tree.args.get("limit")
    if (frequency and not joins and len(tree.expressions) == 1
            and isinstance(tree.expressions[0], exp.Column)
            and not tree.args.get("group") and not tree.args.get("having")
            and not tree.args.get("offset")
            and (not limit or limit.expression == exp.Literal.number(1))
            and (not order or (len(order.expressions) == 1
                               and isinstance(order.expressions[0].this, exp.Column)
                               and order.expressions[0].this.name.lower() == tree.expressions[0].name.lower()))):
        column = tree.expressions[0]
        field = identifier_words(column.name)
        if field and identifier_words(frequency[2])[:len(field)] == field:
            tree.set("distinct", None)
            tree.set("group", exp.Group(expressions=[column.copy()]))
            desc = frequency[1].lower() == "most"
            tree.set("order", exp.Order(expressions=[exp.Ordered(
                this=exp.Count(this=exp.Star()), desc=desc, nulls_first=not desc)]))
            tree.set("limit", exp.Limit(expression=exp.Literal.number(1)))
            return False, tree.sql(dialect="sqlite")

    return False, None


def conjuncts(e):
    if isinstance(e, exp.And):
        return conjuncts(e.left) + conjuncts(e.right)
    if isinstance(e, exp.Paren) and isinstance(e.this, exp.And):
        return conjuncts(e.this)
    return [e]


def conj(parts):
    out = parts[0]
    for p in parts[1:]:
        out = exp.And(this=out, expression=p)
    return out


def analyze(tree, S):
    """Resolve every column of the outer SELECT to a schema table, or return None."""
    src = tree.args.get("from")
    if src is None or not isinstance(src.this, exp.Table):
        return None
    rels = [src.this] + [j.this for j in tree.args.get("joins", [])]
    if not all(isinstance(r, exp.Table) for r in rels):
        return None
    bind, order = {}, []
    for r in rels:
        t = r.name.lower()
        if t not in S.name or t in order:
            return None
        bind[r.alias_or_name.lower()] = t
        bind[t] = t
        order.append(t)
    aliases = {a.alias.lower() for a in tree.expressions if isinstance(a, exp.Alias)}
    res = []
    for c in top_columns(tree):
        name, q = c.name.lower(), c.table.lower()
        if not q and name in aliases:
            res.append((c, None))
            continue
        t = None
        if name == "*":
            t = bind.get(q)
        else:
            cand = bind.get(q) or (q if q in S.name else None)
            if cand and name in S.cols[cand]:
                t = cand
            if t is None:
                t = next((b for b in order if name in S.cols[b]), None)
            if t is None:
                best = None
                for n in S.name:
                    if name in S.cols[n]:
                        p = S.path(order, n)
                        if p is not None and len(p) <= 3 and (best is None or len(p) < best[0]):
                            best = (len(p), n)
                if best is None:
                    return None
                t = best[1]
        res.append((c, t))
    return order, bind, res


def ground(tree, S):
    """Replace columns that exist nowhere in the schema by their closest schema column."""
    if not isinstance(tree, exp.Select):
        return None
    t = tree.copy()
    aliases = {a.alias.lower() for a in t.expressions if isinstance(a, exp.Alias)}
    names = {}
    for n in S.cols:
        for k, v in S.cols[n].items():
            names[k] = v
    changed = False
    for c in top_columns(t):
        name = c.name.lower()
        if name == "*" or name in names or name in aliases:
            continue
        flat = re.sub(r"[^a-z0-9]", "", name)
        scored = sorted(((difflib.SequenceMatcher(None, flat, re.sub(r"[^a-z0-9]", "", k)).ratio()
                          + (.15 if flat in re.sub(r"[^a-z0-9]", "", k) or
                             re.sub(r"[^a-z0-9]", "", k) in flat else 0), k) for k in names),
                        reverse=True)
        if scored and scored[0][0] >= .6:
            c.set("this", exp.to_identifier(names[scored[0][1]]))
            c.set("table", None)
            changed = True
    return t.sql(dialect="sqlite") if changed else None


def rejoin(tree, S):
    """Rebuild FROM/JOIN along declared foreign keys for the tables the query really uses."""
    if not isinstance(tree, exp.Select):
        return None
    t = tree.copy()
    a = analyze(t, S)
    if a is None:
        return None
    order, _, res = a
    needed = []
    for _, tb in res:
        if tb and tb not in needed:
            needed.append(tb)
    if not needed:
        needed = [order[0]]
    root = order[0] if order[0] in needed else needed[0]
    connected, joins = [root], []
    for tb in needed:
        if tb in connected:
            continue
        steps = S.path(connected, tb)
        if not steps or len(steps) > 3:
            return None
        for x, xc, y, yc in steps:
            joins.append((x, xc, y, yc))
            connected.append(y)
    for c, tb in res:
        if tb:
            c.set("table", exp.to_identifier(S.name[tb]))
    t.set("from", exp.From(this=exp.Table(this=exp.to_identifier(S.name[root]))))
    t.set("joins", [exp.Join(this=exp.Table(this=exp.to_identifier(S.name[y])),
                             on=exp.column(yc, table=S.name[y]).eq(exp.column(xc, table=S.name[x])))
                    for x, xc, y, yc in joins])
    return t.sql(dialect="sqlite")


def flip(cond):
    if isinstance(cond, exp.Not):
        return cond.this
    if isinstance(cond, exp.NEQ):
        return exp.EQ(this=cond.this, expression=cond.expression)
    return cond


def negate(tree, S):
    """'never/without X' repairs: NOT IN and EXCEPT forms over a foreign-key edge."""
    if not isinstance(tree, exp.Select) or tree.args.get("group") or tree.args.get("having"):
        return []
    t = tree.copy()
    a = analyze(t, S)
    if a is None or t.args.get("where") is None:
        return []
    order, _, res = a
    owner = {id(c): tb for c, tb in res}
    proj = [owner.get(id(c)) for e in t.expressions for c in e.find_all(exp.Column)
            if id(c) in owner]
    main = next((p for p in proj if p), order[0])
    if any(p and p != main for p in proj):
        return []
    outer, inner = [], []
    for cond in conjuncts(t.args["where"].this):
        used = {owner[id(c)] for c in cond.find_all(exp.Column) if id(c) in owner}
        (outer if used <= {main} else inner).append(cond)
    others = [owner[id(c)] for cond in inner for c in cond.find_all(exp.Column)
              if id(c) in owner and owner[id(c)] != main]
    others += [o for o in order if o != main]
    if not others:
        return []
    other = others[0]
    out = []
    for x, xc, y, yc in [e for e in S.path([main], other) or [] if e[0] == main][:1]:
        if y != other:
            continue
        for c, tb in res:
            if tb:
                c.set("table", exp.to_identifier(S.name[tb]))
        flipped = [flip(c.copy()) for c in inner]
        if any(c.find(exp.Column) is not None and
               {owner.get(id(k)) for k in c.find_all(exp.Column)} - {other, None} for c in inner):
            continue
        sub_where = conj(flipped) if flipped else None
        sub = exp.select(exp.column(yc, table=S.name[y])).from_(exp.to_identifier(S.name[y]))
        if sub_where is not None:
            sub = sub.where(sub_where)
        first = t.copy()
        first.set("joins", None)
        first.set("from", exp.From(this=exp.Table(this=exp.to_identifier(S.name[main]))))
        key = exp.column(xc, table=S.name[main])
        notin = exp.Not(this=exp.In(this=key, query=sub.copy()))
        first.set("where", exp.Where(this=conj([*[c.copy() for c in outer], notin])))
        out.append(first.sql(dialect="sqlite"))
        left = t.copy()
        left.set("joins", None)
        left.set("from", exp.From(this=exp.Table(this=exp.to_identifier(S.name[main]))))
        if outer:
            left.set("where", exp.Where(this=conj([c.copy() for c in outer])))
        else:
            left.set("where", None)
        right = t.copy()
        right.set("from", exp.From(this=exp.Table(this=exp.to_identifier(S.name[main]))))
        right.set("joins", [exp.Join(this=exp.Table(this=exp.to_identifier(S.name[y])),
                       on=exp.column(yc, table=S.name[y]).eq(exp.column(xc, table=S.name[main])))])
        rw = [c.copy() for c in outer] + [c.copy() for c in flipped]
        right.set("where", exp.Where(this=conj(rw)) if rw else None)
        out.append(exp.Except(this=left, expression=right, distinct=True).sql(dialect="sqlite"))
    return out


def both(tree):
    """'both A and B' repairs: INTERSECT of two single-value branches."""
    if not isinstance(tree, exp.Select) or tree.args.get("group") or tree.args.get("having"):
        return []
    where = tree.args.get("where")
    if where is None:
        return []
    parts = conjuncts(where.this)
    pair = None
    for i, p in enumerate(parts):
        if isinstance(p, exp.In) and p.args.get("expressions") and len(p.args["expressions"]) == 2:
            pair = (i, [exp.EQ(this=p.this.copy(), expression=v.copy()) for v in p.args["expressions"]])
            break
    if pair is None:
        eqs = [(i, p) for i, p in enumerate(parts) if isinstance(p, exp.EQ)
               and isinstance(p.expression, exp.Literal) and isinstance(p.this, exp.Column)]
        for x in range(len(eqs)):
            for y in range(x + 1, len(eqs)):
                (i, p), (j, q) = eqs[x], eqs[y]
                if p.this.sql() == q.this.sql() and p.expression.sql() != q.expression.sql():
                    pair = (i, [p.copy(), q.copy()], j)
                    break
            if pair:
                break
    if pair is None:
        return []
    rest = [p for k, p in enumerate(parts) if k != pair[0] and (len(pair) < 3 or k != pair[2])]
    sides = []
    for pred in pair[1]:
        s = tree.copy()
        s.set("where", exp.Where(this=conj([c.copy() for c in rest] + [pred])))
        s.set("order", None)
        s.set("limit", None)
        sides.append(s)
    return [exp.Intersect(this=sides[0], expression=sides[1], distinct=True).sql(dialect="sqlite")]


def targeted_variants(tree, question, example, feedback):
    """Propose edits using the checked query's public result and expected columns."""
    if not feedback.get("ok") or feedback.get("matches_example"):
        return
    fields = tree.expressions
    headers = feedback["columns"]
    clauses = [tree.args[k] for k in ("order", "group", "having") if tree.args.get(k)]
    positional = any(isinstance(term.this if isinstance(term, exp.Ordered) else term, exp.Literal)
                     for clause in clauses for term in clause.expressions)
    if len(fields) == len(headers) and not positional:
        names = [{header.casefold(), field.unalias().sql(dialect="sqlite").casefold()}
                 for header, field in zip(headers, fields)]
        layout = []
        for label in example["columns"]:
            choices = [i for i, keys in enumerate(names) if label.casefold() in keys]
            if len(choices) != 1 or choices[0] in layout:
                break
            layout.append(choices[0])
        if len(layout) == len(example["columns"]) and layout and layout != list(range(len(fields))):
            dropped = {f.alias.casefold() for i, f in enumerate(fields) if i not in layout and f.alias}
            if not any(c.name.casefold() in dropped for clause in clauses for c in clause.find_all(exp.Column)):
                revised = tree.copy()
                revised.set("expressions", [fields[i].copy() for i in layout])
                yield "projection_layout", revised.sql(dialect="sqlite")

    if not feedback["rows"] or feedback["rows"] == [[0]]:
        where = tree.args.get("where")
        if where is not None:
            for i, eq in enumerate(where.find_all(exp.EQ)):
                literal = eq.expression
                if (isinstance(eq.this, exp.Column) and isinstance(literal, exp.Literal)
                        and literal.is_string and literal.name.isascii()
                        and any(c.isalpha() for c in literal.name)
                        and literal.name.casefold() in question.casefold()):
                    revised = tree.copy()
                    target = list(revised.args["where"].find_all(exp.EQ))[i]
                    target.set("this", exp.Collate(this=target.this.copy(),
                                                   expression=exp.Var(this="NOCASE")))
                    yield "literal_case", revised.sql(dialect="sqlite")

    order = tree.args.get("order")
    if (len(fields) == 1 and isinstance(fields[0].unalias(), exp.Column)
            and order and len(order.expressions) == 1
            and tree.args.get("limit") and tree.args["limit"].expression.sql() == "1"
            and not any(tree.args.get(k) for k in ("group", "having", "distinct"))
            and re.search(r"\b(most|fewest|highest total|lowest total)\b", question, re.I)):
        measure = order.expressions[0].this
        group = fields[0].unalias()
        if isinstance(measure, exp.Column) and measure.name.lower() != group.name.lower():
            revised = tree.copy()
            revised.set("group", exp.Group(expressions=[group.copy()]))
            revised.args["order"].expressions[0].set("this", exp.Sum(this=measure.copy()))
            yield "grouped_total", revised.sql(dialect="sqlite")


def operators(sql, S, question, tags=frozenset(), example=None, feedback=None):
    """Yield (name, sql) variants of one candidate."""
    tree = parse(sql)
    if tree is None or not isinstance(tree, exp.Select):
        return
    seen = {tree.sql(dialect="sqlite")}

    def emit(name, s):
        if s and s not in seen:
            seen.add(s)
            return [(name, s)]
        return []
    if example is not None and feedback is not None:
        for name, proposal in targeted_variants(tree, question, example, feedback):
            yield from emit(name, proposal)
    stages = [("", tree)]
    g = ground(tree, S)
    if g:
        yield from emit("ground", g)
        stages.append(("ground+", parse(g)))
    for prefix, base in stages:
        r = rejoin(base, S)
        yield from emit(prefix + "rejoin", r)
        for variant in [base] + ([parse(r)] if r else []):
            if NEG_Q.search(question) or tags & {"except", "notin"}:
                for s in negate(variant, S):
                    yield from emit(prefix + "negate", s)
            if BOTH_Q.search(question) or "intersect" in tags:
                for s in both(variant):
                    yield from emit(prefix + "both", s)
            for s in superlative(variant, S, question):
                yield from emit(prefix + "superlative", s)


def shape_tags(golds):
    """Vote structural tags over retrieved training SQL (cross-database, so structure only)."""
    votes = {}
    for g in golds:
        t = parse(g) if isinstance(g, str) else None
        if t is None:
            continue
        tags = set()
        if t.find(exp.Intersect):
            tags.add("intersect")
        if t.find(exp.Except):
            tags.add("except")
        if t.find(exp.Not) and t.find(exp.In):
            tags.add("notin")
        if t.find(exp.Group) and t.find(exp.Having):
            tags.add("group_having")
        if t.find(exp.Group) and t.find(exp.Order) and t.find(exp.Limit):
            tags.add("superlative_group")
        elif t.find(exp.Order) and t.find(exp.Limit):
            tags.add("superlative")
        if t.find(exp.Subquery) and t.find(exp.Avg):
            tags.add("above_avg")
        for tag in tags:
            votes[tag] = votes.get(tag, 0) + 1
    return {k for k, v in votes.items() if v >= 2}


def superlative(tree, S, question):
    """'highest/lowest/most' with a MAX/MIN subquery or missing ORDER BY: order + limit 1."""
    if not isinstance(tree, exp.Select) or tree.args.get("limit"):
        return []
    q = question.lower()
    m = re.search(r"\b(highest|largest|maximum|most|greatest|biggest|oldest|longest|top)\b", q)
    n = re.search(r"\b(lowest|smallest|minimum|least|youngest|shortest|fewest)\b", q)
    if not (m or n):
        return []
    a = analyze(tree, S)
    if a is None:
        return []
    sub = next((s for s in tree.find_all(exp.Subquery)), None)
    agg = tree.find(exp.Max) or tree.find(exp.Min)
    col = agg.find(exp.Column) if agg is not None else None
    if col is None or sub is None or tree.args.get("group"):
        return []
    t = tree.copy()
    w = t.args.get("where")
    if w is None:
        return []
    keep = [c for c in conjuncts(w.this) if not c.find(exp.Subquery)]
    t.set("where", exp.Where(this=conj(keep)) if keep else None)
    t.set("order", exp.Order(expressions=[exp.Ordered(
        this=exp.column(col.name, table=col.table or None), desc=isinstance(agg, exp.Max))]))
    t.set("limit", exp.Limit(expression=exp.Literal.number(1)))
    return [t.sql(dialect="sqlite")]

