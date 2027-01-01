"""Compact retrieval shared by the CLI, benchmarks and MCP."""

import json
import math
import re
from collections import defaultdict
from typing import Literal, get_args

from .extract import terms
from .store import allowed, changed, config, digest, git, metadata, read

Action = Literal[
    "status",
    "map",
    "overview",
    "task",
    "search",
    "symbol",
    "source",
    "refs",
    "deps",
    "callers",
    "implementations",
    "impact",
    "tests",
    "changes",
]
ACTIONS = get_args(Action)
BUDGET = {"map": 1000, "overview": 1500, "source": 8000}
STOP = {
    "a",
    "an",
    "is",
    "in",
    "to",
    "from",
    "how",
    "for",
    "are",
    "does",
    "where",
    "which",
    "find",
    "get",
    "and",
    "or",
    "change",
    "the",
    "what",
    "who",
    "all",
    "of",
    "with",
    "using",
    "into",
    "before",
    "should",
    "used",
    "look",
    "when",
    "that",
}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def estimate(obj):
    return math.ceil(len(encode(obj).encode()) / 4)


def location(row):
    end = "" if row["first"] == row["last"] else f"-{row['last']}"
    return f"{row['path']}:{row['first']}{end}"


def describe(row, brief=False):
    label = (brief and row["brief"]) or row["sig"] or row["name"] or row["kind"]
    if row["kind"] in ("field", "type"):
        label = row["name"] + ": " + label
    elif "." in row["name"] and row["sig"]:
        label = row["name"].rpartition(".")[0] + "." + label
    return [location(row), label]


def is_test(path):
    return path.startswith("tests/") or "/test_" in path


def symbols(db, q, path):
    return list(
        db.execute(
            """SELECT s.*,f.module FROM symbols s JOIN files f USING(path)
        WHERE (?='' OR path=?) AND (name=? OR module||'.'||name=? OR substr(name,-length(?)-1)='.'||?)
        ORDER BY name!=?,path LIKE 'tests/%',path,first""",
            (path, path, q, q, q, q, q),
        )
    )


def lexical(db, q):
    """Candidate provider. Scores need only be comparable within this query."""
    words = list(dict.fromkeys(w for w in terms(q) if w not in STOP))[:20]
    if not words:
        return []
    # Common identifier abbreviations, applied to every query.
    abbreviations = {
        "document": "doc",
        "database": "db",
        "configuration": "config",
        "identifier": "id",
        "identifiers": "ids",
    }
    words.extend(
        abbreviations[w]
        for w in words.copy()
        if w in abbreviations and abbreviations[w] not in words
    )
    match = " OR ".join('"' + w + '"' for w in words)
    rows = db.execute(
        """SELECT s.*,f.module,-bm25(search,6,1) AS score FROM search
        JOIN symbols s ON s.rowid=search.rowid JOIN files f USING(path)
        WHERE search MATCH ? ORDER BY score DESC,path,first""",
        (match,),
    )
    identifiers = set(re.findall(r"[\w]+", q.lower()))

    word_set = set(words)

    def score(r):
        name = r["name"].split(".")[-1].lower()
        hits = len(set(terms(name)) & word_set)
        return (
            r["score"]
            + hits * 9
            + (100 if "_" in name or len(identifiers) == 1 else 5) * (name in identifiers)
            + 2 * r["public"]
            + 3 * r["path"].startswith("src/")
            - 4 * is_test(r["path"])
        )

    return sorted(((score(r), r) for r in rows), key=lambda pair: -pair[0])


def graph(db):
    files = dict(db.execute("SELECT module,path FROM files WHERE kind IN ('module','package')"))
    incoming = defaultdict(set)
    for src, target in db.execute(
        "SELECT DISTINCT path,target FROM edges WHERE kind IN ('import','call')"
    ):
        dest = files.get(target) or files.get(target.rpartition(".")[0])
        if dest and src != dest:
            incoming[dest].add(src)
    return incoming


def overview(db, q, work):
    incoming = graph(db)
    groups = defaultdict(list)
    for row in db.execute("""SELECT s.*,module FROM symbols s JOIN files f USING(path)
        WHERE public ORDER BY path,first"""):
        if not q or row["path"].startswith(q) or row["module"].startswith(q):
            groups[row["path"]].append(row)

    def priority(p):
        return (p in work, p.endswith("create_graph.py"), p.startswith("src/"), len(incoming[p]))

    for p in sorted(groups, key=priority, reverse=True):
        rows = groups[p]
        if q:
            yield from map(describe, rows)
        else:
            head = next(r for r in rows if not r["name"])
            names = [r["name"] for r in rows if r["name"] and r["kind"] in ("class", "function")]
            yield [location(head), len(incoming[p]), *names[:6]]


def edges(db, action, q, path):
    # Resolve through current files, never persist destination line numbers.
    matches = symbols(db, q, path if action == "deps" else "") if q else []
    by_file = db.execute(
        "SELECT module,path FROM files WHERE path=? OR module=?", (q or path, q or path)
    ).fetchall()
    if action == "deps":
        sources = [(r["path"], r["name"]) for r in matches] + [(p, "") for _, p in by_file]
        for p, name in dict.fromkeys(sources):
            for e in db.execute(
                """SELECT * FROM edges WHERE path=? AND (?='' OR scope=?)
                  AND kind IN ('import','inherits','call','export') ORDER BY kind='call',first""",
                (p, name, name),
            ):
                yield [location(e), e["scope"], e["kind"], e["target"], e["certainty"]]
        return
    targets = {r["module"] + "." + r["name"] for r in matches}
    for mod, p in by_file:
        targets.update([mod, p])
    # Unqualified attribute matches are candidates, not proven bindings.
    short = q.split(".")[-1]

    def relevant(e):
        t = e["target"]
        if t in targets or t == q or any(t.startswith(m + ".") for m, _ in by_file):
            return True
        return bool(
            short
            and not by_file
            and t.split(".")[-1] == short
            and (not matches or t.split(".")[0] not in ("mmp_kg", "tools", "tests"))
        )

    kinds = {"callers": {"call"}, "implementations": {"inherits"}}
    seen = set()
    # Restrict candidate rows in SQLite before resolving ambiguous names.
    clause = "target=? OR substr(target,-length(?)-1)='.'||?"
    params = [q, short, short]
    if by_file:
        clause = " OR ".join(
            "target=? OR target=? OR substr(target,1,length(?)+1)=?||'.'" for _ in by_file
        )
        params = [val for m, p in by_file for val in (m, p, m, m)]
    for e in db.execute(
        f"""SELECT * FROM edges WHERE {clause}
                           ORDER BY path LIKE 'tests/%', kind!='call',path,first,target""",
        params,
    ):
        if path and not e["path"].startswith(path):
            continue
        if action in kinds and e["kind"] not in kinds[action]:
            continue
        if action == "tests" and not is_test(e["path"]):
            continue
        if not relevant(e):
            continue
        if action in ("impact", "tests"):
            key = (e["path"], e["scope"] if action == "tests" else "")
            if key in seen:
                continue
            seen.add(key)
        label = e["kind"] + ("?" if e["certainty"] == "inferred" else "")
        row = [location(e), e["scope"], label]
        if e["target"].split(".")[-1] != q:
            row.append(e["target"])
        yield row


def task(db, q, work):
    ranked = lexical(db, q)
    if not ranked:
        return
    incoming = graph(db)

    def boost(pair):
        score, r = pair
        return score + 3 * (r["path"] in work) + math.log1p(len(incoming[r["path"]]))

    ranked.sort(key=boost, reverse=True)
    seen = set()
    for _, r in ranked[:3]:
        seen.add((r["path"], r["name"]))
        yield describe(r, brief=True)
    top = ranked[0][1]
    if top["name"]:
        target = top["module"] + "." + top["name"]
        for e in db.execute(
            """SELECT * FROM edges WHERE target=? AND kind IN ('call','inherits')
             ORDER BY path LIKE 'tests/%',path,first""",
            (target,),
        ):
            key = (e["path"], e["scope"])
            if key not in seen:
                yield [location(e), e["scope"], "uses?", top["name"]]
                seen.add(key)
            if len(seen) >= 8:
                break
        for e in db.execute(
            """SELECT * FROM edges WHERE path=? AND scope=? AND
               kind='call' AND target LIKE 'mmp_kg.%' ORDER BY first LIMIT 3""",
            (top["path"], top["name"]),
        ):
            yield [location(e), "calls?", e["target"]]
        test = db.execute(
            """SELECT * FROM edges WHERE path LIKE 'tests/%' AND target=?
                           AND kind='call' ORDER BY first LIMIT 1""",
            (target,),
        ).fetchone()
        if test and (test["path"], test["scope"]) not in seen:
            yield [location(test), test["scope"], "tests?", top["name"]]
            seen.add((test["path"], test["scope"]))
    for _, r in ranked[3:]:
        if (r["path"], r["name"]) not in seen:
            yield describe(r, brief=True)


def changes(db, root, work, base):
    if base:
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", base) or base.startswith("-"):
            raise ValueError("expected a local ref or SHA")
        base = (
            git(root, "rev-parse", "--verify", "--end-of-options", base + "^{commit}")
            .decode()
            .strip()
        )
        work = work | changed(root, base, metadata(db)["sha"])
    patterns = config(root)[0]
    for p in sorted(work):
        if not allowed(p, patterns):
            continue
        rows = list(db.execute("SELECT * FROM symbols WHERE path=? ORDER BY first", (p,)))
        if not rows:
            yield [p, "deleted or unavailable"]
            continue
        diff = git(
            root,
            "--literal-pathspecs",
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "-U0",
            base or "HEAD",
            "--",
            p,
        ).decode(errors="replace")
        spans = [
            (int(a), int(b or 1))
            for a, b in re.findall(r"^@@ .*?\+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE)
        ]
        for row in rows:
            if not spans or any(
                a <= row["last"] and a + max(1, b) > row["first"] for a, b in spans
            ):
                yield describe(row)


def source(db, root, q, path, offset):
    rows = symbols(db, q, path)
    if len(rows) != 1 or not q:
        raise ValueError("select one symbol with qualified name and path")
    row = rows[0]
    p = row["path"]
    item = read(root, p)
    if (
        not item
        or digest(item[1].encode())
        != db.execute("SELECT digest FROM files WHERE path=?", (p,)).fetchone()[0]
    ):
        raise ValueError("source changed, retry")
    lines = item[1].splitlines()[row["first"] - 1 : row["last"]]
    return p, row["first"] + offset, lines[offset:]


def query(index, action, q="", path="", budget=0, limit=20, offset=0):
    budget = budget or BUDGET.get(action, 4000)
    if not (
        128 <= budget <= 32000
        and 1 <= limit <= 500
        and 0 <= offset <= 100000
        and len(q) <= 500
        and len(path) <= 1024
        and action in ACTIONS
    ):
        raise ValueError("budget 128..32000, limit 1..500, offset 0..100000, query <=500")
    if (
        action not in ("map", "status", "changes")
        and not q.strip()
        and not (path and action in ("overview", "deps"))
    ):
        raise ValueError("query required")
    with index.snapshot(validate=action == "status") as (db, stats):
        meta = metadata(db)
        work = set(json.loads(meta["dirty"]))
        out = {"fresh": True, "results": []}
        if action == "status":
            out.update(
                head=stats["sha"],
                dirty=len(work),
                files=db.execute("SELECT count(*) FROM files").fetchone()[0],
                symbols=db.execute("SELECT count(*) FROM symbols WHERE name!=''").fetchone()[0],
                version=[meta[k] for k in ("schema", "config", "parser", "extractor", "sqlite")],
            )
            rows = (
                [r[0], "parse fallback"]
                for r in db.execute("SELECT path FROM files WHERE kind='syntax-error'")
            )
        elif action in ("map", "overview"):
            rows = overview(db, q or path, work if action == "overview" else set())
        elif action == "symbol":
            rows = map(describe, symbols(db, q, path))
        elif action == "search":
            rows = (describe(r) for _, r in lexical(db, q) if r["path"].startswith(path))
        elif action == "task":
            rows = task(db, q, work | {path})
        elif action == "source":
            p, first, lines = source(db, index.root, q, path, offset)
            rows = iter(lines)
        elif action == "changes":
            rows = changes(db, index.root, work, q)
        else:
            rows = edges(db, action, q, path)
        out["est_tokens"] = 0
        for i, row in enumerate(rows, offset if action == "source" else 0):
            if i < offset:
                continue
            if action == "source":
                count = i - offset + 1
                out["results"] = [[f"{p}:{first}-{first + count - 1}", "\n".join(lines[:count])]]
            else:
                out["results"].append(row)
            if i - offset >= limit or estimate(out) + 11 > budget:
                if action == "source" and i > offset:
                    out["results"] = [
                        [f"{p}:{first}-{first + count - 2}", "\n".join(lines[: count - 1])]
                    ]
                else:
                    out["results"].pop()
                out.update(truncated=True, next=i)
                if i == offset:
                    out.update(hint="increase budget")
                break
        # Include the metadata itself in the estimate.
        while out["est_tokens"] != (total := estimate(out)):
            out["est_tokens"] = total
        return out
