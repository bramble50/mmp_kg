"""Fixed discovery probes. No model calls or repository mutations."""

import contextlib
import json
import math
import re
import statistics
import tempfile
import time
from pathlib import Path

from .query import encode, estimate, query
from .store import Index, connect, git, metadata, read

# question, conventional search pattern/scope, indexed action/query,
# expected file:symbol pairs. A leading + marks a required dependent.
PROBES = [
    (
        "Trace CLI into build_graph",
        "(def cli|build_graph\\()",
        "src",
        "task",
        "Trace cli into build_graph",
        "create_graph:cli +create_graph:build_graph",
    ),
    (
        "Guard against stale mmpdb reuse",
        "check_reuse_provenance\\(",
        "src",
        "task",
        "check_reuse_provenance build_graph",
        "create_graph:check_reuse_provenance +create_graph:build_graph",
    ),
    (
        "Resolve ChEMBL document identifiers",
        "def resolve_doc_ids",
        "src",
        "task",
        "Resolve ChEMBL document IDs",
        "chembl_sql:resolve_doc_ids",
    ),
    (
        "Find endpoint targets and assay schema",
        "def endpoint_targets|class AssayColumn",
        "src",
        "task",
        "endpoint_targets AssayColumn",
        "endpoints:endpoint_targets endpoints:AssayColumn",
    ),
    (
        "Document key ordering tests",
        "def test_.*(document_key.*order|order.*document_key)",
        "tests",
        "tests",
        "document_key",
        "test_document_provenance:test_document_key_is_order_independent",
    ),
    (
        "Investigate canonical pair grouping",
        "def test_.*(canonical_pair.*group|group.*canonical_pair)",
        "tests",
        "tests",
        "canonical_pair_frame",
        "test_neo4j_loader:test_canonical_pair_frame_orders_and_groups",
    ),
    (
        "Production callers of resolve_transforms",
        "resolve_transforms\\(",
        "src",
        "callers",
        "resolve_transforms",
        "+censoring:from_assay_data +mmpdb_utils:write_properties_file",
    ),
    (
        "Refactor split_censored_measurements callers",
        "split_censored_measurements\\(",
        "src",
        "callers",
        "split_censored_measurements",
        "+censoring:from_assay_data +mmpdb_utils:drop_censored_measurements",
    ),
    (
        "Train-only scaling in both runners",
        "fit_train_only\\(",
        "tools/run_ml*.py",
        "callers",
        "fit_train_only",
        "+run_ml_baselines:run_split +run_ml_experiment:run_split",
    ),
    (
        "Both runners' compound overlap checks",
        "assert_no_compound_crosses\\(",
        "tools/run_ml*.py",
        "callers",
        "assert_no_compound_crosses",
        "+run_ml_baselines:run_split +run_ml_experiment:run_split",
    ),
    (
        "Review impact of training_rule_statistics",
        "training_rule_statistics\\(",
        "src",
        "callers",
        "training_rule_statistics",
        "+baselines:fragment_pair_mean +leakage:audit_against_stored",
    ),
    (
        "Review export_graph runner impact",
        "export_graph\\(",
        "tools/run_ml*.py",
        "impact",
        "export_graph",
        "+run_ml_baselines:main +run_ml_experiment:main",
    ),
]


def conventional(root, pattern, scope, lean=False):
    # One focused git grep then short windows and the nearest enclosing header.
    raw = git(root, "grep", "-n", "-E", pattern, "--", scope).decode().splitlines()[:6]
    files = {}
    rows = []
    for line in raw:
        p, num, _ = line.split(":", 2)
        if p not in files:
            files[p] = read(root, p)[1].splitlines()
        lines = files[p]
        i = int(num) - 1
        start = max(i - 2, 0)
        header = next(
            (x for x in reversed(lines[: i + 1]) if re.match(r"\s*(async )?(class|def) ", x)), ""
        )
        if lean:
            rows.append((p, line + ("\n" + header if header and header not in line else "")))
            continue
        snippet = lines[start : i + 4]
        if header and header not in snippet:
            snippet.insert(0, header)
        rows.append((p, line + "\n" + "\n".join(snippet)))
    return rows, math.ceil(sum(len(x.encode()) + 1 for _, x in rows) / 4), 1 + len(files)


def score(rows, gold):
    expected = {tuple(x.lstrip("+").split(":")) for x in gold.split()}
    deps = {tuple(x[1:].split(":")) for x in gold.split() if x.startswith("+")}
    found = set()
    paths = set()
    extra = 0
    for path, text in rows:
        stem = Path(path).stem
        paths.add(stem)
        hits = {(p, n) for p, n in expected if p == stem and re.search(r"\b" + n + r"\b", text)}
        found.update(hits)
        extra += int(not hits)
    files = {p for p, _ in expected}
    return {
        "files": len(files & paths),
        "symbols": len(found),
        "missed_deps": len(deps - found),
        "extra_rows": extra,
        "rows": len(rows),
        "extra_files": len(paths - files),
    }


def millis(start):
    return round(1000 * (time.perf_counter() - start), 2)


def run(index, overhead):
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Index(index.root, Path(tmp))
        start = time.perf_counter()
        with scratch.snapshot(rebuild=True):
            pass
        initial = millis(start)
        # Force one content miss without editing the actual checkout.
        with contextlib.closing(connect(scratch.path)) as db, db:
            path = "src/mmp_kg/create_graph.py"
            changed = json.loads(metadata(db)["dirty"]) + [path]
            db.execute("UPDATE files SET digest='',stamp='' WHERE path=?", (path,))
            db.execute("UPDATE meta SET value=? WHERE key='dirty'", (json.dumps(changed),))
        start = time.perf_counter()
        with scratch.snapshot() as (_, stats):
            if stats["updated"] != 1:
                raise RuntimeError("checkout changed during measurement")
        incremental = millis(start)
        size = scratch.path.stat().st_size
    report = {
        "full_ms": initial,
        "one_reparse_ms": incremental,
        "bytes": size,
        "tool_est_tokens": overhead,
        "github_ms": None,
        "actual_tokens": None,
    }
    results = {"grep": [], "lean": [], "index": []}
    for title, pattern, scope, action, q, gold in PROBES:
        for method, items in results.items():
            start = time.perf_counter()
            if method != "index":
                rows, tokens, ops = conventional(index.root, pattern, scope, method == "lean")
            else:
                prefix = scope.split("*")[0] if action in ("callers", "impact") else ""
                output = query(index, action, q, path=prefix, limit=1 if action == "tests" else 2)
                rows = [(r[0].split(":")[0], encode(r)) for r in output["results"]]
                tokens, ops = estimate(output), 1
            items.append(
                dict(task=title, ms=millis(start), tokens=tokens, ops=ops, **score(rows, gold))
            )
    for method, items in results.items():
        report[method] = {k: sum(x[k] for x in items) for k in items[0] if k not in ("task", "ms")}
        report[method]["median_ms"] = round(statistics.median(x["ms"] for x in items), 2)
    report["reduction_pct"] = round(
        100 * (1 - report["index"]["tokens"] / report["grep"]["tokens"]), 1
    )
    report["paraphrases_top3"] = {}
    for phrase, expected in [
        ("prevent test set contamination during normalization", "fit_train_only"),
        ("reject stale cached database", "check_reuse_provenance"),
        ("group assays measuring same biological target", "endpoint_targets"),
    ]:
        response = query(index, "task", phrase, limit=3)
        report["paraphrases_top3"][phrase] = {
            "expected": expected,
            "hit": expected in encode(response["results"]),
        }
    report["tasks"] = results
    print(json.dumps(report, indent=2))
