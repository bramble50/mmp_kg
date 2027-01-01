# Retrieval benchmark

Run `./repo-intel benchmark` after setup. The JSON includes timings, counts
and each task. The following run used Python 3.13 on macOS, application
revision `1499086`, with the tooling present as local edits. Numbers are
retrieval estimates. No model, billing data or provider tokenizer was used.

## Result

Across twelve discovery tasks, indexed output used **639 estimated tokens**
against **2,073** for targeted search and short reads, a **69.2% reduction**.
This falls short of 70%. Lean search with only matching lines and enclosing
headers used **641**. A single serialized MCP tools/list response adds
about **213**. Counting that once brings indexed context to 852, 58.9%
below short reads and 32.9% above lean search. For known literals with
little ambiguity, prefer a direct search. Use structural queries when the
caller, dependency or test location matters.

| Task | Search + reads | Hits + headers | Index |
|---|---:|---:|---:|
| Trace CLI into build_graph | 273 | 73 | 97 |
| Guard against stale mmpdb reuse | 145 | 40 | 85 |
| Resolve ChEMBL document identifiers | 114 | 29 | 65 |
| Find endpoint targets and assay schema | 136 | 39 | 51 |
| Document key ordering tests | 79 | 21 | 40 |
| Investigate canonical pair grouping | 95 | 21 | 40 |
| Production callers of resolve_transforms | 253 | 101 | 51 |
| Refactor split_censored_measurements callers | 229 | 81 | 52 |
| Train-only scaling in both runners | 203 | 59 | 38 |
| Both runners' compound overlap checks | 169 | 50 | 38 |
| Review impact of training_rule_statistics | 216 | 71 | 44 |
| Review export_graph runner impact | 161 | 56 | 38 |

All three approaches matched 18/18 expected task-file pairs and 21/21
task-file-symbol pairs, missing zero of 14 marked dependent pairs.
The two search strategies gave 3 unmatched rows of 25 and one extra file.
Indexed retrieval gave 1 unmatched row of 22 and no extra files.
These are proxies for relevance. Matching a name does not prove complete
understanding or establish all runtime dependencies.

## Method and costs

[Fixed probes](benchmark.py) use task-specific Git grep expressions and
path scopes, including focused test-name searches. The first baseline
returns up to six hits, followed by a six-line window around each hit and
the nearest declaration if outside it. The lean variant drops windows.
Count one search plus one batched read per file, 31 operations overall.
Index queries use one call per task (12 total), up to two rows, one for
test lookups. All strategies use the same expected file stems and symbols.
A plus sign marks required dependencies. The queries were tuned on these
probes. Results measure discovery, not full edits or held-out accuracy.

Count four UTF-8 bytes per estimated token, rounding up per task. Include
the compact JSON response but exclude RPC framing, startup instructions,
follow-up code reads, generation, model-specific tokenization and caching.
Tool definitions are measured separately from the SDK's live list response.
The client may expose or defer them differently.

The macOS scratch build took 2.03 s and 5,398,528 bytes. Invalidating one
file's digest and stat stamp in that copy forced a 325 ms reparse of
`create_graph.py` without modifying project files. Median retrieval took
125 ms indexed versus 94 ms with windows and 96 ms lean. These are single
local runs including Git freshness checks, excluding client startup and
transport. Other tests were running. Expect platform and load variation.
A disposable Linux container on Python 3.11 returned the same counts.
Its clean checkout took 1.39 s for a full build, 32 ms for one reparse,
and 5,394,432 bytes. Median queries took 15.6 ms indexed, 6.5 ms with
windows and 6.9 ms lean. Hosted Actions runtime and actual agent input
tokens remain unmeasured.

## Where semantics could help

Three separate paraphrase probes all missed their expected symbol in the
first three results. Normalization and test contamination missed
`fit_train_only`, stale cached database missed `check_reuse_provenance`,
and assays measuring the same biological target missed `endpoint_targets`.
These misses justify testing better vocabulary matching. No embedding
system was evaluated, so its benefit remains unknown.

Start with a held-out set of paraphrases and local vocabulary expansion.
If misses persist, compare a local semantic candidate provider against
`query.lexical` and combine rankings before `task` expands graph links.
Keep source retrieval hash-checked and evaluate recall, irrelevant rows,
latency, index size and total context including definitions. Add vector
storage or generated summaries only after demonstrating a net benefit.
