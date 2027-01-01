# Repository intelligence

[Application guide](ARCHITECTURE.md) · [Baseline](BASELINE.md) ·
[Component decisions](DECISIONS.md) · [Measurements](BENCHMARK.md)

## Start from the checkout root

Use macOS or Linux, Git, and Python 3.11+ with venv, pip and SQLite FTS5.
The tooling is optional. Neither the application nor its wheel imports it.

```sh
./repo-intel setup
```

This installs the pinned MCP SDK and its dependencies into an ignored
`.venv-repo-intel`, tries a shared snapshot, reconciles local changes and
checks both project entries, stdio negotiation, tool discovery, status and
a real symbol lookup. Look for `"ready":true`. With an existing environment
use `setup --offline`. All index and query commands except remote sync work
with Python's standard library and Git alone.

For downloads, install [GitHub CLI](https://cli.github.com/), use your
existing login or `gh auth login` in a terminal, then `./repo-intel sync`.
No credentials belong in the repository. If gh, internet, permission, a
compatible artifact or its Git history is missing, the local path still works.

### Agent verification

Open the root as a trusted checkout after reviewing the launcher and configs.
Restart any already-open agent so it picks up project settings.

* [Codex](https://developers.openai.com/codex/mcp/) reads
  `.codex/config.toml` in trusted projects. Run `codex mcp get repo-intel`
  and check `/mcp` in a session.
* [Claude Code](https://code.claude.com/docs/en/mcp) reads `.mcp.json`.
  Approve the project server in Claude when prompted, then run
  `claude mcp get repo-intel` or `/mcp`. [CLAUDE.md imports AGENTS.md](https://code.claude.com/docs/en/memory).
* In either client ask it to call `repo` with `{"action":"status"}`, then
  `{"action":"callers","q":"fit_train_only","path":"tools/"}`.
  Expect both experiment runners. `./repo-intel check` tests the same local
  server independently of agent login or trust decisions.

## Retrieve only what you need

```sh
./repo-intel status
./repo-intel map --budget 1000
./repo-intel overview mmp_kg.ml.splits
./repo-intel task 'trace build_graph reuse checks' --limit 6
./repo-intel search 'pair direction' --path src/
./repo-intel symbol ChemSqlDb.resolve_doc_ids
./repo-intel source build_graph --limit 30 --offset 0
./repo-intel refs document_key
./repo-intel deps build_graph
./repo-intel callers resolve_transforms --path src/
./repo-intel implementations ChemDb
./repo-intel impact src/mmp_kg/ml/export.py
./repo-intel tests canonical_pair_frame
./repo-intel changes origin/master
```

One read-only MCP tool exposes the same fourteen actions. Pass the action
name, optional positional query as `q` and CLI flags as named arguments.
`path` selects a file for symbol/source, filters results by prefix for
search and reverse lookups, or boosts a working file for task. `changes`
defaults to HEAD and accepts a local branch or SHA. It reports current
ranges overlapping changed hunks and labels absent files. Use Git diff for
removed definitions. `impact` groups direct dependents by file. Follow
with `refs` and `callers` for individual sites.

Rows start with a relative path and inclusive lines. Map rows give incoming
file count and up to six public names. Task maps show compact signatures. Use symbol, overview or search for types,
with default expressions elided and long signatures capped. Imports, exports
and documentation mentions are syntax observations. A question mark or
`inferred` marks possible runtime relationships. Inspect actual code for
dynamic dispatch, local shadowing, re-exports and indirect pytest fixtures.
No Python code is executed to resolve names. Non-Python text and syntax
failures get lexical file-level results. Status lists parse failures.

Budgets count compact JSON at four UTF-8 bytes per estimated token. Defaults
are 1,000 for map, 1,500 for overview, 4,000 for task and other actions,
8,000 for source. Set `budget` from 128 to 32,000, and `limit` from 1 to
500 (default 20). When `truncated` is present, pass `next` as the next `offset` in
rows or source lines. Restart pagination after edits. Increase the budget
or use native file reads for an oversized row. Choose a qualified symbol
and path for ambiguous names.

## Operation and security

* `./repo-intel index` validates and refreshes. `rebuild` discards cached
  facts and reconstructs them. `sync --offline` skips GitHub. `serve`
  runs stdio until the client disconnects. Nothing listens on a port.
* `store.py` serializes clients with a POSIX file lock in `.repo-intel/`.
  Each query checks Git porcelain status, prior dirty paths and commit
  deltas. Clean files are not reread. Changed timestamps trigger SHA-256
  checks. A transaction replaces the changed files' symbols, outgoing edges
  and FTS rows. Full replacements use an atomic rename. Reverse lookups
  resolve against current names. Source reads recheck content hashes.
  Freshness is as of the query snapshot. Avoid concurrent branch switches,
  sparse checkouts and Git's assume-unchanged or skip-worktree flags.
* `extract.py` stores Python AST facts, term sets and relative locations.
  `query.py` ranks FTS5 results by BM25, identifier overlap, public API,
  incoming files, dirty/working paths and direct relationships. Directory
  prefixes and dotted modules group files. The database has code-derived
  information and must be protected like the checkout. Never commit it.
* Git ignores, hidden paths, symlinks, common credential names, binaries,
  generated, vendor and data trees, unsupported extensions and files above
  512 KiB are skipped. Add sensitive or noisy paths to
  [the exclusion file](../../.repo-intelignore) before indexing. Patterns
  are case-sensitive Python fnmatch against repository-relative paths,
  with no negation. This is not a general secret scanner. Do not embed
  secrets in source. Run `rebuild` to discard previous local cache pages.
* [The workflow](../../.github/workflows/repo-intel.yml) handles pushes to
  master and manual full rebuilds on master only. It checks the tip and
  uploads two files from a clean checkout for 14 days. No PR publishing.
  No AI provider, external database, model, daemon or additional hosting.
  Only standard Actions compute/storage and developer disk are used.
* `share.py` binds downloads to this origin, default branch, workflow ID
  and path, successful push/dispatch runs and matching head repository.
  It selects by first-parent history of local origin/master, considering
  50 successful runs and 1,000 commits. Fetch normally to advance that ref.
  Expired or unverifiable downloads are skipped. Validate the
  [Actions artifact digest](https://docs.github.com/en/rest/actions/artifacts),
  two-member archive, 64 MiB limits, manifest, commit, SQLite integrity,
  clean metadata and version before using a seed. Trust ultimately rests
  with GitHub and the maintainers of master. Local changes never upload.
  Forks use local mode. Update both workflow and pinned identity upon rename.
* Change SCHEMA and the workflow artifact name together for format changes.
  Bump CONFIG or extractor version for filtering or parsing changes.
  Compatible Python minors share AST facts and retry syntax failures.
  POSIX descriptor traversal and locking require WSL on Windows.

## Checks and recovery

```sh
.venv-repo-intel/bin/python -m unittest discover -s tools/repo_intel/tests -v
./repo-intel benchmark
```

If SDK installation fails check the interpreter, binary wheel availability
and PyPI access. On systems without FTS5 choose another Python distribution.
If an agent cannot connect, run `./repo-intel check` from the root, inspect
project trust and ensure the client has Python and Git on PATH. Rebuild
after corruption or unusual Git changes. Continue using Git and pytest if
intelligence is unavailable.

To remove locally, close MCP sessions and delete only `.repo-intel/` and
`.venv-repo-intel/`. Disable the server in your client if desired.
For team removal also remove its two project entries, workflow, launcher,
tool directory, exclusion file and related instruction/ignore lines.
Existing Actions artifacts expire automatically.
