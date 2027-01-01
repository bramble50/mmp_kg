# Working in mmp_kg

From the root, use the optional read-only `repo-intel` MCP tool `repo`
(or `./repo-intel ACTION [QUERY]`). Start with `status`, then `task` with
a short description and relevant identifiers. Narrow with `symbol`, `deps`,
`callers`, `impact` and `tests`. Request `source` only for necessary bodies.
`?` marks inferred links. Follow `next` as `offset`, increase `budget` or
use Git search and direct reads whenever evidence is incomplete or tools fail.

Make focused edits with native tools. Run affected pytest cases and Ruff.
Review staged and unstaged diffs plus new files. Use disposable databases
for integration tests. See [application guide](tools/repo_intel/ARCHITECTURE.md)
or [tool setup](tools/repo_intel/README.md) as needed.
