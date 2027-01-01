# Component choice

Reviewed before implementation for this Python-only package. Links point to
upstream maintenance, licence and compatibility information.

* [CPython ast](https://docs.python.org/3/library/ast.html) (PSF, matches
  supported Python 3.11+) gives signatures and end positions without executing
  project imports. [SQLite FTS5](https://sqlite.org/fts5.html) (public domain,
  maintained with SQLite) supports portable local transactions and lexical
  retrieval. Require an FTS5-enabled build. Reparse changed files. Resolve
  names against current definitions at query time so deletions cannot leave
  cached destination ranges behind.
* [Tree-sitter](https://github.com/tree-sitter/tree-sitter/releases) (MIT,
  active 0.27 series, Python grammar available) offers incremental syntax and
  multilingual support. File-level invalidation suffices here. Avoid grammar
  wheel/version coordination until another language warrants it.
* [LSP](https://microsoft.github.io/language-server-protocol/) is an active
  protocol, not an index format. [Serena](https://github.com/oraios/serena)
  (GPL-3.0-or-later, SolidLSP MIT) already provides Python language-server
  navigation and MCP editing. Live environments and server-specific state
  complicate portable CI snapshots. Prefer a language server for interactive
  type resolution when needed.
* [Aider](https://github.com/Aider-AI/aider/releases) (Apache-2.0, published
  releases, Python support) motivates [budgeted graph maps](https://aider.chat/docs/repomap.html).
  Borrow the idea, avoid coupling the index to an agent's session or release cycle.
* [Official Python MCP SDK](https://github.com/modelcontextprotocol/python-sdk)
  (MIT, [v2](https://pypi.org/project/mcp/) supports Python 3.11+) handles
  negotiation, validation and stdio. Isolate from application dependencies.
  Git and optional GitHub CLI provide change detection and authenticated downloads.
