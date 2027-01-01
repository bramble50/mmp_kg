# Before repository intelligence

Inspected a clean clone of bramble50/mmp_kg at 14990860b314076d3c75fa0efe2e59d2e1e70e19
(master). Single Python 3.11+ distribution. Of 77 tracked files, 61 Python files
contain 33,067 lines, 1,278 AST class/function definitions, 1,438,182 bytes
(about 359,546 tokens at four UTF-8 bytes/token). Reproduce by grouping
`git ls-files '*.py'` at that revision, summing byte lengths and splitlines,
and counting ClassDef, FunctionDef and AsyncFunctionDef with ast.walk.

| Tree | Python files | Bytes | Role |
|---|---:|---:|---|
| src/mmp_kg |26|544161|Click graph builder, SQLAlchemy connectors, RDKit/mmpdb, pandas, Neo4j, optional ML|
| tests |26|743306|pytest unit and integration tests|
| tools |8|145278|fixture, scaling and experiment utilities, plus a shell downloader|
| docs |1|5437|Sphinx configuration|

Hatchling builds src/mmp_kg. pip installs pyproject extras, without a lockfile.
CI on master, PRs and dispatch runs Ruff, a ChEMBL fixture builder, pytest
on 3.11/3.13 with Neo4j 5.26 and strict Sphinx. README.rst and docs/index.rst
describe the pipeline and graph. No agent config, code index or vendored
tree found. Existing discovery uses Git search and targeted reads. Ignore
virtualenvs, generated Sphinx/API and build output, coverage, caches, ChEMBL
data, graph work files and local settings including .env examples.

## Retrieval probes selected before implementation

Compare focused identifier searches + nearby lines against structural results.
Score paths and names, including cross-file evidence. Probe the CLI to build_graph
path, check_reuse_provenance, ChemSqlDb.resolve_doc_ids, endpoint_targets,
document_key ordering tests, canonical_pair_frame grouping, resolve_transforms
callers, split_censored_measurements usage, fit_train_only consumers,
assert_no_compound_crosses in both runners, training_rule_statistics in baselines
and export_graph impact. Include a vocabulary mismatch. Do not use total source
size as the exploration baseline.
