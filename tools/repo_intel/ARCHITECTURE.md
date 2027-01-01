# Where to start in mmp_kg

Human-maintained guide. For current signatures and line ranges use
`./repo-intel map`, then `overview mmp_kg.utils` or a narrower module.

## Build a graph

* The console script in [pyproject.toml](../../pyproject.toml) enters
  [create_graph.cli](../../src/mmp_kg/create_graph.py). Follow `build_graph`
  and `check_reuse_provenance` for stage ordering and reuse checks.
  [Settings](../../src/mmp_kg/settings.py) uses pydantic-settings.
* [Connectors](../../src/mmp_kg/connectors/) dispatch ChEMBL and mmpdb
  SQL through `get_dbase`. For an identifier bug start at
  `ChemSqlDb.resolve_doc_ids` and `tests/test_chembl_queries.py`.
* [mmpdb_utils](../../src/mmp_kg/utils/mmpdb_utils.py) writes SMILES
  and properties, runs fragment/index and exports pandas frames. For
  measurement changes trace `split_censored_measurements`, `resolve_transforms`
  and the parallel accounting in `censoring` and `censored_edges`.
* [Provenance](../../src/mmp_kg/utils/provenance.py) carries document identity.
  [Endpoints](../../src/mmp_kg/utils/endpoints.py) groups assays and records
  targets. Before changing a key trace its SQL source, exported frame and
  [Neo4j loader](../../src/mmp_kg/utils/neo4j_loader.py) MERGE keys.
  Check `canonical_pair_frame`, direction and delta tests together.
  [Graph schema and pipeline](../../docs/index.rst) explain the relationships.

## Analyse an existing graph

[ML modules](../../src/mmp_kg/ml/) export data, split compounds, fit scales,
construct features and report results. Check both `tools/run_ml_baselines.py`
and `tools/run_ml_experiment.py` for consumers of `export_graph`, `run_split`
and `fit_train_only`. Review leakage safeguards before changing train/test
boundaries. PyTorch and scikit-learn are optional. See the
[project README](../../README.rst) for data, graph and experiment commands.

## Validate a change

Use a separate application environment with `pip install -e '.[dev]'`.
Run `pytest tests/test_endpoints.py -k target` for a focused example,
then `ruff check .` and `pytest --strict-markers`. Add the ml extra for
optional model tests. Inspect skips. [CI](../../.github/workflows/ci.yml)
builds a ChEMBL slice with `tools/build_test_fixture.py`, supplies disposable
Neo4j 5.26 and runs Python 3.11/3.13. Never point integration tests at
production. With the docs extra, use
`make -C docs html SPHINXOPTS="-W --keep-going -n"`.
