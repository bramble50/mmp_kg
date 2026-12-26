=========
Changelog
=========

Unreleased
==========

Test fixture builder
--------------------

- ``tools/build_test_fixture.py`` retries each request. A page cut short in
  transit (``IncompleteRead``), a dropped connection, or one of the HTTP 500
  bursts the EBI API produces is now retried with backoff instead of failing
  the build. This is what had been breaking CI: the ``fixture`` job failed on
  every attempt, and because the test matrix depends on it, the whole suite was
  skipped rather than run.
- Pages are 200 rows rather than 1000. The large responses were routinely
  truncated in transit -- the CI failure was ``IncompleteRead(253887 bytes
  read, 1300800 more expected)`` -- and a smaller page arrives intact.
  ``--page-size`` and ``--retries`` expose both.
- Paging no longer stops early on a short page. It previously returned whatever
  it had, which produced a fixture smaller than the dataset and a test suite
  that passed against it; it now reports how many rows are missing and fails.
- Rows served twice by overlapping paging are no longer counted twice.
- Activities keep ChEMBL's own ``activity_id`` rather than being numbered from
  one, so a measurement carries the same key whatever order the API paged it
  in, matching how ``molregno`` and ``assay_id`` are already handled.
- The database is built in a temporary file and moved into place only once it
  is complete, so a failure part-way through cannot leave a partial fixture
  where the tests, or a CI cache, would take it for a good one.
- ``tests/test_fixture_builder.py`` covers the above; the builder previously
  had no tests.
- CI checks the built fixture is usable before publishing it, and the
  ``fixture`` job has a 30-minute timeout.

Version 0.2.0
=============

Brings the pipeline back to working order on current libraries. The ChEMBL and
mmpdb SQL is substantially the same; everything around it was rebuilt.

Dependencies
------------

- Requires Python >= 3.11, Neo4j >= 5.x and mmpdb >= 3.1.6.
- Replaced PyScaffold ``setup.py``/``setup.cfg`` with ``pyproject.toml``
  (hatchling). ``requirements.txt`` removed; dependencies are declared in
  ``pyproject.toml``.
- Dropped ``py2neo`` (end of life since October 2023) for the official ``neo4j``
  driver.
- Updated for pandas 2/3, SQLAlchemy 2.x and current RDKit.

mmpdb 3.x
---------

- mmpdb 3.0 replaced the ``.fragment`` file with a SQLite ``.fragdb``; the
  pipeline now produces and indexes a fragdb.
- mmpdb 3.x removed ``environment_fingerprint.fingerprint``. Environment nodes
  and rule-environment edges now carry ``pseudosmiles`` and ``smarts`` instead.
- Rule statistics gained ``q3``; rule environments gained ``num_pairs``. Both
  are now exported.

Neo4j
-----

- Replaced the ``neo4j-import`` tool, which no longer exists, with batched
  ``UNWIND``/``MERGE`` writes through the driver. The server stays online, loads
  are idempotent, and one graph accumulates across documents.
- Added uniqueness constraints on ``Compound``, ``Fragment`` and
  ``Environment``, and an index on ``MMP_RULE_ENVIRONMENT.stat_id``.
- Removed the half-finished ``neo4j-admin`` and Docker helpers.

Configuration and CLI
---------------------

- ``config.py``, which had to be edited before installation and contained
  absolute local paths, is replaced by environment-driven settings
  (``MMPKG_*``, or a ``.env`` file).
- ``create_graph`` is now a click command. ``--doc-id`` is repeatable and
  accepts ChEMBL document ids as well as integer ``doc_id`` values;
  ``--skip-mmpdb`` and ``--mmpdb-file`` work as the 0.1 README described but
  the code did not implement.
- ChEMBL parameters are bound rather than interpolated into the SQL.
- The default assay selection is now ``A`` and ``P``. Version 0.1 filtered on
  ``assay_type = 'A'`` alone, which excluded logD and solubility.

Fixes
-----

- ``mmpdb_utils.py`` did not parse: ``if output_filename = None`` (twice), an
  unclosed parenthesis, an undefined ``output_path``, and a positional argument
  after a keyword argument. The 0.1 pipeline could not have run as committed.
- ``setup.cfg`` declared the MIT licence against a GPLv3 ``LICENSE.txt``.

Documentation
-------------

- ``docs/conf.py`` imported ``pkg_resources``, which setuptools has removed, so
  the Sphinx build failed outright. Version and release are now read with
  ``importlib.metadata``, and the hand-rolled ``sphinx-apidoc`` invocation is
  replaced by the built-in ``sphinx.ext.apidoc`` extension (Sphinx >= 8.2).
- ``master_doc`` renamed to ``root_doc``; ``setup.py docs`` references removed.
- Replaced the 200-line PyScaffold makefile, which hard-coded every builder and
  duplicated the apidoc step, with the standard ``sphinx-build -M`` makefile.
- Trimmed ``intersphinx_mapping`` to the projects the package actually uses and
  corrected the URLs; several of the old ones no longer serve an inventory.
- ``LICENSE.txt`` is now included with ``literalinclude`` rather than parsed as
  reStructuredText.
- Replaced the PyScaffold placeholder text in ``docs/index.rst`` with a
  description of the pipeline, the graph schema and configuration.
- Added a ``docs`` extra. ``make html SPHINXOPTS="-W -n"`` is clean.

Testing and tooling
-------------------

- Replaced the PyScaffold Fibonacci stub with 26 tests covering the ChEMBL SQL,
  the mmpdb pipeline, the export queries and the Neo4j loader.
- ``tools/build_test_fixture.py`` builds a small, schema-faithful ChEMBL fixture
  from the REST API.
- ``tools/fetch_chembl_dump.sh`` downloads, verifies and unpacks a full dump.
- ``notebooks/mmpkg_analysis.ipynb`` ports the NODES 2020 analysis to the
  current GDS; ``notebooks/nodes2020.ipynb`` is kept as a record.

Version 0.1
===========

- Initial ChEMBL -> mmpdb -> Neo4j pipeline, presented at Neo4j NODES 2020.
