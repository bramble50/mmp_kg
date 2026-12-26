======
MMP_KG
======

.. image:: https://github.com/bramble50/mmp_kg/actions/workflows/ci.yml/badge.svg
   :target: https://github.com/bramble50/mmp_kg/actions/workflows/ci.yml
   :alt: CI status

Create and analyse a matched molecular pair (MMP) knowledge graph in Neo4j.

MMP_KG builds a Neo4j graph of chemical matched molecular pair data from ChEMBL,
using `mmpdb <https://github.com/rdkit/mmpdb>`_ to find the pairs. MMP data is
naturally a graph — compounds linked through the scaffolds they share and the
fragments that are interchangeable between them — and putting it in Neo4j makes
it possible to run graph algorithms over medicinal-chemistry transformation
rules.

Requirements
============

- Python >= 3.11
- Neo4j >= 5.x (tested on 5.26.0 Community)
- A ChEMBL SQLite dump (tested on ChEMBL 37)
- Neo4j Graph Data Science >= 2.13, for the analysis notebook only

Python dependencies (``mmpdb``, ``rdkit``, ``neo4j``, ``pandas``,
``SQLAlchemy``, ``pydantic-settings``, ``click``) are installed with the
package.

Installation
============

.. code-block:: console

    git clone https://github.com/bramble50/mmp_kg.git
    cd mmp_kg
    python -m venv .venv && source .venv/bin/activate
    pip install -e '.[dev,notebook]'

Unlike version 0.1, nothing has to be edited before installation.

Getting the data
================

.. code-block:: console

    ./tools/fetch_chembl_dump.sh            # ~5.4 GiB download, ~30 GB unpacked

The script resolves the latest release, verifies the published SHA256, resumes
interrupted transfers and unpacks the database. It prints the environment
variable to set when it finishes.

Configuration
=============

Configuration comes from the environment, or from a ``.env`` file in the working
directory. See ``.env.example``:

.. code-block:: ini

    MMPKG_CHEMBL_SQLITE_DB=/data/chembl/chembl_37.db
    MMPKG_NEO4J_URI=bolt://localhost:7687
    MMPKG_NEO4J_USER=neo4j
    MMPKG_NEO4J_PASSWORD=change-me
    MMPKG_TEMP_DIR=./mmpkg_work

Running a Neo4j to load into
----------------------------

.. code-block:: console

    docker run --rm -p 7474:7474 -p 7687:7687 \
      -e NEO4J_AUTH=neo4j/change-me \
      -e NEO4J_PLUGINS='["graph-data-science"]' \
      neo4j:5.26

Usage
=====

.. code-block:: console

    create_graph --doc-id CHEMBL3301361 -v

``--doc-id`` accepts either a ChEMBL document id (``CHEMBL3301361``) or the
dump's internal integer ``doc_id``, and may be repeated. Everything is written
into a single graph and every write is a ``MERGE``, so loading more documents
adds to the graph and re-running a document changes nothing.

Useful options:

``--assay-type``
    ChEMBL ``assay_type`` codes to include. The default is ``A`` (ADME) and
    ``P`` (physicochemical). Version 0.1 used ``A`` alone, which silently
    excluded logD and solubility — usually the most useful MMP properties.

``--skip-mmpdb``
    Reuse an existing mmpdb database instead of rebuilding it.

``--no-load``
    Build and export without writing to Neo4j.

``--write-csv``
    Also write each exported node/edge set as a CSV.

What the pipeline does
======================

1. Query ChEMBL for every assay on the given document(s) and every compound
   measured in them.
2. Write a SMILES file and a properties file (one column per assay).
3. ``mmpdb fragment`` -> a ``.fragdb``, then ``mmpdb index --properties`` -> an
   mmpdb database.
4. Reshape that database into nodes and edges with the SQL in
   ``mmp_kg.connectors.mmpdb_sql``.
5. Load them into Neo4j in batches through the official driver.

The graph
=========

==================== ================== ===================================================
Element              Type               Notes
==================== ================== ===================================================
Compound             node               ``public_id`` (key), ``smiles``
Fragment             node               ``smiles`` (key), ``num_heavies``
Environment          node               ``smarts`` (key), ``pseudosmiles``
IS_MMP_OF            Compound->Compound the pair relationship
IS_FRAGMENT_OF       Compound->Fragment
IS_IN_ENVIRONMENT    Fragment->Env
MMP_RULE_ENVIRONMENT Fragment->Fragment one per rule statistic: ``avg``, ``median``,
                                        ``std``, ``count``, ``p_value``, ``paired_t``,
                                        ``radius``, ``property_name`` ...
==================== ================== ===================================================

Analysis
========

``notebooks/mmpkg_analysis.ipynb`` runs node similarity, degree, weighted
PageRank, Adamic-Adar link prediction and a comparison against Morgan and MACCS
fingerprint similarity. ``notebooks/nodes2020.ipynb`` is the original Neo4j
NODES 2020 notebook, kept as a record; it targets Neo4j 3.5 and will not run
against a current server.

Testing
=======

.. code-block:: console

    python tools/build_test_fixture.py -o tests/data/chembl_fixture.db
    pytest

The fixture is a small, schema-faithful slice of real ChEMBL data (one
document), so the SQL is exercised for real without the 30 GB dump. Building it
takes a few minutes and makes about sixty requests to the EBI API, each retried
if the response is cut short or comes back as one of the HTTP 500 bursts that
endpoint produces; the database is written only once every row has arrived, so
a failed build leaves no partial fixture behind. ``--page-size`` and
``--retries`` tune that if the API is having a bad day.

The Neo4j tests skip unless ``MMPKG_NEO4J_URI`` points at a reachable server;
they label their own nodes with a ``mmpkg-test-`` identifier prefix that mmpdb
never produces, and remove their own data afterwards.

Documentation
=============

.. code-block:: console

    pip install -e '.[docs]'
    cd docs && make html      # output in build/sphinx/html

The API reference is generated at build time by ``sphinx.ext.apidoc``, so there
is no separate ``sphinx-apidoc`` step and Read the Docs needs no pre-build
command. ``make html SPHINXOPTS="-W -n"`` builds in strict, nitpicky mode, which
is how the docs are kept clean.

Licence
=======

GPLv3. See `LICENSE.txt <https://github.com/bramble50/mmp_kg/blob/master/LICENSE.txt>`_.
