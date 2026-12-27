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

``--property-scale``
    Scales to write for each assay; repeatable, default all three. See
    `Property scales`_.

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
   ``mmp_kg.connectors.mmpdb_sql``, and attach the ChEMBL document provenance
   (``mmp_kg.utils.provenance``).
5. Load them into Neo4j in batches through the official driver.

The graph
=========

====================== ================== =====================================================
Element                Type               Notes
====================== ================== =====================================================
Compound               node               ``public_id`` (key), ``smiles``
Fragment               node               ``smiles`` (key), ``num_heavies``
Environment            node               ``smarts`` (key), ``pseudosmiles``, ``parent_smarts``
Document               node               ``chembl_id`` (key), the ChEMBL document
IS_MMP_OF              Compound->Compound the pair relationship
IS_FRAGMENT_OF         Compound->Fragment
IS_IN_ENVIRONMENT      Fragment->Env
HAS_PARENT_ENVIRONMENT Env->Env           child (specific) -> parent (general); see
                                          `The environment hierarchy`_
MMP_RULE_ENVIRONMENT   Fragment->Fragment one per rule statistic *per document set*:
                                          ``avg``, ``median``, ``std``, ``count``,
                                          ``p_value``, ``paired_t``, ``radius``,
                                          ``property_name``, ``base_property``,
                                          ``scale``, ``document_key`` ...
MEASURED_IN            Compound->Document the documents a compound was measured in
DERIVED_FROM           Fragment->Document the documents a fragment or environment came
                       Environment->Doc   from
====================== ================== =====================================================

Every relationship derived from measurements also carries ``documents``, the
list of ChEMBL document ids it came from. Three carry none: the two provenance
relationships, whose endpoint is the document itself, and
``HAS_PARENT_ENVIRONMENT``, which records mmpdb's containment hierarchy and
holds whatever document the build covered. See `Document provenance`_.

The environment hierarchy
=========================

mmpdb describes each matched pair in a chemical *environment* — the atoms
around the attachment point, at radii 0 to 5. A radius-3 environment is a more
specific context than the radius-2 environment that contains it, and mmpdb
records that containment in ``environment_fingerprint.parent_smarts``, which
names the next environment outwards (the empty string at a root).

``parent_smarts`` is carried on the ``Environment`` node as it always was.
``HAS_PARENT_ENVIRONMENT`` makes it traversable, so asking for an
environment's more general context is one hop in Cypher instead of a string
comparison in application code.

Which way the arrow points
--------------------------

**From the specific environment to the general one: child → parent, outwards.**

.. code-block:: cypher

    // Outwards: the contexts this environment sits inside, most specific
    // first. Follow the arrow.
    MATCH path = (e:Environment {smarts: $smarts})
                 -[:HAS_PARENT_ENVIRONMENT*]->(general:Environment)
    RETURN length(path) AS steps_out, general.smarts AS smarts
    ORDER BY steps_out

    // Inwards: the more specific environments contained in this one.
    // Reverse the arrow; do not reverse the relationship.
    MATCH path = (e:Environment {smarts: $smarts})
                 <-[:HAS_PARENT_ENVIRONMENT*]-(specific:Environment)
    RETURN length(path) AS steps_in, specific.smarts AS smarts
    ORDER BY steps_in

    // One step out, which is what radius back-off needs.
    MATCH (e:Environment {smarts: $smarts})-[:HAS_PARENT_ENVIRONMENT]->(p:Environment)
    RETURN p.smarts AS parent

A root has no outgoing ``HAS_PARENT_ENVIRONMENT``, and the hierarchy is a
forest: one parent per environment, no cycles.

.. code-block:: cypher

    // The roots: the radius-0 environments nothing encloses.
    MATCH (e:Environment)
    WHERE NOT (e)-[:HAS_PARENT_ENVIRONMENT]->()
    RETURN count(e) AS roots

Radius back-off
---------------

``mmpdb predict`` falls back from a specific environment to a more general one
when the specific one has too few pairs, and that is the baseline any model
built on this graph has to beat. With the hierarchy in the graph it is a
traversal rather than a script: walk outwards from a transformation's
environment and watch the statistic's support rise as the context generalises.

.. code-block:: cypher

    // Radius back-off for one transformation: the same rule, seen in
    // successively more general contexts. ``count`` is the number of pairs
    // the statistic was computed from, and it rises as the context loosens.
    MATCH (from:Fragment)-[specific:MMP_RULE_ENVIRONMENT]->(to:Fragment)
    WHERE specific.scale = 'z' AND specific.radius = 5
    WITH from, to, specific
    ORDER BY specific.count
    LIMIT 1
    MATCH (e:Environment {smarts: specific.environment_smarts})
    MATCH path = (e)-[:HAS_PARENT_ENVIRONMENT*0..]->(general:Environment)
    MATCH (from)-[backed_off:MMP_RULE_ENVIRONMENT]->(to)
    WHERE backed_off.environment_smarts = general.smarts
      AND backed_off.property_name     = specific.property_name
    RETURN length(path)          AS steps_out,
           backed_off.radius     AS radius,
           backed_off.count      AS pairs,
           round(backed_off.avg, 3) AS mean_change
    ORDER BY steps_out

Two things the hierarchy deliberately does *not* say
----------------------------------------------------

**Radius is not a property of the environment.** A fingerprint can be reached
at several radii — a bromine substituent has nothing further to enclose, so
its environment stops growing and the same SMARTS serves radii 1 to 5. Radius
is therefore a property of the *rule environment* and stays on
``MMP_RULE_ENVIRONMENT``; putting it on the node would be a lie for every such
fingerprint.

**A parent is not "one radius smaller".** It is one step out in the containment
hierarchy, which for a fingerprint used at several radii is not a step in
radius at all. Depth in the parent chain is the sound invariant; a query that
assumes ``parent.radius = child.radius - 1`` is wrong.

Indexing
--------

A variable-length traversal needs no index or constraint of its own. The
anchor — ``(:Environment {smarts: ...})`` — is served by the existing
``environment_smarts_unique`` uniqueness constraint, which is backed by an
index; the expansion itself walks the relationship store from node to node and
is not something a Neo4j index participates in. The chains are at most five
steps and each node has one parent, so the whole of an environment's ancestry
is five pointer hops. No index was added.

Document provenance
===================

The graph accumulates across many documents in one database, and two documents
containing the same assay can give very different results for the same
compound, depending on how the assay was calibrated or designed. Analyses
therefore have to be separable by document, which means every element has to
say where it came from.

Two things make that more than adding a column.

**Shared nodes.** ``Compound`` is merged on ``public_id``, ``Fragment`` on
``smiles`` and ``Environment`` on ``smarts``, so a compound measured in two
documents is deliberately one node. A scalar ``document`` property on it would
be overwritten by whichever document loaded second. Documents are therefore
separate nodes, reached by a relationship, so a node can belong to any number
of them:

.. code-block:: cypher

    MATCH (c:Compound {public_id: '1234'})-[:MEASURED_IN]->(d:Document)
    RETURN collect(d.chembl_id) AS documents

**Statistics belong to a document set, not a document.** ``mmpdb index``
computes each rule statistic over every pair in the build that has a value for
the property, so a statistic from a build covering two documents is a joint
statistic and cannot honestly be attributed to either document alone.
``MMP_RULE_ENVIRONMENT`` is therefore merged on ``rule_key`` *and*
``document_key`` — the build's document set as one scalar, ``+``-separated and
sorted. Building ``{A, B}`` into a graph that already holds ``A`` adds a second
statistic beside the first instead of replacing it, so neither calibration is
lost.

Restricting an analysis to one document
---------------------------------------

Statistics are attributed to the set the build covered, so a single-document
build is matched by its id and a multi-document build by a set containing it.
This is the query to copy:

.. code-block:: cypher

    // The strongest logD transformations measured in CHEMBL3301361 alone,
    // on the standardised scale, at environment radius 1.
    MATCH (from:Fragment)-[r:MMP_RULE_ENVIRONMENT]->(to:Fragment)
    WHERE r.document_key = 'CHEMBL3301361'
      AND r.scale    = 'z'
      AND r.radius   = 1
      AND r.count   >= 5
      AND r.p_value <= 0.05
    RETURN from.smiles AS from_fragment,
           to.smiles   AS to_fragment,
           r.base_property AS property,
           r.avg   AS mean_change,
           r.count AS pairs
    ORDER BY abs(r.avg) DESC
    LIMIT 20

``r.document_key = '...'`` selects statistics computed over that document and
nothing else — the usual case, because documents are normally loaded one at a
time. To include joint builds that *contain* the document, match the list
instead:

.. code-block:: cypher

    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WHERE 'CHEMBL3301361' IN r.documents AND r.scale = 'z'
    RETURN r.document_key AS document_set, count(r) AS statistics
    ORDER BY statistics DESC

Everything in one document, as a traversal:

.. code-block:: cypher

    MATCH (d:Document {chembl_id: 'CHEMBL3301361'})
    OPTIONAL MATCH (n)-[:MEASURED_IN|DERIVED_FROM]->(d)
    RETURN head(labels(n)) AS element, count(n) AS nodes
    ORDER BY element

**Statistics that carry no provenance get an identity of their own.** A frame
exported before this version, or by a build that could not be attributed, has
no ``document_key`` column. Such rows are loaded under the reserved key
``(unattributed)`` rather than on ``rule_key`` alone, because a merge on
``rule_key`` alone matches *every* attributed copy of that rule at once and one
``SET`` would then overwrite all of them. Unattributed statistics therefore sit
beside the attributed ones and can never replace them.

.. code-block:: cypher

    // Statistics that cannot be tied to a document.
    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WHERE r.document_key = '(unattributed)' OR r.document_key IS NULL
    RETURN count(r) AS unattributed

.. note::

   Relationships written before this version carry no ``document_key`` at all.
   They are left exactly as they are — the clause above finds them with
   ``IS NULL`` — and re-running the pipeline adds attributed relationships
   beside them rather than modifying them. Only *newly* loaded rows without
   provenance take the ``(unattributed)`` key.

**A reused mmpdb is attributed only if it can be verified.** ``--skip-mmpdb``
reuses an existing database, and ``--force-reuse`` overrides the provenance
digest that guards that reuse. A forced reuse whose digest does not match is
exported with *no* document provenance at all — no ``Document`` node, no
``MEASURED_IN`` or ``DERIVED_FROM`` edges, ``documents: []`` and
``document_key: null`` — because the database may have been built from entirely
different documents and labelling it with the requested ones would be false.
``create_graph`` logs a warning saying so, and the run summary reports
``provenance_verified: false`` alongside the ``requested_documents``. Rebuild
without ``--skip-mmpdb`` for an attributed graph.

How precisely each element can be attributed differs, and the graph does not
pretend otherwise. A ``Compound``'s documents are exact, from the assays it was
measured in. A ``Fragment``'s are derived from the compounds it is a fragment
of, and an ``Environment``'s from the fragments in it, so a fragment seen only
in one document's compounds is attributed to that document alone. A rule
statistic belongs to the build's whole document set, for the reason above.

A relationship is attributed from its *start* element: ``IS_FRAGMENT_OF``
carries the compound's documents and ``IS_IN_ENVIRONMENT`` the fragment's, so
a fragment shared between two documents does not lend the second one to a
single-document compound's edge. ``IS_MMP_OF`` is the exception and carries the
union, both of its endpoints being measured compounds.

Property scales
===============

ChEMBL ``standard_value`` is whatever the depositor reported: clearance in
mL/min/g, solubility in nM, plasma binding as a percentage, logD and pKa
already logarithmic. Indexing those as they stand has two consequences. Within
a property, the arithmetic mean of a transformation's paired differences on a
log-normal quantity is set by the pairs at the high end, and mmpdb's paired
t-test assumes differences that are roughly normal. Across properties, a mean
change of 0.85 (logD) and one of 199,783 (solubility in nM) cannot be compared,
so any query ranking or weighting by the change itself silently becomes a query
about whichever property has the largest numbers.

Each assay is therefore written on up to three scales, which mmpdb indexes as
separate properties and which arrive in the graph as separate
``MMP_RULE_ENVIRONMENT`` relationships, distinguished by the ``scale``
property:

============ =============================================================
``raw``      The ChEMBL value, unchanged. What a human reads.
``log``      The scale the quantity belongs on: log10 for positive
             concentrations and rates, logit for bounded percentages, and
             nothing at all for quantities that are already logarithmic,
             where the column would duplicate ``raw``.
``z``        The ``log`` scale standardised to unit standard deviation
             across this build's compounds, so a rule's ``avg`` is a
             standardised effect size and is comparable between properties.
============ =============================================================

The statistics cannot be rescaled afterwards — the log of a mean difference is
not the mean of the log differences — which is why these are columns rather
than a post-processing step. ``--property-scale raw`` restores the single-scale
behaviour of earlier versions.

How each property was scaled, including the centre and spread used, is written
to ``property_scaling.json`` in the working directory.

.. warning::

   The ``z`` columns are standardised over every compound in the build, so a
   model trained on them has seen its test split's mean and spread. Refit the
   standardisation on the training split alone, using the parameters in
   ``property_scaling.json``.

Analysis
========

``notebooks/mmpkg_analysis.ipynb`` runs node similarity, degree, weighted
PageRank, Adamic-Adar link prediction and a comparison against Morgan and MACCS
fingerprint similarity. ``notebooks/nodes2020.ipynb`` is the original Neo4j
NODES 2020 notebook, kept as a record; it targets Neo4j 3.5 and will not run
against a current server.

Because the same transformation appears once per scale, the notebook picks one
scale — in a cell near the top — and uses it throughout: everything that ranks,
weights or counts rule relationships is filtered to it, so a degree is a count
of transformations rather than of transformations times scales. It prefers
``z``, falling back to ``raw`` for a graph built with ``--property-scale raw``;
``MMPKG_ANALYSIS_SCALE`` forces one. Mean changes a chemist can read come from
the ``raw`` scale, one property at a time.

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
