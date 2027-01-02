======
MMP_KG
======

.. image:: https://github.com/bramble50/mmp_kg/actions/workflows/ci.yml/badge.svg
   :target: https://github.com/bramble50/mmp_kg/actions/workflows/ci.yml
   :alt: CI status

Create and analyse a matched molecular pair (MMP) knowledge graph in Neo4j.

MMP_KG builds a Neo4j graph of chemical matched molecular pair data from ChEMBL,
using `mmpdb <https://github.com/rdkit/mmpdb>`_ to find the pairs. MMP data is
naturally a graph — compounds linked through the scaffolds they share
(``HAS_CONSTANT``, see `Scaffolds`_) and the fragments that are interchangeable
between them (``IS_FRAGMENT_OF``) — and putting it in Neo4j makes it possible to
run graph algorithms over medicinal-chemistry transformation rules.

Requirements
============

- Python >= 3.11
- Neo4j >= 5.x (tested on 5.26.0 Community)
- A ChEMBL SQLite dump (tested on ChEMBL 37)

Python dependencies (``mmpdb``, ``rdkit``, ``neo4j``, ``pandas``,
``SQLAlchemy``, ``pydantic-settings``, ``click``) are installed with the
package.

Installation
============

.. code-block:: console

    git clone https://github.com/bramble50/mmp_kg.git
    cd mmp_kg
    python -m venv .venv && source .venv/bin/activate
    pip install -e '.[dev]'

Unlike version 0.1, nothing has to be edited before installation. The
``notebook`` extra installs JupyterLab, the GDS client, Bokeh and scikit-learn;
nothing in the repository needs it at present (see `Analysis`_), and it is kept
for the notebooks that will replace the ones removed.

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
dump's internal integer ``doc_id``, and may be repeated. Loading more documents
adds to the same graph. **Run one loader at a time per database.** Re-running
a build preserves the relationship counts, but concurrent loads can both
find the same measured pair missing and create it twice.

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

Predicting a property change
============================

``mmp_kg.ml`` is the machine-learning layer over the graph, and it comes
with its baselines rather than after them. Install it with the ``ml`` extra,
which is kept out of ``dev`` so the main install and CI stay as they are:

.. code-block:: console

    $ pip install -e '.[dev,ml]'
    $ python tools/run_ml_baselines.py -o baselines.json \
        --mmpdb-sample 120 --workers 4 --fragdb mmpkg_work/fragments.fragdb

Four things in this graph leak into a naive experiment, and the package exists
to close them:

- **A random split over matched pairs.** The two compounds of a pair differ by
  one transformation, so a compound on both sides hands the model the answer.
  ``mmp_kg.ml.splits`` has no random splitter and assigns every *compound* to
  one fold, by scaffold or by document.
- **The stored** ``z`` **scale**, whose centre and spread are fitted over the
  whole build. ``mmp_kg.ml.scaling`` refits them on the training split alone.
- **A rule's own statistics.** ``MMP_RULE_ENVIRONMENT.avg`` is the mean of the
  deltas being predicted, held-out pairs included. ``mmp_kg.ml.leakage``
  recomputes every statistic from the training pairs and refuses a frame
  carrying a stored one.
- **Censoring**, which removed disproportionately the pairs where the
  chemistry worked best. Not fixable and not imputed; reported per endpoint
  from ``censored_pairs``.

The baselines are reported per endpoint with the test-set size beside every
figure, and there is no pooled headline number: LogD7.4 holds 3,868 of the
16,827 scored rows on the scaffold split and ``pka_a2`` holds two, so an
average over the endpoints would be LogD7.4's figure wearing a hat. On the rows
where a transformation has been seen before, the fragment-pair mean beats the
property mean on LogD7.4, solubility and plasma-protein binding and loses on
the potency endpoints; on a held-out assay campaign, nothing that uses the
graph beats the pooled property mean at all. See `Predicting a property change
<https://mmp-kg.readthedocs.io>`_ in the documentation for the tables.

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
Constant               node               ``smiles`` (key), the scaffold a matched pair holds
                                          constant; see `Scaffolds`_
Property               node               ``name`` (key), ``base_property``, ``scale``; one per
                                          property mmpdb indexed
Document               node               ``chembl_id`` (key), the ChEMBL document
IS_MMP_OF              Compound--Compound one per *unordered* pair of compounds; read it
                                          undirected, ``-[:IS_MMP_OF]-``. A de-duplicated
                                          summary of MEASURED_PAIR, carrying
                                          ``context_count``; see `Matched pairs`_
MEASURED_PAIR          Compound->Compound one per mmpdb ``pair`` row -- one per
                                          transformation context. **Directed**, unlike
                                          IS_MMP_OF: the arrow is the direction the
                                          transformation applies in. Carries
                                          ``rule_environment_key``, ``constant``,
                                          ``rule_smiles``, ``environment_smarts``,
                                          ``environment_pseudosmiles``, ``radius``; see
                                          `What changed between two compounds`_
PROPERTY_DELTA         Compound->Compound one per (matched pair, property, document set):
                                          ``base_property``, ``scale``, ``delta``,
                                          ``property_name``, ``document_key``. **Directed**,
                                          but canonically, like IS_MMP_OF: the arrow gives
                                          the sign; see `Property deltas`_
HAS_CONSTANT           Compound->Constant one per (compound, scaffold): this compound
                                          holds this scaffold constant in some matched
                                          pair; see `Scaffolds`_
HAS_PROPERTY           Compound->Property one per measured value: ``value``,
                                          ``base_property``, ``scale``, ``documents``,
                                          ``document_key``; see `Compound property values`_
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

Matched pairs
=============

``IS_MMP_OF`` says that two compounds are a matched molecular pair. The
relation is **symmetric**, and a graph built by this release holds exactly one
relationship per unordered pair of compounds. (Loading this export into a graph
an *earlier* version built is a different matter -- see `Upgrading a graph loaded
before this convention`_.)

**Read it undirected.** ``-[:IS_MMP_OF]-`` is the only correct form:

.. code-block:: cypher

    // Every compound that is a matched pair of this one.
    MATCH (c:Compound {public_id: '482192'})-[:IS_MMP_OF]-(x:Compound)
    RETURN x.public_id, x.smiles

    // With the number of mmpdb pair rows behind each edge.
    MATCH (c:Compound {public_id: '482192'})-[r:IS_MMP_OF]-(x:Compound)
    RETURN x.public_id, r.context_count
    ORDER BY r.context_count DESC

.. code-block:: cypher

    // WRONG. The arrow is an artefact of the sort below, so this returns
    // whichever subset of the pairs happens to be stored that way round.
    MATCH (c:Compound {public_id: '482192'})-[:IS_MMP_OF]->(x:Compound)
    RETURN x.public_id

Why the direction is not a fact about the compounds
---------------------------------------------------

mmpdb's ``pair`` table holds one row per (compound pair, rule environment,
constant), and which compound is ``compound1_id`` follows from mmpdb's
canonicalisation of the *rule* — from-fragment to to-fragment — not from
anything asymmetric about the two compounds. In the database built from
CHEMBL3301361 that gives 24,036 ordered pairs, of which 18,926 are stored in
one direction only and 5,110 have the reverse stored as well; canonicalising
leaves 21,481 unordered pairs.

So a directed query under-reported, and said nothing about it. Compound
``482192`` is ``compound1_id`` for 4 of its pairs and ``compound2_id`` for 9,
over 12 distinct partners — one partner is stored both ways round.
``-[:IS_MMP_OF]->`` returned 4 of the 12, with no error and nothing in the
result to indicate the loss.

The ordering convention
-----------------------

``get_compound_compound_edges`` orders the two ``public_id`` values and groups
on the ordered pair, so one of them is always ``start_id``. The order is
**lexicographic**, under SQLite's default ``BINARY`` collation — the collation
``public_id`` carries, since mmpdb leaves its ``$COLLATE$`` placeholder empty
for SQLite.

It is deliberately *not* numeric. ``compound.public_id`` is ``VARCHAR(255)``;
a ChEMBL-derived build writes a molregno into it, but nothing in mmpdb requires
that, so ``CAST(public_id AS INTEGER)`` would collapse every non-numeric id to
0 and order those arbitrarily. Lexicographic order is total over every string
mmpdb can hold, and it is stable, which is what the loader's ``MERGE`` needs in
order to reach the same relationship on every re-run.

Which of the two compounds ends up at ``start_id`` therefore carries no
chemical meaning — ``'100'`` sorts before ``'9'`` — and that is precisely why
the relationship is documented as undirected rather than given a reading.

``context_count``
-----------------

``context_count`` is the number of mmpdb ``pair`` rows the relationship stands
for: how many (rule environment, constant) contexts the two compounds were
found to be a matched pair in, summed over both of the directions that were
collapsed. Across the CHEMBL3301361 build the counts sum to 264,432, the
``pair`` row count, with a maximum of 318 on a single edge.

It makes the collapse visible rather than hidden, and it is the honest signal
that a single ``IS_MMP_OF`` edge can stand for a great many transformations.
Two limits on it, stated plainly:

* **It does not say what changed.** The identity of those contexts — which
  transformation, in which environment, against which constant — is not on this
  relationship, and cannot be recovered from it. Answering "what changed between
  these two compounds?" from the graph needs a relationship per ``pair`` row,
  which this one is not.
* **In a graph accumulated over several documents it describes the most recent
  build.** ``context_count`` is ``SET`` on merge, not accumulated, so where two
  builds both find the same pair the value is the second build's count, not the
  sum. For the single-document graph the pipeline documents, it is exact. The
  ``documents`` list is accumulated, as it is on every structural relationship,
  so the provenance stays complete either way.

Upgrading a graph loaded before this convention
-----------------------------------------------

A graph loaded by an earlier version holds the pairs in mmpdb's order, so some
of them are stored against the convention. ``MERGE`` matches a *directed*
pattern (``mmp_kg.utils.neo4j_loader.edge_query``), which means it cannot find
such a relationship and would create the canonical one beside it: two
relationships between one pair of compounds, the stale one with no
``context_count``, and the undirected lookup above returning that partner twice.

The load handles that in two steps, both of them confined to the rows in hand.

``canonical_pair_frame`` orders and groups the rows the loader is *given*. The
export query has already done so, so for a frame this pipeline produced the
result is the frame itself; the loader repeats it because the loader is what
must not create a duplicate, and a frame read back from a CSV an older version
wrote holds mmpdb's order. ``documents`` is unioned. ``context_count`` is summed
only where every row of a group has one -- the counts are over disjoint sets of
``pair`` rows, so they add -- and left empty where only some do, rather than
invented by reading the others as zero.

Reading an export back from CSV
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``canonical_pair_frame`` orders the endpoints by comparing them **as text**,
because the convention is lexicographic, but it writes them back with the type
they arrived with. Retyping them would be worse than useless: the endpoints are
looked up against ``Compound.public_id``, and the node frame keeps whatever type
*it* has, so stringifying only the pair columns makes the directed ``MATCH``
look for ``'10'`` where the node was stored as ``10``, match nothing, and write
no relationship. The load used to report every row regardless, because it
counted the rows it submitted; it now counts what the server merged and refuses a
short batch, so this mistake is reported rather than hidden -- see
`What the loader's counts mean`_.

**Read every export with an explicit string dtype**, so the node keys and the
pair endpoints stay the same type and a leading zero survives the round trip:

.. code-block:: python

    nodes = pd.read_csv("compounds.csv", dtype={"public_id": "string"})
    pairs = pd.read_csv("pairs.csv", dtype={"start_id": "string", "end_id": "string"})

With a default ``pd.read_csv`` an id such as ``007`` comes back as ``7``, which
is a different compound.

``normalise_pair_direction`` then moves any relationship the graph holds the
other way round for *those* pairs onto the canonical direction, folding it into
the relationship already there if there is one. Both endpoints are looked up by
key, so nothing else in the graph is read or written: a load touches no pair it
does not write. Running the test suite, or any load, therefore cannot rewrite
relationships belonging to data it has nothing to do with. It is idempotent, and
it logs how many it moved.

A pair that no load covers keeps whichever direction it was stored in, so a
graph can be partly on the convention. ``start_id <= end_id`` is a property of
the *export*, not an invariant of an accumulated graph; do not write a query
that depends on it. Reloading the documents concerned brings those pairs over.

**On a partly upgraded graph the one-relationship-per-pair guarantee holds only
for the pairs that have been loaded since.** A version before this one could
store a pair in *both* directions — mmpdb emits a row for each — and a pair in
that state that no load has covered still has two relationships. The undirected
lookup then returns that partner twice:

.. code-block:: cypher

    // Until every affected document has been reloaded, de-duplicate.
    MATCH (c:Compound {public_id: '482192'})-[:IS_MMP_OF]-(x:Compound)
    RETURN DISTINCT x.public_id, x.smiles

    // How many pairs are still stored as two relationships.
    MATCH (a:Compound)-[:IS_MMP_OF]->(b:Compound)
    WHERE (b)-[:IS_MMP_OF]->(a) AND a.public_id < b.public_id
    RETURN count(*) AS pairs_with_two_relationships

Use ``DISTINCT`` for partner lookups, and ``count(DISTINCT x)`` for degree,
until that count is zero. A pair the current load covers is folded into one
relationship, so a graph built from this release onwards has none.

A pair still stored twice does **not** corrupt a sum, though. Cypher's
aggregations ignore nulls, so summing ``[3, null]`` gives 3, not null, even
though ``count(r)`` is 2. What stops a ``context_count`` total from matching the
source is narrower, and there are three ways to get it wrong:

- **Sum with a directed match.** An undirected match traverses each relationship
  from both of its endpoints, so it counts every one twice: over a pair with a
  count of 3, ``-[r:IS_MMP_OF]-`` sums to 6 where ``-[r:IS_MMP_OF]->`` sums to 3.
  The undirected form is right for partner lookups and wrong for totals, on a
  fully upgraded graph as much as a partly upgraded one.
- **Pairs no load has covered contribute nothing.** Their count was never
  recorded, so they are absent from the total rather than wrong in it.
- **Overlapping loads keep only the latest count.** ``context_count`` is ``SET``
  on merge, not accumulated, so loading a second document that shares a pair
  replaces that pair's count instead of adding to it.

**So to match the ``pair`` row count, load one export into an empty graph and sum
over a directed match.**

What the upgrade will not do silently
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**It refuses rather than choose between two values.** Folding a reciprocal pair
into one relationship keeps every property, not only the ones this pipeline
writes, so an annotation someone added survives. Where both relationships carry
the same property with *different* values — ``annotation: 'reviewed'`` on one and
``annotation: 'pending'`` on the other — there is no way to know which to keep,
and overwriting one and then deleting it would destroy the evidence. The load
raises ``ConflictingPairProperties`` with the property and both values named,
and the graph is left exactly as it was. Reconcile or remove the property on one
of the two and load again. ``documents`` is the exception: it is a set, with the
union as its policy, so it does not conflict.

The same applies to the rows coming *in*. Two rows for one pair that disagree on
a property have no more of an answer than two relationships do, so they are
refused with the pair, the property and both values named. They are not folded
to "unknown": a null in the frame is not an absence to the write that follows,
it is ``SET r.property = null``, which removes whatever the graph held.

**The refusal happens before the load writes anything at all** -- before the
constraints, before the first node. Each statement the driver sends is its own
transaction, and no transaction could span a migration of this size, so the
whole check runs first and the write starts only once it has passed. That is
what makes "nothing has been written" true rather than approximate.

**A list property that arrived as text is refused.** ``documents`` is a list.
Writing a frame to CSV stores the list's ``repr``, and reading it back gives the
string ``"['CHEMBL3301361']"``, which is not a list and cannot be unioned with
one. Rather than guess at the text, or read it as "no documents" and quietly
drop the provenance, the load raises ``UnreadableListProperty`` naming the
column and the cell. Convert the column -- ``ast.literal_eval`` is enough -- or
re-export from the mmpdb database, which yields lists directly.

**``context_count`` is made a whole, non-negative number, or refused.** The same
CSV gives the counts back as text, and two strings summed concatenate rather
than add -- 2 and 3 gave ``'23'`` -- while a single row escaped the grouping and
reached Neo4j as a string, where every comparison and aggregation in the queries
above quietly did the wrong thing. Unlike a list, the text form of a count is
unambiguous, so it is converted, to a nullable integer so that a pair with no
count keeps none.

Being numeric is not enough to be a count, so the values are checked too, on
both the converted path and the one that was numeric already: 1.5 and 2.0
summed to 3.5, -1.0 passed through unchanged, and ``True`` became 1. A
fractional, negative, infinite or boolean value, or text that is no number at
all, raises ``UnreadableContextCount`` naming the offending cell and its row.
An empty cell is an absence, as a missing one is, not a bad value.

One writer at a time
~~~~~~~~~~~~~~~~~~~~~

The refusal is a guarantee about a load, not about the database. A load reads
every pair before it writes any, so it cannot half-migrate on a conflict that
was already there. It does not *lock* those pairs: Neo4j could only isolate them
in a transaction spanning the whole migration, which does not fit at this size
-- the same limit that makes a batched ``DETACH DELETE`` fail on a graph of this
shape. A conflict another process introduces between the check and the migration
is therefore either caught by the second check, by which point the load has
already written nodes, or folded by the migration without being seen. **Nothing
else should be editing the ``IS_MMP_OF`` relationships of the pairs a load
covers while it runs.** The message distinguishes the two cases: only the check
that runs before the load's first write says that nothing has been written.

**It cannot invent a ``context_count``.** For a pair the current build does not
cover the count was never recorded and cannot be recovered from the graph, so
the relationship carries none. The log says how many are in that state, because
a missing count is easy to mistake for a count of zero. Rebuilding the documents
concerned gives them one. No rebuild is required for the direction itself.

Indexing
--------

Nothing was added. ``IS_MMP_OF`` has no merge key of its own, so both the load
and every query above are anchored on ``(:Compound {public_id: ...})``, which
the existing ``compound_public_id_unique`` constraint already serves; the
expansion from that node walks the relationship store, which no relationship
index participates in.

What the loader's counts mean
=============================

``load_frames`` returns, and logs, the number of rows **the server merged** for
each element, not the number it sent. The two differ whenever a row's endpoints
are not in the graph: ``edge_query`` MATCHes both endpoints before the MERGE, so
such a row writes nothing. Until this changed the loader added the whole batch to
its tally anyway, and a load that wrote not one relationship reported every row
as loaded.

Each generated query now unwinds the batch **by index** and ends with
``RETURN count(DISTINCT input_index)``. Being an aggregate, it returns **one
record per batch**, holding the number of input positions whose MATCH succeeded.
That is exact and costs no extra round trip. A batch whose count
does not equal its length raises ``RowsNotWritten``, naming the element, the
shortfall and the first row's key and type:

Counting the bound relationship instead would not be exact. ``MERGE`` binds an
existing match the way ``MATCH`` does, so where the graph already holds two
parallel relationships satisfying the merge key, one input row comes back twice
-- and a batch of (A, B) and (A, missing) returns 2 for 2 inputs, the missing
endpoint masked by the duplicate. Verified on a live server against
``HAS_PARENT_ENVIRONMENT``, whose merge key is empty: with two parallel
relationships planted, the binding count returned 2 of 2 and raised nothing,
while the indexed count returns 1 of 2 and raises. Nothing in this loader creates
a parallel relationship -- ``MERGE`` is precisely what cannot -- but mmp_kg 0.1
loaded with the bulk importer, which does not de-duplicate, and a graph may
predate all of this.

.. code-block:: text

    IS_MMP_OF: 0 of 1 rows reached the graph from get_compound_compound_edges,
    so 1 did not. An endpoint is missing from the graph, or the node frame and
    this frame disagree on the key's type. The batch's first row is
    start_id='CHEMBL123' (str). Nothing is rolled back: the rows that did land
    are written.

Two things to know about that refusal:

- **It is not a rollback.** Every batch is its own auto-commit transaction, so
  the rows written before the short batch stay written. Fix the frames and load
  again; the load is idempotent.
- **The export already filters the rows that would trip it**, which is why a
  normal run never does. Roots and unused parents are dropped from the
  environment hierarchy before it reaches the loader. A shortfall therefore means
  the frames are inconsistent -- most often an edge frame naming a key its node
  frame does not contain, or the two disagreeing on the key's *type* after a CSV
  round trip.

The result summary's counters are not used for this. They cannot tell a complete
failure from an idempotent reload: measured against a live server, a two-row
batch reports ``relationships_created=1, properties_set=1`` on the first load and
``0, 1`` on an identical reload, and for the three queries that carry no ``SET``
at all -- ``IS_FRAGMENT_OF``, ``IS_IN_ENVIRONMENT`` and
``HAS_PARENT_ENVIRONMENT`` -- a reload reports ``0, 0``, exactly what a batch
matching nothing reports.

Reading the written count back with a second query would also work, but it would
double the round trips on the largest frames (``MMP_RULE_ENVIRONMENT`` is 674,873
rows in the CHEMBL3301361 build) to learn what the write itself can report.

What changed between two compounds
==================================

``IS_MMP_OF`` says two compounds are a matched pair. ``MEASURED_PAIR`` says by
*what* transformation, in which environment, against which constant part. There
is one ``MEASURED_PAIR`` per row of mmpdb's ``pair`` table -- 264,432 in the
database built from CHEMBL3301361, against 21,481 ``IS_MMP_OF``.

.. code-block:: cypher

    MATCH (a:Compound {public_id: '207687'})-[r:MEASURED_PAIR]->(b:Compound {public_id: '208048'})
    WHERE r.radius = 1
    RETURN r.rule_smiles AS transformation,
           r.environment_pseudosmiles AS environment,
           r.constant AS constant
    ORDER BY transformation

On that build this returns 39 rows, of which the first two are:

.. code-block:: text

    [*:1]C([*:2])N([*:3])C>>[*:1]C(C)N([*:3])[C@H]([*:2])C
      environment [*:1]-[CH3].[*:2]-[C](~*)(~*).[*:3]-[CH2](~*)
      constant    [*:1]C.[*:2]C(N)=O.[*:3]Cc1cc2c(Nc3cccc(Cl)c3F)ncnc2cc1OC

    [*:1]C([*:2])N([*:3])C>>[*:1]C([*:2])N([*:3])C(C)C
      environment [*:1]-[CH3].[*:2]-[C](~*)(~*).[*:3]-[CH2](~*)
      constant    [*:1]C.[*:2]C(N)=O.[*:3]Cc1cc2c(Nc3cccc(Cl)c3F)ncnc2cc1OC

Drop the ``radius`` filter and the same pair returns 234 relationships, 39 at
each of the six radii -- see `Radius is not a duplicate`_.

Which way MEASURED_PAIR points
------------------------------

``MEASURED_PAIR`` **keeps mmpdb's direction**, where ``IS_MMP_OF``
canonicalises it away. That is a deliberate difference, not an inconsistency.

``pair.compound1_id`` holds the rule's from-fragment and ``compound2_id`` its
to-fragment, so the arrow is the direction the transformation applies in:
``(a)-[:MEASURED_PAIR]->(b)`` means *this rule turns a into b*. Verified on the
CHEMBL3301361 build by heavy-atom arithmetic -- a compound is its constant plus
its variable fragment, so if ``compound1`` is the from side then
``clean_num_heavies(c1) - num_heavies(from)`` and
``clean_num_heavies(c2) - num_heavies(to)`` are both the constant's size, and so
equal. Of 264,432 rows, 264,426 satisfy that and **none satisfies only the
opposite** assignment. The 6 that satisfy neither are one compound pair under a
hydrogen substitution (``[*:1][H]``, whose ``num_heavies`` is 0), where the
arithmetic cannot settle it either way.

"Only" matters: where the from and to fragments have the same heavy-atom count,
swapping them leaves the balance unchanged, so the row satisfies both
assignments and distinguishes nothing. That is 66,798 rows here -- exactly the
66,798 with equal from/to counts. The evidence is the remaining **197,628 rows
(74.7%) that satisfy the from/to assignment and not its reverse**, against none
the other way about.

``IS_MMP_OF``'s direction was an artefact *because the rule was discarded*: with
nothing on the edge to say what changed, which compound came first carried no
meaning, and the asymmetry only truncated queries. Here the rule is on the edge,
so the direction is the rule's, and discarding it would lose real information.

The practical consequence: **match ``MEASURED_PAIR`` directed when you mean
"what turns a into b", undirected when you mean "how do a and b differ"**. A
reciprocal pair -- both ``a -> b`` and ``b -> a`` present -- is two genuinely
different transformations, not a duplicate. As with ``IS_MMP_OF``, an
undirected match double-counts in an aggregate, because it visits each
relationship from both endpoints.

Identity, and why the constant is part of it
--------------------------------------------

A ``MEASURED_PAIR`` is identified by its two endpoints, its
``rule_environment_key`` (the rule, the environment SMARTS and the radius) and
its ``constant``. Together these reproduce mmpdb's own ``(compound1,
compound2, rule_environment, constant)``, which is unique across the ``pair``
table: 264,432 rows, 264,432 distinct combinations.

**The constant is not decoration.** In this build 197 (compound pair, rule
environment) groups hold more than one constant, across 580 rows. Keying on the
rule environment alone merges each group to a single relationship, taking those
580 down to 197 and **losing 383 rows with nothing raised** -- ``MERGE`` has
nothing to object to. The key is set by ``MERGE_KEY_PROPERTIES`` in
``mmp_kg.utils.neo4j_loader``.

Two consistency checks worth knowing, both measured on this build:

.. code-block:: cypher

    // every pair row is a relationship
    MATCH ()-[r:MEASURED_PAIR]->() RETURN count(r)                    // 264,432

    // and IS_MMP_OF's context_count agrees, in total and pair by pair
    MATCH ()-[m:IS_MMP_OF]->() RETURN sum(m.context_count)            // 264,432

Radius is not a duplicate
-------------------------

mmpdb emits one rule environment per radius, 0 to 5, and each is a separate
``pair`` row and so a separate ``MEASURED_PAIR``. In this build that is exactly
44,072 relationships at each radius. **They are stored deliberately and are not
duplicates**: an analysis can weight across radii, and collapsing them would
throw that away. A query that means "how many distinct transformations" should
therefore fix a radius, or count ``DISTINCT r.rule_smiles``, rather than count
relationships.

What MEASURED_PAIR does not carry
---------------------------------

The per-pair property **deltas** -- how much the measured property actually
changed between the two compounds. Those are in the graph, but on
``PROPERTY_DELTA`` between the same two compounds, deliberately not here: a
delta does not vary with the rule environment, the constant or the radius, and
``MEASURED_PAIR`` varies with all three. See `Why the delta is not on
MEASURED_PAIR`_.
changed between the two compounds. The values themselves are now in the graph,
as ``HAS_PROPERTY`` (see `Compound property values`_), but the per-pair
difference between them is not, and is separately planned work. It will not go
on ``MEASURED_PAIR``: a delta is a function of (compound pair, property) and has
nothing to do with the rule environment or the radius, so putting it here would
duplicate each value about twelve times over -- 264,432 ``MEASURED_PAIR``
relationships against 21,481 unordered pairs -- and invite inconsistency.

For aggregate statistics over a transformation -- mean, median, p-value --
``MMP_RULE_ENVIRONMENT`` already carries them, per rule environment per document
set. ``MEASURED_PAIR`` is the individual observations those are computed over.

Indexing MEASURED_PAIR
----------------------

One index, on ``MEASURED_PAIR(rule_environment_key)``, created by
``create_constraints`` in ``mmp_kg.utils.neo4j_loader``. Measured on this build:

======================================================= ========== ==========
Query                                                   unindexed  indexed
======================================================= ========== ==========
``-[r:MEASURED_PAIR {rule_environment_key: $k}]->``       203 ms     1.8 ms
  its dbHits                                              528,865         20
``(a {public_id})-[r:MEASURED_PAIR]->(b {public_id})``     1.3 ms     1.3 ms
  its dbHits                                                1,235      1,235
======================================================= ========== ==========

The index built in 1.4 s. The headline "what changed between a and b" query
needs no relationship index at all: it is anchored on both compounds and served
by the ``Compound.public_id`` constraint. The loader's ``MERGE`` is the same
shape, which is why no composite index including ``constant`` is created either.
``radius`` is not indexed either -- six values over the whole set means an index
on it returns a sixth of the graph -- so a radius-only filter scans, by choice.

Property deltas
===============

``MEASURED_PAIR`` says which transformation turns one compound into another.
``PROPERTY_DELTA`` says what it did to a measured property: one relationship
per (matched pair, property, document set), carrying the difference between
the two compounds' values. In this build there are 53,599 of them, verified in
the graph rather than taken from the loader's report:

.. code-block:: cypher

    MATCH ()-[r:PROPERTY_DELTA]->() RETURN count(r)                   // 53,599

    MATCH (a)-[r:PROPERTY_DELTA]->(b)
    RETURN count(DISTINCT [a.public_id, b.public_id, r.property_name])  // 53,599

They come from mmpdb's ``compound_property`` table joined to itself over the
two compounds of a pair -- ``get_compound_property_delta_edges`` in
``mmp_kg.connectors.mmpdb_sql``. A pair contributes one relationship per
property both of its compounds were measured for, at each scale: 22,495 raw,
22,495 ``__z`` and 8,609 ``__log`` here. 17,089 of the 21,481 matched pairs
carry at least one.

Which way the delta points
--------------------------

The arrow follows **the same canonical ordering as** ``IS_MMP_OF``: the two
``public_id`` values compared as strings, the lower one first. ``delta`` is
then the arrow's *head* value minus its *tail* value, so the sign reads
straight off the relationship -- a positive delta means the property is higher
at the head.

Worked example from this build, ``3301363_LogD7.4_none_none`` at ``raw``
scale. Compound ``211456`` was measured at -1.15 and compound ``89786`` at
4.0. ``'211456' < '89786'`` as strings, so:

.. code-block:: cypher

    MATCH (a:Compound {public_id: '211456'})-[r:PROPERTY_DELTA]->(b:Compound {public_id: '89786'})
    WHERE r.base_property = '3301363_LogD7.4_none_none' AND r.scale = 'raw'
    RETURN r.delta                                                    // 5.15

4.0 - (-1.15) = 5.15, pointing from ``211456`` to ``89786``.

This is deliberately **not** mmpdb's own direction, which ``MEASURED_PAIR``
keeps (see `Which way MEASURED_PAIR points`_). mmpdb's direction belongs to a
``pair`` row, and one unordered pair has several of them; a delta belongs to
the pair itself, so it needs one direction per pair rather than one per row.
``canonical_pair_frame`` in ``mmp_kg.utils.mmpdb_utils`` is where the ordering
is applied, the same function ``IS_MMP_OF`` uses. Every relationship in the
build satisfies it:

.. code-block:: cypher

    MATCH (a)-[r:PROPERTY_DELTA]->(b) WHERE NOT a.public_id <= b.public_id
    RETURN count(r)                                                   // 0

Why the delta is not on MEASURED_PAIR
-------------------------------------

A ``MEASURED_PAIR`` exists per (compound pair, rule environment, constant), so
per radius as well: 264,432 of them describe 21,481 unordered pairs. A delta
does not vary with the rule environment, the constant or the radius -- it is a
property of the two compounds. Writing it onto ``MEASURED_PAIR`` would store
**753,054 relationship properties in place of 53,599**, the same number
repeated 14 times over on average, and every read would have to de-duplicate
before it could count anything. The direction clashes as well: ``MEASURED_PAIR``
points the way mmpdb's rule applies, which for one unordered pair can be both
ways at once.

So ``PROPERTY_DELTA`` is its own relationship, between the same two compounds,
and ``MEASURED_PAIR`` is left as the per-context record it already was.

Pairs with no delta
-------------------

4,392 of the 21,481 matched pairs -- 20.4% -- have **no** ``PROPERTY_DELTA``
at all, because the two compounds share no measured property. The export
reports that count rather than passing over it silently
(``report_pairs_without_deltas`` in ``mmp_kg.utils.mmpdb_utils``), and it is
checkable on the graph:

.. code-block:: cypher

    MATCH (a:Compound)-[:IS_MMP_OF]-(b:Compound) WHERE a.public_id < b.public_id
    WITH a, b WHERE NOT (a)-[:PROPERTY_DELTA]-(b)
    RETURN count(*)                                                   // 4,392

A missing delta is therefore ambiguous, and **censoring makes it more so**.
``drop_censored_measurements`` in ``mmp_kg.utils.mmpdb_utils`` removes
``<``-qualified and ``>``-qualified activities before the properties file is
written, so a compound can be missing a value that was in fact measured, only
measured as a bound. Nothing *in the graph* distinguishes "these two compounds
were never measured for this property" from "one of them was measured, but
outside the assay's range" -- so an absent delta must not be read as an absent
measurement. How often it is in fact a censored one is no longer left to be
guessed at: ``property_censoring.json`` counts it per property, and for
``3301370_CL_mL.min-1.g-1_Homo_sapiens`` 920 of the pairs with no delta are
pairs censoring alone made unusable, against 693 that have one. See
`Censored measurements`_.

What a delta has to be unambiguous about
----------------------------------------

A delta is computed from one value of each compound, so the export refuses two
sources of ambiguity before it writes anything.

**Two values for one measurement.** mmpdb's schema indexes
``(compound_id, property_name_id)`` on ``compound_property`` but does not make
it unique, so a database loaded by other means can hold two rows for one key. A
compound measured at both 2.5 and 4.5 against its partner's 3.5 yields both
-1.0 and +1.0 for the same (pair, property, document set): the two reach the
same ``MERGE`` and the second ``SET`` replaces the first, while the loader --
which counts input rows whose endpoints matched -- reports both as written.
``require_unique_measurements`` in ``mmp_kg.utils.mmpdb_utils`` refuses such a
database, naming the compound, the property and the range of values, rather
than choosing between them: that is a decision about the data. Where a mean is
wanted, ``write_properties_file`` already computes one before ``mmpdb index``
is run; where the values came from different documents, the documents should be
built separately so each carries its own ``document_key``. This build holds
19,284 ``compound_property`` rows and 19,284 distinct keys, so the guard is
silent on a normal run.

**A frame or a spec that cannot say which property a delta carries.**
``PROPERTY_DELTA`` is one relationship per (compound pair, property, document
set), so ``property_name`` and ``document_key`` are required of every frame
written as one -- present and non-null, checked before the first write
(``MissingMergeKey`` in ``mmp_kg.utils.neo4j_loader``). The keys are resolved
from the **relationship type** (``TYPE_MERGE_KEYS``) as well as from the spec
entry, because either could narrow the identity: a frame without
``property_name``, or a caller's spec that writes ``PROPERTY_DELTA`` without
declaring ``merge_keys``, both fell back to a pattern keyed on ``document_key``
and the endpoints alone, merging a pair's properties into one relationship and
reporting a complete load, each input row having matched its endpoints. The
type is what the graph sees, so a spec cannot route around it.

A spec entry's ``merge_keys`` **adds** to the identity rather than replacing
it. A declaration that narrows the key does not narrow what the graph already
holds: ``HAS_PROPERTY`` declared as ``("property_name",)`` was written as
``MERGE (a)-[r:HAS_PROPERTY {property_name: row.property_name}]->(b)`` with
``SET r.document_key = row.document_key`` after it, so two builds' measurements
of one compound and property merged into the same relationship and the second
replaced the first build's key *and* its value -- every input row having
matched its endpoints, so again a complete-looking load. ``rule_key`` alone did
the same to ``MMP_RULE_ENVIRONMENT``. The resolved key is therefore the type's
required keys, then the entry's declared ones, then whichever of
``MERGE_KEY_PROPERTIES`` the frame carries; that default list stays filtered by
the frame's columns, being a list for every relationship type at once.

Deltas and the rule statistics
------------------------------

``MMP_RULE_ENVIRONMENT`` carries mmpdb's aggregate statistics -- ``avg``,
``median``, ``std``, ``count``, ``p_value``, ``paired_t`` -- over the deltas
belonging to one rule environment. The two are loaded **independently**: the
statistics are read from ``rule_environment_statistics``, the deltas from
``compound_property``. Neither is derived from the other, and the deltas are
not used to recompute a statistic.

That makes them a cross-check, which the export runs
(``report_statistic_delta_agreement`` in ``mmp_kg.utils.mmpdb_utils``). On
this build **all 674,873 statistics agree with the deltas they were computed
over**: the same ``count``, and ``avg`` equal to the mean of those deltas to
within 1e-9 relative -- the largest difference observed was exactly 0.

Read with the distribution in mind: ``count`` is 1 for the median statistic
(mean 1.12, maximum 261), so most of those agreements are a single delta
matching a single average. The 165 statistics computed over 20 or more deltas
agree exactly as well, which is the part of the check that carries weight. A
disagreement is logged as a warning and does not stop the build.

One statistic is **not** carried through: where mmpdb wrote
``paired_t = 100000000``, its placeholder for a t statistic it could not
compute, the graph stores nothing -- no ``paired_t`` and no ``p_value``. Those
relationships are still selectable, as ``count > 1 AND paired_t IS NULL``, and
``avg`` still carries the size and direction of the change. Note that
``count > 1 AND std = 0`` -- the condition mmpdb branched on -- gives only the
zero-spread rows and misses the few whose computed t was clipped to the same
ceiling; counting the suppressions against the mmpdb file means
``WHERE paired_t = 100000000`` on ``rule_environment_statistics``. Every other value is mmpdb's own. The documentation's "What the
rule statistics mean" gives the reasoning in full, along with the
``WHERE ... IS NOT NULL`` clause a ranking query needs -- NULL sorts *first* in
a descending Neo4j order.

Indexing PROPERTY_DELTA
-----------------------

One index, on ``PROPERTY_DELTA(base_property, scale, delta)``, created by
``create_constraints`` in ``mmp_kg.utils.neo4j_loader``. Measured on this
build, for ``base_property = '3301363_LogD7.4_none_none'``, ``scale = 'raw'``
and ``delta > 2.0`` (848 matches):

============================================================= ========== ==========
Query                                                          unindexed    indexed
============================================================= ========== ==========
``-[r:PROPERTY_DELTA]->`` filtered on property and delta
  its dbHits                                                     143,175        849
``(a {public_id})-[r:PROPERTY_DELTA]-`` filtered on property
  its dbHits                                                         644        644
============================================================= ========== ==========

Unindexed, the first query is a ``DirectedRelationshipTypeScan`` over all
53,599 relationships; with the index it becomes a
``DirectedRelationshipIndexSeek``. The index built in 0.5 s. The
compound-anchored shape is unaffected either way -- it is served by the
``Compound.public_id`` constraint -- which is why ``property_name`` and
``document_key`` get no index of their own: both only appear in queries that
are already anchored, including the loader's own ``MERGE``.

Reading the deltas back
-----------------------

Everything a transformation did to one compound, in one property:

.. code-block:: cypher

    MATCH (a:Compound {public_id: '211456'})-[r:PROPERTY_DELTA]-(b:Compound)
    WHERE r.base_property = '3301363_LogD7.4_none_none' AND r.scale = 'raw'
    RETURN b.public_id AS other,
           CASE WHEN startNode(r) = a THEN r.delta ELSE 0 - r.delta END AS change
    ORDER BY change DESC

Note the ``CASE``: matched undirected, the relationship is still stored in
canonical order, so reading it from the other end means negating it. The pairs
whose ``LogD`` moves most, over the whole graph, need no such care:

.. code-block:: cypher

    MATCH (a:Compound)-[r:PROPERTY_DELTA]->(b:Compound)
    WHERE r.base_property = '3301363_LogD7.4_none_none' AND r.scale = 'raw'
      AND r.delta > 2.0
    RETURN a.public_id, b.public_id, r.delta ORDER BY r.delta DESC LIMIT 10

Both the raw difference and the scaled ones are present: ``scale`` is ``raw``,
``log`` or ``z``, and ``base_property`` is the property name with that suffix
removed, so a query can ask for the human-readable difference or the
standardised one without parsing names. The raw delta is the difference of the
raw values as mmpdb recorded them, with nothing rounded or rescaled.

Scaffolds
=========

The first sentence of this README says that MMP data is "compounds linked
through the scaffolds they share". Until this was added that was not true of the
graph: mmpdb's ``constant_smiles`` table -- the part of each matched pair that
does **not** change -- reached Neo4j only as a string property on
``MEASURED_PAIR``, and two compounds cannot be joined on a string property.

The scaffold is now a node:

.. code-block:: cypher

    MATCH (c:Compound {public_id: '1209431'})-[:HAS_CONSTANT]->(k:Constant)
          <-[:HAS_CONSTANT]-(other:Compound)
    WHERE other <> c
    RETURN DISTINCT other.public_id, k.smiles

7,021 ``Constant`` nodes and 20,547 ``HAS_CONSTANT`` relationships in the build
from CHEMBL3301361, over all 4,190 compounds. Both come from ``pair`` --
``pair.constant_id`` joined to ``constant_smiles`` -- and both endpoints of each
``pair`` row contribute, because both compounds of a matched pair hold its
constant. That is why the export is a UNION of ``compound1_id`` and
``compound2_id`` rather than a join on one; joining on one would halve the links
and leave every compound that is only ever a ``compound2`` with none.

"Holds this scaffold" is recorded once per (compound, scaffold), not once per
context: a compound holds one scaffold across however many pairs, rule
environments and partners. The per-context detail is ``MEASURED_PAIR``'s, whose
``constant`` property holds the same SMILES, so the two can be joined where a
query needs both::

    MATCH (a:Compound)-[m:MEASURED_PAIR]->(b:Compound)
    MATCH (k:Constant {smiles: m.constant})

A ``Constant`` and a ``Fragment`` are both keyed on a SMILES and are different
kinds of thing -- the fragment is the part that changes, the constant the part
that does not -- so they are separate labels with separate uniqueness
constraints. A SMILES may legitimately appear as both.

High-degree scaffolds
---------------------

Scaffold degree is skewed. Measured on this build:

======================================= =====
Compounds holding one scaffold          value
======================================= =====
most shared, ``[*:1]c1ccccc1``            104
second, ``[*:1]c1ccccc1.[*:2]c1ccccc1``    44
mean over the 7,021 scaffolds            2.93
median                                      2
scaffolds held by 20 compounds or more     19
======================================= =====

Nineteen hubs out of 7,021. Whether that matters depends on the query:

* **Anchored on a compound, it does not.** "Which other compounds share a
  scaffold with this one", run from ``1209431`` -- a compound on the benzene hub
  -- returns 117 compounds in 339 dbHits. The equivalent ``IS_MMP_OF`` lookup is
  239 dbHits.
* **Expanding a hub is quadratic in its degree, and that is inherent.** The
  benzene node alone yields 10,712 ordered compound pairs; the whole-graph
  two-hop over every scaffold returns the 21,481 unordered pairs in about
  105 ms. At this size that is unremarkable, but a query that means "pairs on
  one series" should name the scaffold or filter on its degree rather than
  expanding every hub.

What it does not add
--------------------

**Adjacency**, *within one build*. Verified on this build: the unordered
compound pairs that share a scaffold are exactly the ``IS_MMP_OF`` pairs --
21,481 either way, and the count of pairs that share a scaffold without being
matched pairs is **0**. That follows from how mmpdb indexes one build: it
enumerates every pair inside a constant group, so within the build there is no
way to share a constant and not be a pair.

**The equality does not survive accumulation, and must not be relied on.**
``Constant`` nodes are keyed on the SMILES and merge across builds, while the
pairs are enumerated per build. Load A--B on scaffold K from one document and
C--D on the same K from another, and the shared node holds four compounds: the
two-hop offers all six unordered combinations where only two pairs were ever
measured. Covered by
``test_a_shared_scaffold_does_not_imply_a_recorded_pair_across_builds``, which
asserts exactly that 6 against 2.

So a query that means "compounds observed as a matched pair on *this* scaffold"
has to say so, with an undirected ``MEASURED_PAIR`` carrying the scaffold as its
constant -- ``IS_MMP_OF`` alone is not enough either, since the pair it records
may have been measured on a different scaffold:

.. code-block:: cypher

    MATCH (k:Constant {smiles: $scaffold})
    MATCH (a:Compound)-[m:MEASURED_PAIR]-(b:Compound)
    WHERE m.constant = k.smiles AND a.public_id < b.public_id
    RETURN DISTINCT a.public_id, b.public_id

Read as a cross-check between the two exports, the equality holds for a
single-build graph and is a statement about that build, not about the schema.

What the scaffold node adds is the scaffold *itself*, which no relationship
between two compounds can express: which scaffold two compounds share, which
compounds sit on a given scaffold (a series), how many compounds a scaffold
carries, and a node to group, rank or project on. Those are the queries this is
meant to serve.

A scaffold the graph cannot key
-------------------------------

``constant_smiles.smiles`` is nullable in mmpdb's schema -- ``smiles
VARCHAR(255)``, with no NOT NULL -- so a ``pair`` row can resolve to a constant
and still give no SMILES. ``get_pairs_with_unresolvable_constants`` now refuses
that case alongside the two it already caught (a null ``constant_id`` and a
dangling one), because a node keyed on NULL is not a node and Neo4j's uniqueness
constraint does not constrain one. The refusal says which case each row is. No
such row appears in a database this pipeline built; this guards the schema's
allowance.

Compound property values
========================

The measurements themselves: 19,284 of them in the build from CHEMBL3301361,
over all 4,190 compounds, every compound carrying at least two. They come from
mmpdb's ``compound_property`` table -- one row per (compound, property) holding
the value ``mmpdb index`` was given, which where a compound was measured more
than once in the build is the *mean* of the retained measurements rather than
any single reported number -- which nothing read until now. The graph held
the rule statistics computed *from* these values and not the values: you could
read that a transformation lowers logD by 1.5 standard deviations on average,
but not what either compound measured.

Each value is a relationship to a ``Property`` node::

    (:Compound {public_id})-[:HAS_PROPERTY {value, base_property, scale}]->(:Property {name})

``Property`` is one node per ``property_name`` row -- 39 in this build -- keyed
on the written name, which encodes the scale: ``3301363_LogD7.4_none_none`` and
``3301363_LogD7.4_none_none__z`` are two properties, two nodes and two
measurements per compound. ``base_property`` and ``scale`` are split out of the
name by ``mmp_kg.utils.property_scaling.annotate_property_scale`` during the
export, on the node and on each measurement, so a query can ask for one scale
without matching suffixes in Cypher. The raw value is present and readable, on
the relationship to the unsuffixed name: it is the ChEMBL number with no
transform or standardisation applied, and where the build retained several
measurements of one compound and property it is their unweighted mean, the
number ``write_properties_file`` wrote and ``mmpdb index`` was given. Censored
measurements are dropped by ``drop_censored_measurements`` before that mean is
taken, so a bounded result contributes nothing to it.

A compound cannot hold two values for one property. mmpdb's schema only
*indexes* ``(compound_id, property_name_id)``, so a database built by other
means could hold two, and both would reach the same ``MERGE`` under the same
``document_key`` with the second ``SET`` replacing the first -- a loss the
loader's own count cannot see, because both rows matched their endpoints.
``require_unique_measurements`` in ``mmp_kg.utils.mmpdb_utils`` refuses such a
database before anything is written, naming the compound, the property and the
values. The CHEMBL3301361 build holds 19,284 rows and 19,284 distinct keys.

Two of the 39 properties carry no measurement at all in this build:
``3301374_pKa_B3_none_none`` and its ``__z`` variant. The properties file holds
that column for exactly two compounds (``280148`` and ``2144205``) and neither
survives into mmpdb's ``compound`` table, so ``mmpdb index`` recorded the name
and no values. Both are exported as nodes with no ``HAS_PROPERTY`` relationship,
which says so where it can be read; filtering them out would leave the graph
quietly disagreeing with the database about how many properties the build
defined.

Why a relationship and not a key on the compound
------------------------------------------------

The simpler shape is one key per property on each ``Compound`` node --
``c.logD_raw``, ``c.logD_z`` and so on. It was rejected on three counts, the
third decisive:

* **Sparsity.** Up to 39 keys per node, of which the modes are 2 and 5. The
  distribution is skewed: 1,450 compounds carry 2 values, 1,148 carry 5, and the
  maximum is 26.
* **It cannot be indexed usefully.** A property per key means a Neo4j index per
  key to make "which compounds measure above x" anything but a label scan. One
  relationship index serves every property instead; see `Indexing
  HAS_PROPERTY`_.
* **A scalar on a MERGEd node is overwritten by the next document.** This is the
  one that settles it. ``create_graph`` accumulates documents into one graph,
  and ``node_query`` emits ``SET n.<p> = row.<p>``, so a second document
  measuring the same compound and property replaces the first document's number
  with no trace that it ever held another. Two ChEMBL documents measuring the
  same compound can calibrate or design their assays differently and report
  drastically different values, so the replacement is a real loss, not a
  refresh.

A relationship can be keyed, and this one is keyed on the build's document set,
exactly as a rule statistic is -- ``document_key``, declared in
``mmp_kg.utils.provenance.DOCUMENT_KEYED_QUERIES`` for the export and in
``DOCUMENT_KEYED_TYPES`` for the loader, which keys its fallback on the
relationship type so that a frame supplied through ``load_frames(spec=...)``
under a name of the caller's choosing is protected too. Two builds measuring one
compound for one property are then two relationships, side by side, and neither
overwrites the other.

That is not merely defensive. **The value is a function of the build**, in two
ways that can be read off ``mmp_kg.utils.mmpdb_utils.write_properties_file``:
the number indexed is the *mean* of that compound's measurements across the
build's documents (``aggfunc="mean"``), and on the ``log`` and ``z`` scales it is
transformed and standardised over every compound in the build. A second
document's load does not correct the first value; it produces a different one,
and both are true of their own build.

An export made without provenance -- a reused database whose documents could not
be verified, say -- carries no ``document_key``, and is written as
``(unattributed)`` rather than merging into the attributed measurements, for the
reason `Document provenance`_ gives for the rule statistics.

What a measurement claims
-------------------------

``documents`` and ``document_key`` on one relationship answer different
questions, and both are needed:

* ``documents`` is the **compound's**: the ChEMBL documents that compound was
  measured in. In a two-document build, a compound measured only in one carries
  only that one.
* ``document_key`` is the **build's** whole set, because that is what the number
  is a function of.

Reading the values back
-----------------------

A named compound's measurements, raw and scaled:

.. code-block:: cypher

    MATCH (c:Compound {public_id: '1916282'})-[r:HAS_PROPERTY]->(p:Property)
    RETURN r.base_property AS property, r.scale AS scale, r.value AS value,
           r.document_key AS build
    ORDER BY property, scale

One property on every scale it was written on, for one compound -- the raw
ChEMBL number beside its standardised form:

.. code-block:: cypher

    MATCH (c:Compound {public_id: '10'})-[r:HAS_PROPERTY]->()
    WHERE r.base_property = '3301363_LogD7.4_none_none'
    RETURN r.scale AS scale, r.value AS value, r.document_key AS build
    ORDER BY scale

which on this build returns ``raw 3.34`` and ``z 0.9587313437026247``, both
under the build key ``CHEMBL3301361``. Keep ``document_key`` in the projection
in a graph accumulated over several documents, or two builds' values for one
compound and property come back as two indistinguishable rows.

Selecting compounds by what they measure, with no string matching on the
property name:

.. code-block:: cypher

    MATCH (c:Compound)-[r:HAS_PROPERTY]->()
    WHERE r.base_property = '3301363_LogD7.4_none_none'
      AND r.scale = 'raw' AND r.value > 3.0
    RETURN count(DISTINCT c)

``count(DISTINCT c)`` rather than ``count(c)``: the latter counts matching
*measurements*. One build gives a compound one relationship per (property,
scale), so the two agree here, but in a graph accumulated over several documents
a compound measured above the threshold in each is counted once per build. Add
``AND r.document_key = $build`` to ask the question of one build instead.

Indexing HAS_PROPERTY
---------------------

One composite index, on ``HAS_PROPERTY(base_property, scale, value)``, created by
``create_constraints`` in ``mmp_kg.utils.neo4j_loader``, plus the
``Property.name`` uniqueness constraint that ``MERGE`` needs. Measured on this
build, 19,284 relationships:

=========================================================== ========== ==========
Query                                                       unindexed  indexed
=========================================================== ========== ==========
``base_property = $p AND scale = 'raw' AND value > 3.0``        47,947        864
  its plan                                                   type scan  index seek
``(c {public_id})-[r:HAS_PROPERTY]->(p:Property)``                 111        111
``(c:Compound)-[r:HAS_PROPERTY]->(:Property {name: $n})``        9,382      9,382
=========================================================== ========== ==========

The figures are dbHits; the index built in 0.2 s. The two anchored queries are
served by the node constraints already and the index does not touch them. A
``scale``-only index is not created: three values over the whole set means it
returns a third of the relationships, and a composite index cannot serve its
second component alone in any case.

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

    // Outwards: the contexts this environment sits inside, nearest (least
    // general) first. Follow the arrow.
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

**Test for a root on ``parent_smarts``, not on the absence of an edge.** The
two are not the same thing. An environment also has no outgoing relationship
when the parent mmpdb named is not in the graph — a fingerprint no rule
environment uses, which `the gap`_ covers — and every environment in a graph
loaded before this relationship existed has none either. Counting "no outgoing
edge" as "root" would report those as radius-0 contexts, which they are not.

.. code-block:: cypher

    // The roots: the most general environments, whose parent is the empty
    // string. These are the radius-0 contexts, one per number of attachment
    // points.
    MATCH (e:Environment)
    WHERE e.parent_smarts = ''
    RETURN count(e) AS roots

    // Not roots, but with no parent edge: a parent mmpdb named that the graph
    // does not hold, or an Environment loaded before the hierarchy existed.
    // This should be 0; if it is not, the hierarchy is incomplete, not deeper.
    MATCH (e:Environment)
    WHERE e.parent_smarts <> '' AND NOT (e)-[:HAS_PARENT_ENVIRONMENT]->()
    RETURN count(e) AS without_a_parent_edge

    // Environments that cannot answer either way, having no parent_smarts at
    // all. Nothing this pipeline writes is in this state.
    MATCH (e:Environment) WHERE e.parent_smarts IS NULL RETURN count(e) AS unknown

In a graph built from CHEMBL3301361 that is 3 roots out of 15,198
environments — the radius-0 contexts for one, two and three attachment points
— with ``without_a_parent_edge`` and ``unknown`` both 0, and so 15,195
relationships. The depth distribution is
``{0: 3, 1: 830, 2: 2035, 3: 3200, 4: 4342, 5: 4788}``: a forest of maximum
depth 5, every chain terminating at a root.

.. code-block:: cypher

    // The shape of the hierarchy: how far each environment is from its root.
    // depth_to_root = -1 means the chain does not reach a root, which is a
    // missing parent rather than a depth of zero. Only parent_smarts = ''
    // makes an environment a root.
    MATCH (e:Environment)
    OPTIONAL MATCH path = (e)-[:HAS_PARENT_ENVIRONMENT*]->(root:Environment)
    WHERE root.parent_smarts = ''
    WITH e, count(path) AS routes_to_a_root, max(length(path)) AS depth
    RETURN coalesce(depth,
                    CASE WHEN e.parent_smarts = '' THEN 0 ELSE -1 END)
                                 AS depth_to_root,
           count(e)              AS environments,
           max(routes_to_a_root) AS most_routes_to_a_root
    ORDER BY depth_to_root

``most_routes_to_a_root`` is 1 for every depth but 0: one parent, one route,
no cycles. And the relationship count is the environments that have a parent
in the graph, which is every environment less the roots less any gap:

.. code-block:: cypher

    // Counted in one pass over the environments, so that a zero stays a zero:
    // a separate MATCH that finds nothing returns no row at all, not a count
    // of 0, and the check would then silently return nothing.
    MATCH (e:Environment)
    WITH count(e) AS environments,
         count(CASE WHEN e.parent_smarts = '' THEN 1 END) AS roots,
         count(CASE WHEN e.parent_smarts <> ''
                     AND NOT (e)-[:HAS_PARENT_ENVIRONMENT]->() THEN 1 END) AS missing
    RETURN environments, roots, missing,
           count { ()-[:HAS_PARENT_ENVIRONMENT]->() } AS parent_edges,
           count { ()-[:HAS_PARENT_ENVIRONMENT]->() }
             = environments - roots - missing AS matches

Radius back-off
---------------

``mmpdb predict`` falls back from a specific environment to a more general one
when the specific one has too few pairs, and that is the baseline any model
built on this graph has to beat. With the hierarchy in the graph it is a
traversal rather than a script: walk outwards from a transformation's
environment and watch the statistic's support rise as the context generalises.

A statistic is a ``MMP_RULE_ENVIRONMENT`` relationship between two fragments
carrying ``environment_smarts``, so backing off means walking outwards from
that environment and picking up the same rule's statistic in each enclosing
context. ``*0..`` starts at the environment itself.

Three things have to be pinned down, or the query answers a different question
from the one asked. The graph accumulates builds, so **a document must be
named** on both the starting statistic and the backed-off ones: with two
documents loaded that cover the same transformation, every step returns one row
per document and the first row is whichever the planner happened to emit.
**Step zero must be pinned to the starting relationship itself**, because an
environment used at several radii matches its own ``environment_smarts`` at
every one of them: in CHEMBL3301361 the hydroxyl environment
``[#0;X1;H0;+0;!R:1]-[O;X2;H1;+0;!R]`` serves radii 1 to 5 for a single
transformation, so without ``backed_off = start`` step zero returns five rows
in arbitrary radius order. And **ties at later steps need an explicit order**,
for the same reason: one enclosing environment can carry statistics at several
radii. Ordering by descending radius puts the most specific first.

.. code-block:: cypher

    // Radius back-off: one transformation, property and document, from its
    // least supported radius-5 context outwards. ``pairs`` is the number of
    // matched pairs the statistic was computed from.
    MATCH (from:Fragment {smiles: $from})
          -[start:MMP_RULE_ENVIRONMENT]->(to:Fragment {smiles: $to})
    WHERE start.base_property = $property
      AND start.scale         = 'raw'
      AND start.document_key  = $document_key
      AND start.radius        = 5
    WITH from, to, start
    ORDER BY start.count, start.rule_key   // rule_key breaks a tie on count
    LIMIT 1
    MATCH path = (:Environment {smarts: start.environment_smarts})
                 -[:HAS_PARENT_ENVIRONMENT*0..]->(general:Environment)
    MATCH (from)-[backed_off:MMP_RULE_ENVIRONMENT]->(to)
    WHERE backed_off.environment_smarts = general.smarts
      AND backed_off.property_name      = start.property_name
      AND backed_off.document_key       = start.document_key
      // At step zero, the starting statistic itself and not merely something
      // in the same environment at another radius.
      AND (length(path) > 0 OR backed_off = start)
    RETURN length(path)                 AS steps_out,
           backed_off.radius            AS radius,
           backed_off.count             AS pairs,
           round(backed_off.avg, 3)     AS mean_logd_change,
           round(backed_off.p_value, 4) AS p_value
    ORDER BY steps_out, backed_off.radius DESC

Run against a graph built from CHEMBL3301361, with ``$from`` =
``[*:1]Nc1ncc(F)c([*:2])n1``, ``$to`` = ``[*:1]Nc1nccc([*:2])n1``,
``$property`` = ``3301363_LogD7.4_none_none`` and ``$document_key`` =
``CHEMBL3301361`` (defluorination on a pyrimidine):

.. code-block:: text

    steps_out  radius  pairs  mean_logd_change  p_value
            0       5      2            -0.315   0.3381
            1       4      7            -0.317   0.0003
            2       3      7            -0.317   0.0003
            3       2     11            -0.329   0.0000
            4       1     11            -0.329   0.0000
            5       0     11            -0.329   0.0000

Two pairs at radius 5 say -0.32 log units at *p* = 0.34, which is no evidence
at all; three steps out the same effect rests on eleven pairs at *p* < 0.001.
The estimate barely moves, so here the specific context adds nothing the
general one does not already say — which is what makes the general one a usable
fall-back, and what a model has to improve on. Note that ``steps_out`` and
``radius`` move together in this example but need not: see below. On the
hydroxyl example above they do not, the query giving ``steps_out`` 0 at radius 5
and ``steps_out`` 1 at radius 0, because that environment's parent is already a
root.

.. _the gap:

A parent the graph does not hold
--------------------------------

``get_environment_nodes`` keeps only the fingerprints some ``rule_environment``
uses, and nothing in mmpdb's schema says a parent must be among them. Where one
is not, no relationship can be written: ``edge_query()`` would drop the row
without an error. The export therefore filters those rows itself and
``report_environment_parent_gaps()`` logs how many it filtered, so the gap is
counted on every export rather than assumed to be zero. On a build from
CHEMBL3301361 it is zero, and the log says so.

Such an environment keeps its ``parent_smarts`` and has no outgoing
relationship, which is why the root test above is on ``parent_smarts`` rather
than on the absence of an edge.

Two things the hierarchy deliberately does *not* say
----------------------------------------------------

**Radius is not a property of the environment.** A fingerprint can be reached
at several radii — a bromine substituent has nothing further to enclose, so
its environment stops growing and the same SMARTS serves radii 1 to 5. In
CHEMBL3301361 that is 428 of the 15,198 fingerprints, counted over mmpdb's
``rule_environment`` table; 344 of them reach the graph at more than one
radius, the difference being rule environments with no statistics row and so
no ``MMP_RULE_ENVIRONMENT`` relationship. Radius is therefore a property of
the *rule environment* and stays on ``MMP_RULE_ENVIRONMENT``; putting it on
the node would be a lie for every such fingerprint.

.. code-block:: cypher

    // Environments the graph holds at more than one radius.
    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WITH r.environment_smarts AS smarts, collect(DISTINCT r.radius) AS radii
    WHERE size(radii) > 1
    RETURN count(*) AS fingerprints_at_more_than_one_radius

**A parent is not "one radius smaller".** It is one step out in the containment
hierarchy, which for a fingerprint used at several radii is not a step in
radius at all. Depth in the parent chain is the sound invariant; a query that
assumes ``parent.radius = child.radius - 1`` is wrong.

Indexing
--------

A variable-length traversal needs no index or constraint of its own, and none
was added. The anchor — ``(:Environment {smarts: ...})`` — is served by the
existing ``environment_smarts_unique`` uniqueness constraint, which is backed
by a range index; the expansion itself walks the relationship store from node
to node, which is not something a Neo4j index participates in. Each
environment has exactly one parent and chains are at most five steps, so a
whole ancestry is five hops. ``PROFILE`` of the outwards traversal from a
depth-5 environment, on the 15,198-environment graph built from CHEMBL3301361:

.. code-block:: text

    ProduceResults            dbHits=0  rows=5
      Projection              dbHits=5  rows=5
        Sort                  dbHits=0  rows=5
          Projection          dbHits=0  rows=5
            Filter            dbHits=5  rows=5
              VarLengthExpand(All)      dbHits=11 rows=5
                NodeUniqueIndexSeek     dbHits=2  rows=1

Twenty-three database hits for a complete ancestry. The one thing worth
knowing is that the back-off query above joins statistics on
``environment_smarts``, a relationship property with no index; it is cheap
only because the ``MATCH`` is already anchored on both fragments, so it
expands a handful of relationships rather than scanning the 674,873 in the
graph. A back-off query that is not anchored on a fragment pair would want an
index on ``MMP_RULE_ENVIRONMENT.environment_smarts``; none is added here,
because nothing in the pipeline issues one.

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

Censored measurements
=====================

ChEMBL reports a result outside an assay's window as a **threshold, not a
value**. Human liver microsome clearance (ChEMBL assay 3301370) reads from 3 to
150; outside that, ``standard_value`` holds the limit and ``standard_relation``
holds ``<`` or ``>``. ``drop_censored_measurements`` in
``mmp_kg.utils.mmpdb_utils`` excludes those rows before the properties file is
written, and is right to: treating ``<3.0`` as 3.0 invents a precision nobody
measured, and the error propagates into every statistic derived from it.
**Nothing is imputed in their place** -- not the limit, not the limit halved,
not anything else.

Why the loss is not ordinary missing data
-----------------------------------------

A matched pair needs a value for *both* of its compounds, so a pair with one
censored member contributes nothing. The pairs that disappear are **not a
random sample**: whether a pair survives depends on where its two measurements
fell, which is the very quantity the statistics are about. Low clearance is the
good outcome, so a transformation pushing a compound below the assay's floor
produces a pair that vanishes, and the same holds at the ceiling. That is
selection on the outcome, in both tails.

What that selection did to any particular rule's statistics is **not settled by
these counts, and no direction is claimed for it here**. Three reasons to be
careful:

- Truncation bounds the *measurements*, not the paired differences. Two results
  both reported as ``<3.0`` may differ by almost nothing, while a pair running
  from 10 to 100 survives intact. A removed pair is not necessarily a large
  difference, nor a surviving one a small difference.
- Discarding pairs whose difference was near zero -- both members against the
  same bound -- can *raise* the mean magnitude of what remains rather than
  lower it, so compression towards zero is not a safe assumption.
- Where both members are censored **against the same bound** -- both ``<3.0``,
  as in the worked example's eight -- the delta is not knowable at all and
  those rows carry no direction. Two bounds on *opposite* sides are a different
  case: ``<3.0`` against ``>150.0`` is an increase of more than 147, so the
  direction is known and the magnitude bounded from below, even though the
  value is not.

What can be said is this: for an affected rule, ``count``, ``avg``, ``std`` and
``p_value`` are computed over a subset selected partly by the outcome, and for
the clearance assays that subset is a minority of the candidate pairs. (Not
``num_pairs``: the export takes that from ``rule_environment``, independently
of the property's statistics row, which is why the worked example below reports
``num_pairs`` 123 against ``count`` 3.) The size of the resulting bias, its **direction**, and what
any ``p_value`` would have been on the complete data are all **unknown from
this report**, and settling them needs a model that uses the censored
information -- see the section below on what this release does not do. What the
report does give is the size of the discarded fraction per property, so a
reader can see which rules rest on a small selected subset and which do not.

Worked example
--------------

Rule ``[*:1]Cl -> [*:1][H]`` at radius 0, property
``3301370_CL_mL.min-1.g-1_Homo_sapiens``, on the CHEMBL3301361 build::

    USED (3 pairs):
      1916264 (72.0) -> 1916082 (54.5)   delta = -17.5
      2170994 (21.4) -> 2170989 ( 9.8)   delta = -11.6
       403225 ( 8.7) ->  271012 ( 3.0)   delta =  -5.7
      the graph reports count=3, avg=-11.59, p_value=0.077 -- it fails any p<0.05 filter

    BLOCKED BY CENSORING (11 pair rows):
      3 bounded improvements: 7.0 -> "<3.0", 6.0 -> "<3.0", 5.0 -> "<3.0"
      8 with both members "<3.0"

The second group is honest about what it is: both members below the floor means
the delta is **not knowable**, only that both compounds are at the good end.
They are not improvements and are not counted as any.

Four further pair rows of this rule environment pair a censored compound with
one that was never measured in the assay at all. They are unusable whatever the
instrument had reported, so they are counted in
``blocked_with_a_censored_member`` and not in ``blocked_by_censoring``; see
below. The remaining 105 of its 123 pair rows involve no measurement for this
property on either side.

What the build now records
--------------------------

``property_censoring.json``, written beside ``property_scaling.json`` in the
working directory, holds for each property: the measurements excluded by
direction, the compounds whose only result was censored, and the matched pairs
made unusable against those still usable, both as distinct unordered pairs and
at ``pair``-row granularity. Every property appears, zeros included, so "no
censoring" is stated rather than inferred from an absence. The build log carries
the same per assay, replacing the single aggregate line that covered all fifteen
at once.

Two readings of "the pair censoring cost us", and both are reported:

=================================== ==========================================
``blocked_by_censoring``            Every member without a value had one, and
                                    it was censored. Censoring alone is why
                                    the pair contributes nothing.
``blocked_with_a_censored_member``  At least one member's only result was
                                    censored, but the other may never have
                                    been measured at all. The wider figure --
                                    it overstates what censoring cost.
=================================== ==========================================

On the CHEMBL3301361 build, 732 of 11,649 selected measurements (6.3%) are
censored, concentrated in six of the fifteen assays:

=========================================== ===== =====
Assay                                       ``<`` ``>``
=========================================== ===== =====
3301370 CL, human liver microsomes            274    84
3301371 CL, rat hepatocytes                   115   127
3301372 CL, human hepatocytes                 104    15
3301375 pKa_A1                                  8     0
3301376 pKa_A2                                  3     0
3301362 pKa_B1                                  0     2
=========================================== ===== =====

For assay 3301370 that is 358 of 1,102 measurements -- 32.5% -- and every one
of them is the compound's only result for that assay, so 358 compounds carry no
value at all. The pairs, for ``3301370_CL_mL.min-1.g-1_Homo_sapiens``:

============================== ========= ==============
Pairs                          unordered ``pair`` rows
============================== ========= ==============
usable (both members measured)       693          9,030
blocked by censoring alone           920         11,700
blocked with a censored member     1,775         19,926
============================== ========= ==============

Rat and human hepatocyte clearance show the same pattern; the two pKa assays
are negligible (18 and 6 blocked pair rows).

What the graph records
----------------------

The report answers "how much was lost"; the graph answers "lost from *what*",
which is the question a query can act on. Both are now on
``MMP_RULE_ENVIRONMENT``, in the two places the loss falls.

**On the statistics that exist.** Every ``MMP_RULE_ENVIRONMENT`` relationship
carries ``censored_pairs``, nought included, so ``count`` and the cost of
getting it sit side by side. The column has three readings: a positive number
and nought both mean the build that wrote these statistics counted, and null
means it did not -- an export run without a censoring record clears the
columns rather than writing nought, because it cannot substantiate a figure,
and must not leave an earlier build's figures attached to statistics it has
just recomputed. The worked example above reads ``count = 3,
num_pairs = 123, censored_pairs = 11``. ``avg``, ``std`` and ``p_value`` are
untouched: they are what mmpdb computed over the pairs it had, and this does
not correct them.

**Where no statistic exists at all.** A transformation that lost *every*
candidate pair for a property has no statistics row, so before this it had no
relationship for that property and the graph could not be asked about it. It
now gets one, keyed the same way, carrying ``count = 0`` and **no statistics
property whatsoever** -- no ``avg``, no ``p_value``, no quartiles, because none
was computed. Those are written as explicit nulls, which removes any a previous
build stored under the same key: a transformation that this build finds wholly
censored must not keep an older build's ``avg`` beside ``count = 0``, since
such a row is absent from the query below while still looking measured to
anything reading ``avg``. Hence the one rule a query against this graph must
follow:

.. code-block:: cypher

    // "a transformation we measured" -- not just "a transformation"
    MATCH (f1:Fragment)-[r:MMP_RULE_ENVIRONMENT]->(f2:Fragment)
    WHERE r.count > 0 AND r.scale = 'z'
    RETURN r.rule_key, r.avg, r.censored_pairs

Anything that ranks, weights or projects on a statistic must say ``r.count >
0``; a GDS projection weighted on ``r.avg`` must do so, or the censored
relationships enter it with a null weight.

On the CHEMBL3301361 build that is **45,792 further relationships, 6.8% more**
than the 674,873 the statistics produce. They are not new transformations:
92.9% of the rule environments they belong to already carry a relationship for
some *other* property, and they are separate relationships only because
``MMP_RULE_ENVIRONMENT`` is keyed per property. 127 pairs of fragments
(0.4% of the 29,962 connected) are newly connected by any relationship at all.
Of the measured relationships, 1,611 carry ``censored_pairs`` above nought,
3,096 pair rows in all.

What the counts are, exactly
----------------------------

``censored_pairs`` is the **narrow** reading, ``blocked_by_censoring`` above:
every member of the pair without a value *had* one, and it was a threshold. A
pair whose partner was never measured in the assay at all is not counted,
because censoring is not why it is missing. The wider figure stays in the
report only.

It is counted in ``pair`` **rows**, not distinct unordered pairs, because
``count`` is: on this build ``rule_environment_statistics.count`` equals the
number of ``pair`` rows with a value on both sides for all 674,873 statistics,
and the number of distinct pairs for all but 819 of them. Mixing the two units
on one relationship would make ``count`` and ``censored_pairs`` incomparable.

Three further properties split that total by what the bounds *prove*:

================================= =============================================
``censored_pairs_decrease``       The value fell. An exact result against the
                                  other member's ceiling, two bounds on
                                  opposite sides, or the mirror of either.
``censored_pairs_increase``       The value rose, on the same evidence
                                  reversed.
``censored_pairs_no_direction``   The bounds settle nothing: both members
                                  against the same limit, an exact value
                                  inside it (1.0 against ``<3.0`` may have
                                  gone either way), or two bounds that merely
                                  touch without either excluding the point
                                  they meet at.
================================= =============================================

The three partition the total exactly. **This is not imputation.** A direction
is an inequality the reported bounds entail -- 7.0 to ``<3.0`` fell, by more
than 4.0 and by an unknown amount -- not a substituted value. The inequality is
read strictly: ``<`` and ``>`` exclude their limit, ``<=`` and ``>=`` do not, so
an exact 3.0 against a partner reported as ``<=3.0`` proves nothing at all
while ``<3.0`` proves a fall. Where a compound has several censored results the
bound is on the **mean** of them, because that is what the build indexes:
``<3.0`` and ``<15.0`` permit true values of 2 and 14, whose mean is 8, so
against an exact 5.0 they prove nothing, though the tighter of the two limits
would appear to.

The comparison is made **on the scale the relationship is for**, which is the
scale its ``avg`` would have been signed in. The transforms are non-decreasing,
so a raw inequality usually carries over -- but not always: ``log10`` sends a
non-positive value to NaN, and ``logit`` clips the fraction 0.1% either side, so
two distinct percentages below 0.1% are *one number* on the ``log`` and ``z``
scales. An exact 0.08% against a partner reported as ``<0.05%`` is therefore a
fall in the raw data and no fall at all on the other two, and the three
relationships carry different direction counts accordingly. The pair is blocked
on every scale either way, so ``censored_pairs`` itself does not differ. (ChEMBL document 3301361 carries only ``<`` and
``>``, so the distinction changes no figure here; the policy accepts the
others.) No number is
invented for a censored measurement anywhere in the pipeline, and a direction
count says nothing about magnitude. A compound bounded in *both* directions in
the same assay contributes to none of the three: reading both of its limits as
evidence would claim more than was measured.

Across the build, the 49,260 censored pair rows on the ``count = 0``
relationships split 14,943 decrease, 15,093 increase and 19,224 no direction --
which is itself the reason the earlier sections claim no direction for the
bias: the loss is substantial at *both* tails, not concentrated at one.

What this release does not do
-----------------------------

It does not correct the bias. Everything above is a count of what was lost and
a bound on its direction; no statistic is adjusted, recomputed or replaced, and
nothing is imputed. The separate ``PROPERTY_DELTA_BOUND`` relationship
retains one-sided evidence in the same public ID order as ``PROPERTY_DELTA``.
For example, 7 to below 3 gives ``direction = 'upper'`` and ``bound = -4``.
Two limits on the same side give no edge. See ``docs/index.rst``, “One-sided
differences”, for scales and counts by assay.

Nor does it reconcile the two halves into one relationship per transformation:
the censored counts on a measured relationship and a ``count = 0``
relationship for a property that lost everything are the same fact recorded in
two shapes, because the measured one cannot be created where no statistics row
exists.

One trap worth naming, because it looks like a bug and is not.
``standard_relation`` in this dataset is **never** ``=``: 10,917 of the 11,649
selected rows carry no relation at all, 504 are ``<`` and 228 are ``>``. An
exact measurement carries a null relation, which the default policy keeps. So
``MMPKG_REQUIRE_EXACT_RELATION=1`` rejects **every row**, and the run stops
before indexing: ``write_properties_file`` raises ``No exact measurements
remain after excluding censored values; nothing to index.`` rather than writing
an empty properties file or producing an empty build. That is strict mode
behaving as documented, not a broken dataset.

Interval estimates for rule environments
========================================

Run ``python tools/interval_statistics.py EXPORT OUTPUT`` on a single
attributed CSV export with ``PROPERTY_DELTA_BOUND``. Use a fresh output
directory. The script writes ``rules.csv`` (stored and fitted effects),
``movement.csv``, ``normality.csv`` and ``tests.csv``. These are full-build
statistics and would leak held-out labels into a predictive model.

On CHEMBL3301361, 352 raw rule environments with a stored mean gained
a finite mixed estimate. Magnitudes fell in 179 of 277 human microsomal
clearance fits. No interval test survived adjustment at 5%. See
“Interval regression for rule statistics” in ``docs/index.rst`` for the
assumptions, comparison of tests and worked example.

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

There are no analysis notebooks in this repository at present. The two that
were here — a port of the Neo4j NODES 2020 analysis to current GDS, and the
2020 original — were removed while the schema is still changing, because a
worked example that encodes a schema under revision teaches the wrong one. They
will be written again once it has settled.

Two things a query against this graph has to get right, whatever form it takes:

- The same transformation appears once per property **and** once per scale, so
  anything that ranks, weights or counts ``MMP_RULE_ENVIRONMENT``
  relationships must filter on ``r.scale`` first, or a degree counts
  transformations times scales. ``r.base_property`` and ``r.scale`` are on
  every one of them for this purpose.
- ``MMP_RULE_ENVIRONMENT`` now also carries relationships with no statistics,
  where censoring left no pair to compute one from, so a query that means "a
  transformation we measured" must say ``r.count > 0``. See `Censored
  measurements`_.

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
