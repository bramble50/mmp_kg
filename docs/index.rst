======
MMP_KG
======

Create and analyse a matched molecular pair (MMP) knowledge graph in Neo4j.

MMP_KG builds a Neo4j graph of chemical matched molecular pair data from
ChEMBL, using `mmpdb <https://github.com/rdkit/mmpdb>`_ to find the pairs.
MMP data is naturally a graph — compounds linked through the scaffolds they
share (``HAS_CONSTANT``, see `Scaffolds`_) and the fragments that are
interchangeable between them (``IS_FRAGMENT_OF``) — and putting it in Neo4j
makes it possible to run graph algorithms over medicinal-chemistry
transformation rules.

The pipeline
============

.. code-block:: console

    create_graph --doc-id CHEMBL3301361 -v

1. Query ChEMBL for every assay on the given document(s) and every compound
   measured in them (:mod:`mmp_kg.connectors.chembl_sql`).
2. Write a SMILES file and a properties file, one column per assay
   (:mod:`mmp_kg.utils.mmpdb_utils`).
3. Run ``mmpdb fragment`` to produce a ``.fragdb``, then
   ``mmpdb index --properties`` to build an mmpdb database.
4. Reshape that database into nodes and edges
   (:mod:`mmp_kg.connectors.mmpdb_sql`), and attach the ChEMBL document each
   element came from (:mod:`mmp_kg.utils.provenance`).
5. Load them into Neo4j in batches through the official driver
   (:mod:`mmp_kg.utils.neo4j_loader`).

Loading more documents adds to a single graph. Re-running the same build
leaves the relationship counts unchanged. Run one loader at a time.

Exporting large builds
----------------------

:func:`mmp_kg.utils.mmpdb_utils.export_graph_elements` reads measured
rule relationships in batches of 50,000 rows. Each batch receives the
property scale, censoring columns, document provenance and endpoint key.
Document and Endpoint nodes and their links are created once per export.

A single batch remains a DataFrame. For larger exports, the entry for
``get_fragment_fragment_edges`` has a ``batches()`` iterator and supports
``len()``. It holds a compressed temporary file in ``--temp-dir`` until
the export is released. Allow space for it even with ``--no-load``.
This lets the CSV writer and the loader read the same rows and lets the
loader check every merge key before writing. Other elements still use
memory proportional to their size.

The count and mean check reads SQLite results in batches. The distribution
check groups complete rule environments so all deltas for each statistic
stay together. Both retain the relative tolerance of 1e-9 with an absolute
floor of 1e-9. The export writes the stored values, never a recomputed mean.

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
                                          property mmpdb indexed. Also ``assay_id``,
                                          ``assay_type``, ``standard_type``,
                                          ``standard_units``, ``assay_organism`` and
                                          ``endpoint_key``; see
                                          `What a property column measures`_
Document               node               ``chembl_id`` (key), the ChEMBL document
Endpoint               node               ``endpoint_key`` (key), ``standard_type``,
                                          ``standard_units``, ``assay_organism``; one per
                                          endpoint, the assay left out. No count of its
                                          assays is stored; see
                                          `What a property column measures`_
IS_MMP_OF              Compound--Compound one per *unordered* pair of compounds; read it
                                          undirected, ``-[:IS_MMP_OF]-``. Carries
                                          ``context_count``; see `Matched pairs`_
PROPERTY_DELTA         Compound->Compound one per (matched pair, property, document set):
                                          ``base_property``, ``scale``, ``delta``,
                                          ``property_name``, ``document_key``; directed in
                                          IS_MMP_OF's canonical order, which is what gives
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
MEASURES               Property->Endpoint which endpoint a property column measures. Both
                                          scales of one column point at one endpoint
COMPARABLE_WITH        Property->Property one per *unordered* pair of columns measuring one
                                          endpoint, pairs sharing no compounds included:
                                          ``verdict``, ``n_shared``, ``pearson_r``,
                                          ``spearman_rho``, ``mean_difference``,
                                          ``sd_difference``, ``median_abs_difference``;
                                          read it undirected
====================== ================== =====================================================

Every relationship derived from measurements also carries ``documents``, the
list of ChEMBL document ids it came from. Five carry none: the two provenance
relationships, whose endpoint is the document itself;
``HAS_PARENT_ENVIRONMENT``, which records mmpdb's containment hierarchy and
holds whatever document the build covered; and ``MEASURES`` and
``COMPARABLE_WITH``, which say what a property column measures rather than what
was measured, and whose provenance is the column's own. See
`Document provenance`_.

Matched pairs
-------------

``IS_MMP_OF`` records that two compounds are a matched molecular pair. The
relation is symmetric and a graph built by this release holds exactly one
relationship per *unordered* pair, so **the only correct form is undirected**:

.. code-block:: cypher

    MATCH (c:Compound {public_id: '482192'})-[r:IS_MMP_OF]-(x:Compound)
    RETURN x.public_id, r.context_count

``-[:IS_MMP_OF]->`` returns whichever subset of a compound's pairs happens to
be stored that way round. mmpdb's ``pair`` table orders each row by its
canonicalisation of the *rule*, not by anything asymmetric about the two
compounds: in the build from CHEMBL3301361, 18,926 of 24,036 ordered pairs are
stored in one direction only, and compound ``482192`` has 4 pairs stored
outwards against 12 distinct partners.

The two ``public_id`` values are therefore ordered **lexicographically** —
SQLite's default ``BINARY`` collation, the one the column carries — and grouped,
so the export yields one row per unordered pair. The order is not numeric:
``public_id`` is ``VARCHAR(255)`` and a cast would collapse every non-numeric id
to 0. Which compound lands at ``start_id`` has no chemical meaning; what matters
is that the order is total and stable, so the loader's ``MERGE`` reaches the
same relationship on every re-run.

A graph loaded before this convention existed holds some pairs the other way
round, and the loader's ``MERGE`` matches a directed pattern, so it would create
the canonical relationship beside the stale one rather than finding it. Two
steps handle that, both confined to the rows the load is given:
:func:`mmp_kg.utils.neo4j_loader.canonical_pair_frame` orders and groups the
incoming rows, so a frame from an older export cannot write both directions, and
:func:`mmp_kg.utils.neo4j_loader.normalise_pair_direction` moves any
relationship the graph holds the other way round *for those pairs* onto the
canonical direction, folding it into the relationship already there and keeping
the union of their documents. Both endpoints are looked up by key, so a load
touches no pair it does not write, and a pair no load covers keeps the
direction it was stored in.

That bounds the upgrade, and it also bounds the guarantee: on a graph carried
over from an earlier version, one relationship per pair holds for the pairs that
have been loaded since, not for the rest. An earlier version could store a pair
in *both* directions, and such a pair that no load has covered still has two
relationships, so the undirected lookup returns that partner twice. Use
``DISTINCT`` for partner lookups, and ``count(DISTINCT x)`` for degree, until
every affected document has been reloaded; the README gives the query that
counts how many pairs are still in that state. Such a pair does not corrupt a
sum -- Cypher's aggregations ignore nulls, so ``[3, null]`` sums to 3 -- but a
pair no load has covered contributes no count at all, and an *undirected* match
doubles a total by traversing each relationship from both ends, on a fully
upgraded graph as much as a partly upgraded one. To match the ``pair`` row
count, load one export into an empty graph and sum over a directed match.

Where two records of one pair disagree on a property the load raises
:exc:`mmp_kg.utils.neo4j_loader.ConflictingPairProperties`, naming the property
and both values, rather than choosing a value or folding it to a null that the
write would turn into a deletion. That applies both to a reciprocal pair in the
graph and to two rows in the incoming frame, and the whole check runs before the
load writes anything at all -- before the constraints and the first node --
because each statement the driver sends is its own transaction. A list-valued
property that arrived as text, which is what a CSV round trip does to
``documents``, raises :exc:`mmp_kg.utils.neo4j_loader.UnreadableListProperty`
rather than being read as an absence, and a ``context_count`` that arrived as
text is converted to a nullable integer -- two such strings summed would
concatenate rather than add -- while a value that cannot be a count of ``pair``
rows at all, being fractional, negative, infinite, boolean or not a number,
raises :exc:`mmp_kg.utils.neo4j_loader.UnreadableContextCount`, whichever path
it arrived by. It cannot invent a ``context_count`` for a pair the build does not cover;
it reports how many carry none.

The refusal is a guarantee about a load rather than about the database: the
whole check completes before the first write, so a load cannot half-migrate on
a conflict that was already there, but the pairs are not locked between the
check and the migration. Nothing else should be editing the ``IS_MMP_OF``
relationships of the pairs a load covers while it runs; ``README.rst`` sets out
why isolating them is not available at this size.

``context_count`` is the number of ``pair`` rows the relationship stands for,
summed over both collapsed directions, so the collapse is visible on the edge.
It does not say *what* changed: the identity of those contexts is not carried
here and cannot be recovered from it. The README gives the queries and the
limits of the count in a graph accumulated over several documents.

What changed between two compounds
----------------------------------

``IS_MMP_OF`` says two compounds are a matched pair; ``MEASURED_PAIR`` says by
what transformation. There is one ``MEASURED_PAIR`` per row of mmpdb's ``pair``
table -- 264,432 in the database built from CHEMBL3301361, against 21,481
``IS_MMP_OF``, which is its de-duplicated summary.

.. code-block:: cypher

    MATCH (a:Compound {public_id: '207687'})-[r:MEASURED_PAIR]->(b:Compound {public_id: '208048'})
    WHERE r.radius = 1
    RETURN r.rule_smiles, r.environment_pseudosmiles, r.constant

Each relationship carries ``rule_environment_key`` (the rule, the environment
SMARTS and the radius), ``constant``, ``rule_smiles``, ``environment_smarts``,
``environment_pseudosmiles`` and ``radius``.

**The direction is mmpdb's own and is kept**, unlike ``IS_MMP_OF``'s.
``pair.compound1_id`` holds the rule's from-fragment, so the arrow is the
direction the transformation applies in. ``IS_MMP_OF``'s direction was an
artefact because the rule was discarded from it; here the rule is on the
relationship, so the direction means something. Match it directed for "what
turns a into b" and undirected for "how do a and b differ".

**The constant is part of the identity.** Keyed on the compound pair and rule
environment alone, the 197 groups in this build that hold more than one constant
collapse, losing 383 rows with nothing raised. See ``MERGE_KEY_PROPERTIES`` in
:mod:`mmp_kg.utils.neo4j_loader`.

One index is created, on ``MEASURED_PAIR(rule_environment_key)``: measured on
this build, a lookup by rule environment takes 203 ms and 528,865 dbHits
unindexed against 1.8 ms and 20 indexed. The anchored "what changed between a
and b" query needs none, being served by the ``Compound.public_id`` constraint.

For a frame with distinct combinations of directed endpoints, rule environment
and constant, ``neo4j_loader.load_frames`` uses the rule index. ``edge_query``
looks up candidates by rule environment, checks the constant and both endpoints,
then creates only missing relationships. This avoids searching a compound's
growing list of neighbours for every row. A common rule environment can still
return many candidates.

A repeated or partial load updates existing matches. A second document
adds to ``documents`` on the same measured pair. Property deltas and rule
statistics retain separate relationships per document set. No data is
cleared. Serialise loads into the same database because concurrent writers
could both observe a missing pair before either creates it. Frames with
repeated identities, missing key values or different keys keep the ordinary
``MERGE`` path.

The per-pair property **deltas** are not carried here; see `Property deltas`_
for where they are and why.

Property deltas
---------------

``PROPERTY_DELTA`` carries what a transformation did to a measured property:
one relationship per (matched pair, property, document set), 53,599 of them in
the build from CHEMBL3301361, from mmpdb's ``compound_property`` table joined
to itself over the two compounds of a pair.

The arrow follows the same canonical ordering as ``IS_MMP_OF`` -- the two
``public_id`` values compared as strings, lower first -- and ``delta`` is the
head's value minus the tail's, so the sign reads off the arrow. Compound
``211456`` was measured at -1.15 for ``3301363_LogD7.4_none_none`` and compound
``89786`` at 4.0, giving ``(211456)-[{delta: 5.15}]->(89786)``. This is
deliberately not mmpdb's direction, which ``MEASURED_PAIR`` keeps: a delta
belongs to the unordered pair, not to one ``pair`` row.

.. code-block:: cypher

    MATCH (a:Compound {public_id: '211456'})-[r:PROPERTY_DELTA]->(b:Compound)
    WHERE r.base_property = '3301363_LogD7.4_none_none' AND r.scale = 'raw'
    RETURN b.public_id, r.delta ORDER BY r.delta DESC

Matched undirected, a relationship whose *other* end is the anchor has to have
its delta negated, the stored sign being relative to the canonical order rather
than to the compound asked about; the README gives that query.

The deltas are **not** on ``MEASURED_PAIR``, which exists per rule environment,
constant and radius: a delta varies with none of those, and writing it there
would store 753,054 values in place of 53,599.

4,392 of the 21,481 matched pairs carry no delta, their compounds sharing no
measured property; the export reports that count. Censored measurements are
dropped before the properties file is written, so a missing delta can also mean
a value that was measured only as a bound -- and how often it means that is now
counted per property in ``property_censoring.json``; see `Censored
measurements`_.

The deltas and ``MMP_RULE_ENVIRONMENT``'s statistics are loaded independently,
neither derived from the other, so they cross-check: on this build all 674,873
statistics agree with the deltas they were computed over, to within 1e-9
relative, with the largest difference exactly 0. Most are over a single delta
(median ``count`` 1); the 165 over 20 or more agree exactly as well.

A delta is computed from one value of each compound, so the export refuses an
ambiguous source before it writes: ``require_unique_measurements`` rejects a
database holding two ``compound_property`` rows for one (compound, property),
which would otherwise export two contradictory deltas for the same merge key
and keep whichever landed last. ``load_frames`` likewise requires the merge keys a
delta cannot be written without -- ``property_name`` and ``document_key``,
resolved from the relationship type as well as from the spec entry -- to be
present and non-null before the first write, rather than narrowing the merge
pattern to the columns the frame happens to hold or to what a caller's spec
declared. The README gives both cases.

One index is created, on ``PROPERTY_DELTA(base_property, scale, delta)``: an
unanchored lookup by property and threshold takes 143,175 dbHits unindexed
against 849 indexed, while the compound-anchored shape is 644 either way. The
README gives the queries and the full measurements.

What the rule statistics mean
-----------------------------

``MMP_RULE_ENVIRONMENT`` carries twelve numbers straight out of mmpdb's
``rule_environment_statistics``, computed by ``mmpdb index`` over the paired
differences -- the same differences ``PROPERTY_DELTA`` carries -- in mmpdb's
own direction, from the rule's from-fragment to its to-fragment. mmp_kg reads
that table directly and **never negates a statistic**, so what a query reads
off the graph is mmpdb's own number with mmpdb's own sign.

The definitions, read from ``mmpdblib.index_algorithm.compute_aggregate_values``
in mmpdb 3.1.6 and pinned by ``tests/test_rule_statistics.py`` so that a later
version computing something else fails rather than quietly changing what the
column means:

======================= =====================================================
Statistic               Definition
======================= =====================================================
``count``               matched pairs with a value on both sides; never nought
``avg``                 ``sum(deltas) / count``
``std``                 the **sample** standard deviation, dividing by
                        ``count - 1``; NULL at ``count = 1``
``kurtosis``            the **excess** form, ``n*M4/(M2*M2) - 3``; NULL at
                        ``count <= 2``
``skewness``            ``(sum((d - avg)**3) / n) / ((sum((d - avg)**2) /
                        (n - 1))**1.5)``, which is neither of scipy's two
                        conventions; NULL at ``count <= 2``
``min``, ``max``        the extremes of the sorted deltas
``q1``, ``median``,     "Method 3" quartiles of the sorted deltas, interpolated
``q3``                  differently for each parity of ``count`` modulo 4
``paired_t``            ``(avg / std) * sqrt(count)``, the one-sample t over
                        the paired differences; NULL at ``count = 1``
``p_value``             ``t.sf(abs(paired_t), count - 1) * 2`` -- two-tailed,
                        ``count - 1`` degrees of freedom; NULL at ``count = 1``
======================= =====================================================

"Paired" names the matched pairs the deltas come from; there is no second
sample.

No statistic of the CHEMBL3301361 build disagrees with those definitions
recomputed from the 753,054 deltas the same database holds, to within 1e-9
relative -- largest difference 2e-09, on a ``paired_t`` of 6857.4. Of its
674,873 statistics, 674,535 were checked in every column and 338 only in part:
those carry a value the definitions do not determine at double precision, for
the reasons the next two subsections give, and no recomputation can confirm or
contradict them. The check is
:func:`~mmp_kg.utils.rule_statistics.report_statistic_distribution_agreement`,
which runs wherever the deltas are exported and reports rather than corrects,
as the ``count``/``avg`` check above it does.

Three stored values are not measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**The ``paired_t`` ceiling, which the graph does not store.** Where
``count > 1`` and every pair moved by exactly the same amount, ``std`` is nought
and ``avg / std`` has no value: mmpdb takes the branch before dividing and
writes ``paired_t = 100000000`` -- a hard-coded ceiling its source comments as a
MySQL limitation -- with ``p_value`` NULL. On the CHEMBL3301361 build that is
2,310 relationships, and a further 13 whose computed t was clipped to the same
ceiling.

**The graph stores no ``paired_t`` on those 2,323 relationships**, and no
``p_value`` either. This is the one place the export deliberately differs from
mmpdb, and the reason is that the placeholder is not a measurement while NULL is
already what this graph means by one: mmpdb writes NULL for all five spread
statistics on a single-pair rule environment, and a ``count = 0`` relationship
carries its statistics as nulls for the same reason. Storing ``100000000``
instead put a number eight orders of magnitude from any real value into
``avg()`` and the other aggregations, which NULL is excluded from; past a
threshold such as ``WHERE r.paired_t > 5``, which NULL fails; and into any model
trained on the column. It was also unsigned -- written as ``+100000000``
whatever the direction, the branch being taken before ``avg / std`` -- so 1,121
relationships whose ``avg`` is negative carried the largest positive t statistic
in the table.

Nothing is lost, because the placeholder said nothing the other columns do not.
To select exactly the relationships whose statistic was suppressed::

    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WHERE r.count > 1 AND r.paired_t IS NULL
    RETURN r

That is the whole set, and it rests on an invariant of mmpdb's own:
``compute_aggregate_values`` writes ``paired_t = NULL`` only where ``count``
is 1, so a null ``paired_t`` beside a count above 1 can only be a suppression.

The narrower query, which is the one a reader is more likely to reach for::

    MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
    WHERE r.count > 1 AND r.std = 0            // the zero-spread rows only
    RETURN r

finds only the rows whose spread was nought -- 2,310 of the 2,323 on this
build. It is the right query for "every pair moved by the same amount", which
is the condition mmpdb branched on, but it is **not** the set of suppressions:
the 13 rows whose computed t was clipped to the same ceiling have a real spread
and it misses them. An audit that does not depend on the export at all can
count them in the mmpdb file directly:

.. code-block:: sql

    SELECT COUNT(*) FROM rule_environment_statistics WHERE paired_t = 100000000;

``avg`` still carries the size and the direction of the change, which is what
separates the two cases the placeholder reported with one number. Where ``avg``
is non-nought the limit of the t statistic really is infinite, and those rows
carry the most reproducible evidence a transformation can give. Where ``avg`` is
nought as well -- 111 of the 2,323 -- the quantity is ``0 / 0``, undefined
rather than infinite: every pair moved by exactly nothing, which is evidence of
no change at all.

The stored ``rule_environment_statistics`` table is untouched, and the agreement
check reads it directly, so what mmpdb computed is still checked against the
deltas in full.

**t statistics from rounding.** Where the deltas differ only in their final bit
-- the same difference computed from different measurements, which the ``z``
scale produces readily -- the standard deviation is of order 1e-17 and the t
statistic of order 1e16. 46 relationships on this build, of which 35 carry a
``p_value`` below 0.05 (nought, or 6.4e-09) and 22 a ``paired_t`` of up to
1.3e16, the largest magnitude in the table. So ``p_value < 0.05`` admits them
and ``ORDER BY abs(r.paired_t) DESC`` returns them ahead of every real
measurement. They are a vanishing share of the build and they sit exactly where
a query looks first. 13 of the 46 had their t clipped to mmpdb's ceiling and so
are suppressed with it, along with the ``p_value`` of 6.4e-09 that came with
them; the other 33 are stored as computed, because the graph does not decide
which measurements are too small to believe.

**Skewness with no spread.** ``std`` and ``kurtosis`` come from mmpdb's
incremental helpers, whose running mean is exact when every delta is identical,
so both report that case faithfully as nought and NULL. ``skewness`` is
computed from ``sum(deltas) / count`` instead, which for a delta such as -0.4
is not that value, so both central moments are a few parts in 1e-16 and their
ratio is whatever they round to: three deltas of -0.4 give
``skewness = 0.544``, three of 0.1 give -0.544, three of -0.5 -- exactly
representable -- give 0.0. 27 of the 292 relationships with ``count > 2`` and
``std = 0`` carry a value above 0.5 in magnitude. Nothing is asymmetric about
them.

Of the three, only the ceiling is suppressed on the way into the graph, because
only the ceiling is a placeholder rather than a computed value. The rounding
artefacts and the skewness noise *are* what the definitions give for the data,
so dropping them would be the pipeline deciding which of mmpdb's numbers to
believe, which it does not do. They are documented, tested and left alone.

Where a statistic is NULL
~~~~~~~~~~~~~~~~~~~~~~~~~

630,439 of the 674,873 statistics -- 93.4% -- are over a single pair, where
``std``, ``kurtosis``, ``skewness``, ``paired_t`` and ``p_value`` are all NULL
and the five positional statistics are that one delta. A filter such as
``r.std < 0.5`` therefore drops 93% of the graph's statistics silently, and so
does any significance filter. ``count = 0`` relationships, written for a
transformation censoring left with no usable pair, carry **no statistic at
all**, ``avg`` included; see `Censored measurements`_.

.. warning::

   **Neo4j returns NULLs first in descending order.** So the natural ranking
   query is led by relationships that carry no statistic at all::

       // Wrong: the first 632,762 rows have no paired_t.
       MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
       RETURN r ORDER BY r.paired_t DESC LIMIT 20

   Every ranking, weighting or training query over a statistic that can be NULL
   -- which is all ten of them -- needs the column constrained::

       MATCH ()-[r:MMP_RULE_ENVIRONMENT]->()
       WHERE r.paired_t IS NOT NULL
       RETURN r ORDER BY r.paired_t DESC LIMIT 20

   Ascending order puts NULLs last, so ``ORDER BY r.p_value`` is safe where
   ``ORDER BY r.p_value DESC`` is not. Aggregations are the other way round:
   ``avg()``, ``sum()`` and ``percentileCont()`` skip NULLs, with a server
   warning, so they describe only the relationships that carry the statistic --
   which is what you want, but ``count(r)`` beside them is not the number of
   values they used. Use ``count(r.paired_t)``.

Statistics do not move between builds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A statistic is computed over the pairs that have a value for *its own*
property, so adding a second document's compounds to a build cannot change it.
Measured: of the 674,873 statistics in the CHEMBL3301361 build, every one has a
counterpart under the same ``rule_key`` in a joint build over CHEMBL3301361 and
CHEMBL1156824, and all twelve statistics are identical on every one of them.

``num_pairs`` is the exception, legitimately: it is ``rule_environment``'s own
column, the pairs a rule environment has whatever was measured on them, so the
joint build counts the second document's pairs too -- 376 against 381 on
``[*:1]C>>[*:1][H]`` at radius 0, and 1,206 of the 674,873 keys differ in it.
A statistic that moved would mean document provenance had leaked into a
measurement, which is why ``tests/test_rule_statistics.py`` enforces this over
three real builds.

An upstream note
~~~~~~~~~~~~~~~~

mmpdb's own reverse-direction queries (``mmpdblib/schema.py``) build the
reversed result by negating ``avg``, swapping and negating ``min``/``max`` and
``q1``/``q3`` and negating ``median``, while carrying ``paired_t`` and
``skewness`` through unchanged. ``p_value`` is two-tailed and so genuinely
direction-free, but ``t = (avg / std) * sqrt(n)`` negates with ``avg``, and so
does a third central moment, so a reversed row contradicts its own mean. This
graph is unaffected -- mmp_kg reads the table rather than those queries, and
negates nothing -- and the finding is recorded here for an upstream report.

The environment hierarchy
-------------------------

mmpdb describes each matched pair in a chemical environment — the atoms around
the attachment point, at radii 0 to 5 — and records in
``environment_fingerprint.parent_smarts`` which environment encloses which.
``HAS_PARENT_ENVIRONMENT`` carries that containment into the graph, so
"this environment's more general context" is one hop rather than a string
comparison in application code. ``parent_smarts`` stays on the node; the
relationship is additional.

**The arrow points from the specific environment to the general one** — child
→ parent, outwards. Walk it as written for the enclosing contexts,
``<-[:HAS_PARENT_ENVIRONMENT*]-`` for the more specific ones. A root has no
outgoing relationship, every other environment whose parent is in the graph has
exactly one, and the chains form a forest. Test for a root on
``parent_smarts = ''`` rather than on the absence of an edge: an environment
whose parent is not in the graph has none either, as does every environment
loaded before this relationship existed, and neither is a radius-0 context.
:func:`mmp_kg.utils.mmpdb_utils.report_environment_parent_gaps` counts the
first case on every export. The README gives the queries, including a worked
radius back-off.

The ``QUERIES`` entry in :mod:`mmp_kg.connectors.mmpdb_sql` exports only the
edges whose *both* endpoints are ``Environment`` nodes, because
:func:`mmp_kg.utils.neo4j_loader.edge_query` MATCHes each endpoint before the
``MERGE`` and discards a row naming a missing one without raising. Roots are
filtered on ``parent_smarts <> ''``, and
:func:`mmp_kg.utils.mmpdb_utils.report_environment_parent_gaps` logs how many
children name a parent that no rule environment uses and so is not a node.

Radius is not a property of the environment and was not added to the node: a
fingerprint can be used at several radii, so radius belongs to the *rule
environment* and stays on ``MMP_RULE_ENVIRONMENT``. For the same reason a
parent is not "one radius smaller" — it is one step out in containment, which
for a fingerprint used at several radii is not a step in radius.

Scaffolds
---------

The scaffold each matched pair holds constant — mmpdb's ``constant_smiles`` —
is a node, ``(:Constant {smiles})``, reached from both compounds of every
``pair`` row by ``HAS_CONSTANT``: 7,021 nodes and 20,547 links in the build from
CHEMBL3301361. Until this was added the constant reached the graph only as a
string property on ``MEASURED_PAIR``, and two compounds cannot be joined on a
string property, so the claim at the top of this page was not true of the graph.

.. code-block:: cypher

    MATCH (c:Compound {public_id: '1209431'})-[:HAS_CONSTANT]->(k:Constant)
          <-[:HAS_CONSTANT]-(other:Compound)
    WHERE other <> c
    RETURN DISTINCT other.public_id, k.smiles

A link is one per (compound, scaffold), not one per context; the per-context
detail is ``MEASURED_PAIR``'s, whose ``constant`` property holds the same
SMILES. A ``Constant`` and a ``Fragment`` are both keyed on a SMILES and are
different kinds of thing — the fragment is what changes, the constant what does
not — so they are separate labels with separate constraints.

Scaffold degree is skewed: ``[*:1]c1ccccc1`` is held by 104 compounds, against a
mean of 2.93 and a median of 2, and 19 of the 7,021 scaffolds are held by 20 or
more. Anchored on a compound that does not matter — "which other compounds share
a scaffold with this one" is 339 dbHits for a compound on that hub — but
expanding a hub is quadratic in its degree (the benzene node alone yields 10,712
ordered compound pairs), so a query meaning "pairs on one series" should name
the scaffold rather than expand every hub.

Within one build it adds no *adjacency*: the compound pairs that share a
scaffold are exactly the ``IS_MMP_OF`` pairs, 21,481 either way with none
sharing a scaffold without being a matched pair, because ``mmpdb index``
enumerates every pair inside a constant group. **That equality does not survive
accumulation.** ``Constant`` nodes merge across builds while pairs are
enumerated per build, so A--B on scaffold K from one document and C--D on the
same K from another leave four compounds on the node: six unordered two-hop
combinations against two measured pairs. A query meaning "observed as a matched
pair on this scaffold" must say so, with an undirected ``MEASURED_PAIR`` whose
``constant`` equals the scaffold's SMILES — ``IS_MMP_OF`` alone may record a
pair measured on a different scaffold.

What the node adds is the scaffold itself — which scaffold two compounds share,
which compounds sit on one, and a node to group, rank or project on.

Compound property values
------------------------

The measurements mmpdb was given, which nothing read until now: 19,284 of them
in the build from CHEMBL3301361, over all 4,190 compounds. Each is a
relationship to a ``Property`` node,
``(:Compound)-[:HAS_PROPERTY {value, base_property, scale}]->(:Property {name})``,
one node per property mmpdb indexed — 39 in this build, of which 2 carry no
measurement because the only compounds measured for them did not survive
fragmentation.

A key on the ``Compound`` node would have been simpler and is wrong for this
graph: ``node_query`` emits ``SET n.<p> = row.<p>``, so a second document
measuring the same compound and property would replace the first document's
number silently. The value is a function of the build — it is the mean of that
compound's measurements across the build's documents, and on the ``log`` and
``z`` scales it is standardised over every compound in the build — so the
relationship is keyed on ``document_key`` and two builds' values sit side by
side. ``documents`` on the same relationship is the compound's own, which can be
a subset of the build's set.

``base_property`` and ``scale`` are split out of the written name during the
export, so selecting one scale is a property lookup rather than a suffix match:

.. code-block:: cypher

    MATCH (c:Compound)-[r:HAS_PROPERTY]->()
    WHERE r.base_property = '3301363_LogD7.4_none_none'
      AND r.scale = 'raw' AND r.value > 3.0
    RETURN count(DISTINCT c)

which is served by the composite index ``HAS_PROPERTY(base_property, scale,
value)``: 864 dbHits against 47,947 for the same query as a relationship type
scan. ``DISTINCT`` because ``count(c)`` counts matching measurements, which in a
graph accumulated over several documents is one per build rather than one per
compound; add ``AND r.document_key = $build`` to ask the question of one build.

The raw value is kept and readable, the ChEMBL number with no transform applied
— where the build retained several measurements of one compound and property, it
is their unweighted mean, censored results having been dropped first. See
`Property scales`_.

A compound cannot hold two values for one property: mmpdb only indexes
``(compound_id, property_name_id)`` without making it unique, so
``require_unique_measurements`` refuses such a database before the export,
naming the compound, the property and the values. Both rows would otherwise
reach the same ``MERGE`` and the second would replace the first in place.

Document provenance
-------------------

The graph accumulates across many documents, and two documents containing the
same assay can give very different results for the same compound, so analyses
must be separable by document. Two things make that more than adding a column.

Nodes are shared on purpose: a compound measured in two documents is one node,
keyed on ``public_id``, so a scalar ``document`` property would be overwritten
by whichever document loaded second. Documents are therefore nodes of their
own, reached through ``MEASURED_IN`` from a compound and ``DERIVED_FROM`` from
a fragment or environment, and a node may belong to any number of them.

Rule statistics belong to a *document set*, not a document. ``mmpdb index``
computes each statistic over every pair in the build that has a value for the
property, so a statistic from a build covering two documents is a joint
statistic that cannot honestly be attributed to either alone.
``MMP_RULE_ENVIRONMENT`` is therefore merged on ``rule_key`` and
``document_key`` together, ``document_key`` being the build's document set as
one sorted, ``+``-separated scalar. Loading a build whose document set overlaps
one already in the graph then adds a statistic beside the existing one instead
of replacing it.

Attribution is as precise as the data allows and no more: a compound's
documents are exact, a fragment's are derived from the compounds it is a
fragment of, an environment's from the fragments in it, and a rule statistic's
is the build's whole document set. See :mod:`mmp_kg.utils.provenance`.

A row loaded without a ``document_key`` column — an export from before this was
added, or a build that could not be attributed — takes the reserved key
``(unattributed)`` rather than merging on ``rule_key`` alone, which would match
every attributed copy of the rule at once and let one ``SET`` overwrite all of
them. Relationships written before this was added carry no ``document_key`` at
all; they are left as they are, and ``WHERE r.document_key IS NULL`` finds
them.

A reused mmpdb is attributed only if its provenance digest verifies.
``--force-reuse`` overrides that digest, and an export from a forced reuse that
did not match carries no provenance at all — no ``Document`` node and no
provenance relationships — because the database may have been built from other
documents entirely. The run summary reports ``provenance_verified: false`` and
the ``requested_documents`` that were not attributed.

Property scales
---------------

Each assay is written on up to three scales, indexed by mmpdb as separate
properties and carried into the graph as separate relationships distinguished
by ``scale``: ``raw`` (the ChEMBL value, for reading), ``log`` (log10 for
positive concentrations and rates, logit for bounded percentages, omitted for
quantities that are already logarithmic), and ``z`` (the ``log`` scale
standardised, so that a rule's ``avg`` is an effect size comparable between
properties). ``base_property`` is the assay the three share.

The statistics cannot be rescaled after indexing, because the logarithm of a
mean difference is not the mean of the logarithms of the differences. See
:mod:`mmp_kg.utils.property_scaling` for the transform rules, and
``property_scaling.json`` in the working directory for the parameters a given
build used.

Because one transformation now has a relationship per scale, a query that
ranks, weights or counts rule relationships should say which scale it means
(``WHERE r.scale = 'z'``); one that does not compares standardised effect sizes
with raw concentrations, and counts each transformation two or three times.

What a property column measures
-------------------------------

A property column's name is built from ``assay_id``, ``standard_type``,
``standard_units`` and ``assay_organism`` together
(:mod:`mmp_kg.connectors.chembl_sql`), and an assay belongs to exactly one
ChEMBL document. ``3301370_CL_mL.min-1.g-1_Homo_sapiens`` is therefore unique to
one assay in one document, which is what keeps two depositors' calibrations
separable -- and also what stopped the graph from being asked a question as
ordinary as "every human liver microsome clearance delta", the endpoint being a
substring of a name and nothing else.

:mod:`mmp_kg.utils.endpoints` puts the decomposition in the graph as data: an
``Endpoint`` node per distinct ``(standard_type, standard_units,
assay_organism)``, a ``MEASURES`` relationship from each ``Property`` to it, the
three fields on the ``Property`` itself, and ``endpoint_key`` beside
``property_name`` on the measurements, the deltas and the rule statistics, so a
query can filter on the endpoint without matching substrings.

.. code-block:: cypher

    MATCH (a:Compound)-[d:PROPERTY_DELTA]->(b:Compound)
    WHERE d.endpoint_key STARTS WITH 'cl|ml.min-1.g-1|homo sapiens'
      AND d.scale = 'z'
    RETURN d.property_name AS assay, count(*) AS deltas
    ORDER BY deltas DESC

Nothing is pooled
~~~~~~~~~~~~~~~~~

Nothing is merged, averaged or renamed. The per-assay property column is
unchanged and stays the identity of every measurement, delta and statistic:
``endpoint_key`` is **never part of a merge key**, two assays measuring one
endpoint remain two columns with two sets of statistics, and a graph loaded
before this existed gains the endpoint fields without a single value changing.

That is deliberate. A model can treat each column as its own task and ignore the
endpoint, or treat the endpoint as the task and the column as a calibration
covariate, and the same graph supports both -- which is what lets the two be
compared on one dataset. Merging the columns would settle that question by
discarding the losing option, and would discard with it the per-assay
calibration that `Document provenance`_ exists to preserve.

Pooling two columns is a decision, and this records the evidence for it rather
than taking it. ``COMPARABLE_WITH`` carries, for every pair of columns measuring
one endpoint, how many compounds the two have in common and how well they agree
on them, with a ``verdict`` of ``no_overlap``, ``too_few_shared`` or
``measured``. **Pairs with no compounds in common are recorded too**, and across
ChEMBL they are the usual case: a report of only the comparable pairs would read
as though pooling were generally supported. The same evidence is written to
``endpoint_pooling.json`` in the working directory, whatever the figures are --
a build whose assays share no endpoint at all is itself the answer to "may these
be pooled?", and an absent report cannot be told from a question never asked.

Correlations are over the compounds the two assays share, on **the measurements
the build kept** -- :attr:`~mmp_kg.utils.censoring.CensoredMeasurements.exact`,
the rows that survived the same exact-value policy and the same settings that
decide what reaches the properties file, see `Censored measurements`_ -- with
replicates averaged as the properties file averages them, and are omitted below
five shared compounds, where a perfect correlation is as likely to be chance as
agreement. Drawing a correlation through a measurement the build excluded would
describe numbers the graph does not hold, and would be read as describing the
numbers it does.

A ``COMPARABLE_WITH`` relationship is written only between ``Property`` nodes
this export actually wrote. The evidence names columns by their base property,
and a column can have no node: an export of ``--property-scale z`` alone writes
only ``<base>__z``, and a column whose every measurement was censored is dropped
before the properties file is pivoted. Those comparisons stay in
``endpoint_pooling.json``, where naming a column that was not exported is a true
statement about the build, and are left out of the graph, where the row would
either fail the load or attach itself to a node left by an earlier build.

What the assays were measured against
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The three fields of an endpoint key can be read off any one of its columns,
because every column under the key agrees on them by construction. The target
cannot: the key says what was measured and in what units, and nothing about
what it was measured *against*. Across the 23 candidate documents of ChEMBL 37,
24 of 193 endpoints pool assays naming more than one target, and
``ic50|nm|homo sapiens`` alone spans 44 of them. It is not only the potency
assays -- 6 of those 24 are wholly ``assay_type`` ``A``.

So each ``Property`` carries the ``target_chembl_id`` of its own assay, where
there is exactly one and no ambiguity, and the ``Endpoint`` carries
``target_chembl_ids``, the list of those its assays name. The canonical CHEMBL
id rather than the dump's integer ``tid``, for the reason
``canonical_document_ids`` gives for ``doc_id`` -- the integer key is local to
one dump, so a graph built from two of them could not agree about a target.
Empty where no assay names one, which is the usual case for ADME and
physicochemical endpoints: ChEMBL points those at a placeholder target
(``CHEMBL612558``, "ADMET") or at none.

.. code-block:: cypher

    MATCH (p:Property)-[:MEASURES]->(e:Endpoint)
    WHERE size(e.target_chembl_ids) > 1
    RETURN e.endpoint_key, e.target_chembl_ids,
           collect(DISTINCT p.target_chembl_id) AS per_assay

``endpoint_pooling.json`` names, under ``endpoints_with_several_targets``, the
endpoints whose assays differed on target *in that build* -- the statement the
graph cannot make, its list being cumulative. It is what says whether a
disagreement between two columns is about calibration at all: two assays
measured against different proteins are expected to disagree, and that is not
evidence about pooling.

The list **accumulates**, like a relationship's ``documents`` and for the same
reason. An ``Endpoint`` is keyed on its endpoint key alone, so every build
measuring that endpoint writes the same node, while the targets belong to the
assays. Stored flat it was overwritten: verified against a live server, an
endpoint written by a build whose assays named two targets and then by one
naming a single target read back as having that one, so the graph claimed a
single-target endpoint where three assays across two documents named two. How
many there are is ``size(e.target_chembl_ids)`` at read time rather than a
stored count, for the same reason the assay count is not stored.

Nothing counts the assays reaching an endpoint, because an ``Endpoint`` is shared
by key across every build and ``node_query`` assigns each incoming node property
unconditionally: a stored count would be overwritten by whichever document was
loaded last, so loading two assays and then one document holding one of them
would leave ``assays = 1`` with two reaching the endpoint. The ``MEASURES``
relationships are the record:

.. code-block:: cypher

    MATCH (p:Property)-[:MEASURES]->(e:Endpoint)
    WHERE e.endpoint_key = 'cl|ml.min-1.g-1|homo sapiens'
    RETURN count(DISTINCT p.assay_id) AS assays

The per-build figure is in ``endpoint_pooling.json``, which describes one build
rather than an accumulating graph.

That report, like ``property_scaling.json`` and ``property_censoring.json``, is
written to ``MMPKG_TEMP_DIR`` and **replaced by the next build that uses the
same working directory**. Where the per-build figures are to be kept -- which is
the point of them, since the graph deliberately holds no per-build count -- give
each build its own ``MMPKG_TEMP_DIR``, or copy the report out before the next
run. Nothing in the pipeline archives it.

What the key does not separate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An endpoint is ``(standard_type, standard_units, assay_organism)`` and nothing
else, so it does **not** separate potency assays by target. An ``IC50`` in nM
against human is one endpoint whether it was measured against a kinase or a
protease. Potency is target-specific in a way that logD and clearance are not,
so two such columns have no reason to agree, and a poor ``COMPARABLE_WITH``
verdict between them says nothing about whether ADME assays may be pooled.

On a five-document build of assay types ``A``, ``P``, ``B`` and ``F`` -- 51
columns, 36 endpoints, 9 of them measured by more than one assay, 27 candidate
pairs -- every pair with enough overlap to compare was a potency pair, and five
of the six disagreed, Pearson *r* running from -0.49 to 0.28. That is the
expected result for assays against different targets, not a finding about
pooling.

The target is therefore not in the key and is not claimed to be. It *is*
carried beside it -- ``target_chembl_id`` on each ``Property`` and
``target_chembl_ids`` on each ``Endpoint``, see `What the assays were measured
against`_ -- so which endpoints pool assays against different targets is a
question the graph answers rather than one a reader has to infer from
``assay_type``. ``assay_type`` is carried too, and is the cheaper filter when
the intent is simply to leave potency out of a grouping:

.. code-block:: cypher

    MATCH (p:Property)-[:MEASURES]->(e:Endpoint)
    WHERE NOT p.assay_type IN ['b', 'f']
    RETURN e.endpoint_key AS endpoint,
           count(DISTINCT p.assay_id) AS assays
    ORDER BY assays DESC

Why the units are a problem
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``standard_units`` is free text. ``Papp`` appears in ChEMBL 37 as
``10^-6 cm/s``, ``10'-6 cm/s``, ``10-6 cm/s`` and ``nm/s`` -- four endpoint keys
for one endpoint, one of them a different unit. The key normalises whitespace
and case and nothing else, deliberately: deciding that two spellings mean the
same unit is a chemistry judgement, and guessing it would quietly pool assays on
a typo. The spellings stay distinct, and the evidence says what overlap they
have.

A field the assay data does not give -- an organism on a physicochemical
measurement, say -- is written as ``(unknown)`` rather than left absent, because
a null cell in an export frame removes a stored property rather than leaving it
alone.

Interval regression for rule statistics
----------------------------------------

Run ``python tools/interval_statistics.py EXPORT OUTPUT`` with the directory
from one attributed ``--write-csv`` build including
``get_compound_property_delta_bounds.csv`` and a fresh output directory.
``tools/interval_statistics.py`` (``analyse``) joins the pair frames to each
rule context. Reversing an arrow negates the difference and exchanges upper
and lower limits (``utils/interval_statistics.py``, ``oriented``). Each radius
and constant contributes as in the stored statistics. No z columns are read
into the fits. Use this for analysis only. The fitted location uses every
pair in the build, including any held-out labels, so using it as a predictor
would leak the answer. The graph and ML export are unchanged.

For a Gaussian difference with location μ and spread σ, ``fit`` adds the log
density for each point, log Φ((u − μ)/σ) for each upper limit u and
log Φ((μ − l)/σ) for each lower limit l. Here Φ is the standard normal CDF.
``_loss`` evaluates both tails with ``log_ndtr``. Same-side pairs contribute
nothing. A finite maximum needs constraints on both location and spread.
For example, a single point satisfying every bound permits σ to approach
zero. Such rows retain their stored statistics and a status, with the fit
left blank. Bounds alone gave no finite unique fits in this build.

Verified on CHEMBL3301361
~~~~~~~~~~~~~~~~~~~~~~~~~

``rules.csv`` holds all 428,776 raw and log rule environments by property,
including the stored mean, estimate, signed change and change in magnitude.
``movement.csv`` summarises the rows with both a stored mean and a finite
mixed fit. Each row has equal weight. The last two columns count increases
and decreases in magnitude. The raw units differ between assays.

.. list-table::
   :header-rows: 1

   * - Assay and scale
     - Fits
     - Mean avg
     - Mean estimate
     - Mean change
     - Median absolute change
     - Larger
     - Smaller
   * - 3301370 raw
     - 277
     - −1.542
     - −1.224
     - +0.318
     - 5.786
     - 98
     - 179
   * - 3301371 raw
     - 60
     - 5.548
     - 15.149
     - +9.601
     - 38.478
     - 38
     - 22
   * - 3301372 raw
     - 15
     - −4.506
     - 7.510
     - +12.015
     - 22.151
     - 13
     - 2
   * - 3301370 log
     - 284
     - −0.025
     - −0.006
     - +0.020
     - 0.279
     - 152
     - 132
   * - 3301371 log
     - 62
     - 0.024
     - 0.278
     - +0.255
     - 0.540
     - 41
     - 21
   * - 3301372 log
     - 15
     - −0.025
     - 0.324
     - +0.349
     - 0.749
     - 15
     - 0

Of the 352 raw mixed fits, 211 rest on just one point. Mean magnitude
changed by −1.123 on 3301370, +0.897 on 3301371 and +30.077 on 3301372.
Only the three clearance assays supplied mixed fits. The one pKa_A2 bound
had no point in its rule environments. Other endpoints had no bounds.

Does a Gaussian fit the points?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``normality.csv`` reports Shapiro–Wilk W and nominal p for 3–5,000
non-constant exact pair differences per property (``normality``). This
pooled screen mixes rules. The second screen tests each non-constant
radius-zero rule with at least five exact differences in rule order.
Counts below show rejections at 0.05 among eligible rules.

- 3301370, 693 points. Raw W 0.928 (p 1.05e−17), log 0.995 (0.0137).
  Both scales rejected in one of two rules.
- 3301371, 422 points. Raw W 0.942 (p 9.02e−12), log 0.994 (0.112).
  Both scales rejected in one of three rules.
- 3301372, 138 points. Raw W 0.913 (p 2.14e−7), log 0.987 (0.207).
  The only eligible rule rejected on raw and passed on log.
- 3301362, 250 points. W 0.828 (p 6.25e−16), neither of two rules rejected.
  3301375, 179 points, W 0.932 (p 1.87e−7). 3301376, four points,
  W 0.917 (p 0.523). Neither latter assay had an eligible rule.

Interpretation is limited. The raw clearance distributions depart strongly
from Gaussian, log improves the pooled fit and few rules are testable.
Exact observations are themselves selected by assay limits. Treating the
bounds as non-informative censoring conditional on the rule is an assumption,
since a limit on a difference depends on the other measurement. These checks
cannot establish the shape of the missing tails.

Which comparisons cross 0.05?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``compare`` profiles σ under a zero mean and uses an asymptotic one-degree
likelihood-ratio test. ``tests.csv`` compares that test with the stored paired
t-test and with the same likelihood test on points alone. A missing stored
p-value or paired t excludes the comparison, including zero spread and
the suppressed placeholder. ``summarise`` adjusts each column separately
using Benjamini–Hochberg within scale.

- Of 139 comparable raw rows, nine entered nominal significance (six
  distinct fragment transformations) and one left relative to the stored
  test. By assay the gains/losses were 7/0, 0/1 and 2/0 for 3301370,
  3301371 and 3301372 respectively. Holding the test fixed gives 4/2,
  0/2 and 1/0, or five gains and four losses.
- Of 142 comparable log rows, ten entered and three left relative to the
  stored test. Holding the test fixed gives seven gains and eight losses.
- On raw at radius zero, ``[*:1]C`` to ``[*:1][H]`` on 3301372 moved from
  −13.014 to −13.957 (points-only likelihood p 0.0699 to 0.0404).
  ``[*:1]C`` to ``[*:1]C(F)(F)F`` on 3301370 moved from 40.385 to 53.775
  (0.234 to 0.0411). ``[*:1]c1ccccc1`` to ``[*:1]c1ccccc1Cl`` on 3301371
  rose from 8.545 to 54.231 but lost significance (0.000613 to 0.223).

For ``[*:1]Cl`` to ``[*:1][H]`` on 3301370 at radius zero, the points
−17.50, −11.61 and −5.67 give −11.593 with stored p 0.0769. Of 11 blocked
pairs, eight are same-side. The other three run from 7, 6 and 5 to below
3, giving upper limits −4, −3 and −2. The estimate is −11.889, a change
of −0.296, with fitted σ 4.568. The likelihood p goes from 0.0166 on
points alone to 0.000972. The change of test already crossed 0.05.

No interval test survived adjustment at 5% on either scale. Small samples
make the asymptotic p-values uncertain, and shared compounds and repeated
contexts make the comparisons dependent. These are exploratory movements.
They do not establish a new reliable transformation.

Censored measurements
---------------------

ChEMBL reports a result outside an assay's window as a threshold -- ``<3.0``,
``>150.0`` -- and :func:`~mmp_kg.utils.mmpdb_utils.drop_censored_measurements`
excludes those rows before the properties file is written, because ``<3.0`` is
not a measurement of 3.0. Nothing is imputed in their place, here or anywhere
else.

The loss that follows is **not** a random sample. A matched pair needs a value
for both compounds, and whether a pair survives depends on where its two
measurements fell -- the quantity the statistics are about. For human liver
microsome clearance (ChEMBL assay 3301370) low is the good outcome, so a
transformation pushing a compound below the floor produces a pair that
vanishes, and the same holds at the ceiling. This is selection on the outcome,
in both tails, and an affected rule's ``count``, ``avg``, ``std`` and
``p_value`` are therefore computed over a subset chosen partly by the outcome.
Not ``num_pairs``, which the export takes from ``rule_environment`` rather than
from the property's statistics row, and which therefore counts the rule
environment's pairs whatever was measured on them.

The **direction and size of that bias are not claimed here**, and the counts
cannot establish them. Truncation bounds the measurements, not the paired
differences: two results both reported as ``<3.0`` may differ by almost
nothing, while a pair running from 10 to 100 survives, and discarding pairs
whose difference was near zero can raise the mean magnitude of what remains.
Where both members are censored against the *same* bound the delta is not
knowable at all, so those rows give no direction; two bounds on opposite sides
are a different case, ``<3.0`` against ``>150.0`` being an increase of more
than 147 with the value still unknown. What a corrected ``p_value`` would have
been is likewise unknown from this report.

How much of this a build lost is now counted rather than left to be inferred.
``property_censoring.json``, written beside ``property_scaling.json``, holds
per property the measurements excluded by direction, the compounds whose only
result was censored, and the matched pairs made unusable against those still
usable; the build log says the same per assay. On the CHEMBL3301361 build, 732
of 11,649 measurements (6.3%) are censored, but 358 of 1,102 (32.5%) for assay
3301370 -- where 693 unordered pairs remain usable against 920 that censoring
alone made unusable, and 1,775 with a censored member. See
:mod:`mmp_kg.utils.censoring` for the two readings of "blocked", and why both
are reported.

The graph records the same loss where a query can act on it, in the two places
it falls. Every ``MMP_RULE_ENVIRONMENT`` relationship carries
``censored_pairs``, nought included, beside the ``count`` it cost -- the worked
example in the README reads ``count = 3, censored_pairs = 11``. And a
transformation that lost *every* candidate pair for a property, which therefore
has no statistics row and had no relationship at all, now gets one: same key,
``count = 0``, and **no statistics property whatsoever**, because none was
computed. So a query that means "a transformation we measured" must say
``r.count > 0``, and a GDS projection weighted on ``r.avg`` must as well. On
the CHEMBL3301361 build those are 45,792 relationships, 6.8% more than the
674,873 the statistics produce, in rule environments that 92.9% of the time
already carry a relationship for another property.

``censored_pairs`` counts ``pair`` rows, as ``count`` does, and counts only the
pairs censoring *alone* blocked. ``censored_pairs_decrease``,
``censored_pairs_increase`` and ``censored_pairs_no_direction`` partition it by
what the reported bounds entail -- 7.0 against ``<3.0`` fell, by more than 4.0
and by an unknown amount. That is an inequality, not an imputation: no value is
substituted for a censored measurement, and the counts say nothing about
magnitude. See :mod:`mmp_kg.utils.censored_edges`.

None of this corrects the bias; it counts the loss and bounds its direction.

One-sided differences
---------------------

For a pair in ascending public ID order, write the difference as B minus A.
``mmp_kg.utils.censored_edges.delta_bounds`` subtracts A's ceiling from B's
floor for a lower limit, or A's floor from B's ceiling for an upper limit.
An exact measurement supplies both sides. Two ceilings or two floors alone
supply neither difference, even if the limits differ.

``PROPERTY_DELTA_BOUND`` is a separate Compound relationship so a query for
``PROPERTY_DELTA`` still returns only points. Each edge has one finite
``bound``, with ``direction`` equal to ``upper`` (at most) or ``lower`` (at
least). The direction describes the inequality, not necessarily the sign.
The property name and document key distinguish builds and scales. No edge
means no usable bound, which can also reflect missing tests.

``property_scaling.apply_transform`` acts on each operand before subtraction.
Log10 drops non-positive limits. The percentage logit clips to 0.1–99.9%
before taking log10 odds, so distinct limits can coincide. Inclusive
bounds remain valid. No build-wide z score is exported for a bound.

On CHEMBL3301361, joining the 21,481 distinct unordered mmpdb pairs to
non-null activities gives the following raw counts. The last column counts
only pairs blocked entirely by censoring that yield no finite limit.

   =======  ======  ======  =============
   Assay    Points  Bounds  Uninformative
   =======  ======  ======  =============
   3301370     693     595            325
   3301371     422     210             77
   3301372     138      75             35
   3301376       4       1              0
   3301362     250       0              0
   3301375     179       0              0
   Total     1,686     881            437
   =======  ======  ======  =============

An upper limit of −4 follows from activity 14759981 (7.0) and activity
14758843 (below 3.0) in assay 3301370.

.. code-block:: cypher

   MATCH (a:Compound {public_id:'1689129'})-[r:PROPERTY_DELTA_BOUND {scale:'raw'}]->
         (b:Compound {public_id:'1689130'})
   RETURN a.public_id, r.property_name, r.direction, r.bound, b.public_id

Element identity
----------------

Nodes are keyed on globally stable values -- a compound's ``public_id`` (its
ChEMBL ``molregno``), a fragment's ``smiles``, an environment's ``smarts`` --
rather than on mmpdb's integer primary keys. Those keys are assigned per
database, so two independently built mmpdb files reuse ``1, 2, 3 ...`` for
different compounds, fragments and environments; keying the graph on them
would silently conflate unrelated entities when a second document is loaded.
Keying on stable values also means a compound or fragment that genuinely
appears in two documents is merged rather than duplicated.

What a load reports
-------------------

:func:`~mmp_kg.utils.neo4j_loader.load_frames` returns the number of rows **the
server merged** for each element, not the number it sent. Those differ whenever a
row's endpoints are not in the graph: the generated query MATCHes both endpoints
before the MERGE, so the row writes nothing. The loader used to count the whole
batch regardless, so a load that wrote nothing at all reported every row as
loaded.

Each query therefore unwinds its batch by index and ends with
``RETURN count(DISTINCT input_index)``, an aggregate returning one record per
batch that holds the number of input positions whose MATCH succeeded -- exact,
and needing no second query. Counting the bound
relationship would not be exact: ``MERGE`` binds an existing match as ``MATCH``
does, so two parallel relationships already in the graph make one input row come
back twice and can mask a missing endpoint in the same batch. A batch whose
count does not equal its length raises
:exc:`~mmp_kg.utils.neo4j_loader.RowsNotWritten`, naming the element, the
shortfall and the first row's key and type. The usual cause is an edge frame
naming a key its node frame does not hold, or the two disagreeing on that key's
type after a CSV round trip.

The refusal is not a rollback: each batch is its own auto-commit transaction, so
rows written before the short one stay written. Loading again after fixing the
frames is safe, the load being idempotent.

A normal run never trips this, because the export filters the rows that would:
roots and unused parents are dropped from the environment hierarchy before the
loader sees them.

Choosing documents to build from
================================

The schema now carries document provenance, the environment hierarchy, measured
values, scaffolds, per-pair deltas and censoring counts. What limits the graph
is the number of matched pairs that carry a measured value — on a
single-document build of ``CHEMBL3301361``, 22,495 usable deltas across fifteen
assays, of which one property holds 13,421 and the clearance endpoints between
138 and 693. ``tools/rank_candidate_documents.py`` ranks the documents of a
ChEMBL dump as candidates for adding to that build, and tests whether two
documents' assays may be pooled.

Aggregation is impossible through the ChEMBL REST API, and
``tools/build_test_fixture.py`` materialises one document at a time, so the
ranking needs the full SQLite dump (``tools/fetch_chembl_dump.sh``). The
*shape* of every query is exercised against ``tests/data/chembl_fixture.db``,
which holds one real document, and against synthetic databases in
``tests/test_document_ranking.py``.

.. code-block:: console

    python tools/rank_candidate_documents.py rank \
        --chembl-db /data/chembl/chembl_37.db -o ranking.csv

    python tools/rank_candidate_documents.py compare \
        --chembl-db /data/chembl/chembl_37.db -o comparability.csv \
        --document CHEMBL3301361 --document CHEMBL1234567

    python tools/rank_candidate_documents.py pairs \
        --chembl-db /data/chembl/chembl_37.db -o pair_yield.csv \
        --document CHEMBL1234567

``--chembl-db``, ``--assay-type`` and ``-o`` belong to each subcommand and are
written after it. ``-o`` may not name the database ``--chembl-db`` names, under
any spelling: writing a CSV report over the input would destroy it, so the
output is checked against the input's device and inode before the run begins.

Three stages, separate because their costs differ by orders of magnitude.
``rank`` is one grouped pass over ``docs``, ``assays`` and ``activities``.
``compare`` reads the measurements of a named document set and pairs up the
assays that measure the same quantity. ``pairs`` fragments and indexes a
document's compounds with mmpdb, and so costs minutes to hours per document.

The identifier column on ``docs`` is read from the database rather than
assumed. The published ChEMBL 37 schema documentation names it ``chembl_id``;
the fixture built from the REST API names it ``document_chembl_id``, after the
REST API's own field. ``source`` and ``assays.src_id`` exist only in the dump,
so the depositor columns are reported as empty against the fixture rather than
failing the query.

What the ranking reports
------------------------

======================= ====================================================
Column                  Criterion
======================= ====================================================
``compounds_per_assay`` Matched-pair analysis needs many compounds on *one*
                        protocol, so this is the mean number of distinct
                        compounds an assay in the document measures. 5,000
                        compounds across 15 assays beats 5,000 across 400.
``..._assay_ratio``     ``compounds_per_document_assay_ratio``: the
                        document's distinct compounds over its assay count.
                        Smaller than the column above whenever assays share
                        compounds, so it measures how much the panel overlaps
                        rather than how much each assay covers. Two assays
                        measuring the same 100 compounds give 100 and 50
                        respectively, and the 50 is not thin coverage.
``doc_type``            A deposited ``DATASET`` carries one depositor's
                        calibration; assays extracted from a publication
                        carry that paper's.
``property_types``      A coherent panel of endpoints rather than a single
                        measurement.
``censored``,           Bounded measurements, counted by the same definition
``censored_pct``        the build uses — see `Censored measurements`_, and
                        note that ``~`` and ``!=`` are excluded, being
                        inexact without being bounds.
``shared_compounds``    Compounds in common with the documents already
                        loaded. Needed to join two datasets at all, and the
                        only thing that makes pooling testable.
======================= ====================================================

The sixth criterion, **structural relatedness**, cannot be answered in SQL: a
document of 5,000 unrelated screening hits yields almost no matched pairs, and
a congeneric series of 500 yields a great many. The ``pairs`` stage measures it
instead of inferring it, fragmenting and indexing without properties so the
figure is the document's structural yield and does not depend on which assays
survived censoring. For ``CHEMBL3301361`` that is 265,152 pairs from 5,794
compounds, 4,211 of which fragmented — 45.8 pairs per compound, the number a
candidate has to be judged against.

Why another document adds no supervision to an existing property
----------------------------------------------------------------

An assay belongs to exactly one document, and
:mod:`mmp_kg.connectors.chembl_sql` builds each property column from
``assay_id``, ``standard_type``, ``standard_units`` and ``assay_organism``
together. A second document measuring intrinsic clearance in human liver
microsomes therefore produces a **second property column**, not more rows in
the existing one, even for compounds both documents measured.

That is the direct consequence of keeping calibrations separable, which is why
the column key is what it is — but it means a build of ten documents holds ten
columns of roughly the size of the one it started with, rather than one column
ten times larger. Three ways to respond, and the choice is not this tool's to
make:

(a) **Pool on** ``(standard_type, standard_units, assay_organism)``, dropping
    ``assay_id`` from the column key and keeping document provenance on each
    measurement. Maximum volume; mixes calibrations.
(b) **Keep per-assay columns** and treat each as a separate task. Nothing is
    mixed and every column stays honestly calibrated, but each task stays
    small.
(c) **Pool only where comparability is demonstrated.** The ``compare`` stage
    produces the evidence: for each pair of assays sharing ``standard_type``,
    units and organism, the compounds measured in **both**, their correlation,
    the mean of the per-compound difference and its spread. Pool where
    agreement holds, keep separate where it does not, and record which.

``compare`` emits a row for an assay pair with no shared compounds as well, and
those rows decide whether (c) is available at all. Where two assays share no
compounds there is nothing to test, and (c) can only keep them apart for want
of evidence, which is (b) by another name.

Two details decide whether that fraction is honest. The candidate columns are
enumerated from **every** measurement, before any exactness filter, so a column
whose values are all censored is still reported as a candidate that cannot be
tested; filtering first would delete exactly the pairs the table exists to
count. And the statistics themselves use only what the build would index --
``=``, NULL and empty, as `Censored measurements`_ describes -- so ``~`` and
``!=`` never reach a correlation. Nor do they raise the censoring rate: only a
bound increments its numerator, and ``~`` and ``!=`` appear in the denominator
alone, as measurements that were seen. They are therefore excluded twice over,
for two different reasons -- not a bound, so not censoring; not exact, so not a
measurement to compare. The two policies are deliberately different: one asks
what censoring costs, the other what the build's own measurements say.

A relation is stripped of whitespace before either question is asked, because
``split_censored_measurements`` strips before classifying. A value recorded as
``" = "`` is an exact measurement to the build, and a tool that read it as
anything else would report a different dataset from the one that gets indexed.
The SQL and the pandas path share one set of characters to strip, derived from
the Unicode tables rather than listed by hand: ``TRIM`` strips only what it is
given, so naming the ASCII controls alone left a relation padded with U+00A0
looking like neither an exact value nor a bound in SQL while pandas read it as
exact. Two paths with two policies is the defect, whatever either policy says.

The unit of comparison is the column the build would make, keyed on the assay
*and* the endpoint. An assay that records two ``standard_type`` values makes
two columns, and comparing it as one assay would average two different
quantities under whichever label came first.

What a build costs
==================

Loading more than one document needs **no new command line**. ``--doc-id`` is
already repeatable and :func:`~mmp_kg.create_graph.fetch_assay_data` already
takes a list of document ids, so five documents are five ``--doc-id`` flags:

.. code-block:: console

    $ create_graph --doc-id CHEMBL3301361 --doc-id CHEMBL3431459 \
        --doc-id CHEMBL5050861 --doc-id CHEMBL1151935 --doc-id CHEMBL4364343 \
        --assay-type A --assay-type P --assay-type B --assay-type F

What a larger build costs is not in the loader's report, and two of the figures
that decide whether it is possible at all are not reported anywhere: the store's
size on disk, and whether a GDS projection still fits in the configured heap.
``tools/measure_build_scale.py`` reads them from the server.

.. code-block:: console

    $ python tools/measure_build_scale.py graph --label five-documents -o graph.json
    $ python tools/measure_build_scale.py watch --seconds 1800 -o heap.json &
    $ python tools/measure_build_scale.py projection -o projection.json

Every count it reports is read **from Neo4j by Cypher**, never from the loader.
That is no longer because the loader cannot be trusted -- it counts the input
rows its query matched and raises
:class:`~mmp_kg.utils.neo4j_loader.RowsNotWritten` on a shortfall, so a missing
endpoint stops the load rather than passing unnoticed. The reason is that the
two count different things: several input rows can merge into one relationship,
so the rows written and the relationships standing in the graph differ
legitimately, and sizing a build needs the second.

Measured growth
---------------

Three builds on one machine -- Neo4j 5.26.0 Community with GDS 2.13.2, a 2.00
GiB heap and a 1.00 GiB page cache, each from a store recreated from scratch
rather than a graph emptied, because Neo4j does not return store space on
delete.

=================================== ========== =========== ============
Measurement                         1 doc, A+P 5 docs, A+P 5 docs, +B+F
=================================== ========== =========== ============
Documents                           1          5           5
Assays                              15         30          51
Activities offered                  11,649     14,401      18,510
Compounds offered                   5,794      6,808       7,060
Property columns                    39         80          142
Compound nodes                      4,190      5,001       5,294
Fragment nodes                      8,696      9,506       9,638
Nodes in all                        35,145     40,465      41,795
MMP_RULE_ENVIRONMENT, measured      674,873    992,470     1,576,011
MMP_RULE_ENVIRONMENT, ``count = 0`` 45,792     211,838     474,886
PROPERTY_DELTA                      53,599     87,945      156,014
MEASURED_PAIR                       264,432    343,170     392,448
Relationships in all                1,251,229  1,920,545   2,911,262
Highest ``Document`` degree         28,084     29,916      30,347
``mmpdb fragment``                  72 s       80 s        83 s
``mmpdb index``                     37 s       63 s        99 s
Export, deltas and censoring        32 s       49 s        69 s
Neo4j load                          257 s      531 s       1,370 s
Wall clock in all                   399 s      725 s       1,624 s
Peak RSS, the build process         2,123 MiB  3,063 MiB   4,620 MiB
Peak Neo4j heap, of 2.00 GiB        1,493 MiB  1,637 MiB   1,631 MiB
``.mmpdb`` on disk                  103 MiB    141 MiB     198 MiB
Neo4j store on disk                 1.83 GiB   3.08 GiB    5.62 GiB
GDS projection, memory              20 MiB     22 MiB      25 MiB
GDS projection, wall clock          2.6 s      3.2 s       6.0 s
=================================== ========== =========== ============

The store figure is the ``neo4j`` database alone. The ``system`` database's own
store is 1.2 MiB, but its **transaction logs are not small** and live under the
same directory, which is why ``store_size`` breaks both down per database. The
graph's own logs reached 3.32 GiB on the third build -- the same order as the
store, and not pruned while a load is running. **Budget for roughly twice the
store size.**

What grows, and what does not
-----------------------------

**The relationship count follows the property columns, not the compounds.**
Across these three builds the compound nodes grew 1.26 times while
``MMP_RULE_ENVIRONMENT`` grew 2.85 times, tracking the property columns, which
grew 3.64 times. A rule-environment statistic is one row per (rule environment,
property), so every column multiplies the whole transformation set again. This
is the term that decides how large a build can be, and it grows with the number
of *assays* loaded, not with the number of compounds.

**The censored relationships grow faster still** -- 45,792 to 474,886, 10.4
times. They too are per (rule environment, property), but what drives the extra
growth is which compounds a column *censored*, not which it never measured: a
compound the column never tested is in neither ``measured`` nor
``censored_only``, so :func:`~mmp_kg.utils.censored_edges.blocked_pairs`
excludes its pairs entirely. What that function counts is matched pairs in which
neither member is untested and at least one was bounded, the case of *both*
members bounded included.

The build's own censoring report gives the measured figures. Columns holding at
least one censored-only compound went 15, 41, 80 across the three builds; the
censored-only compounds in them 2,183, 4,167, 7,188; and the pair rows blocked
by censoring 52,356, 234,330, 552,564 -- a 10.6-fold rise that tracks the
10.4-fold rise in the relationships. The largest single contributors are columns
where the censored-only compounds *outnumber* the measured ones: a solubility
assay with 169 against 92 blocked 31,218 pair rows, and a rat half-life assay
with 178 against 90 blocked 28,206. Those are the observed counts, not a
formula: what a column costs depends on which of its compounds form matched
pairs at all, so it cannot be predicted from the two totals.

**The Neo4j load is the cost**, 84% of the third build's wall clock, and its
cost per relationship worsens as the store grows: 205 microseconds per
relationship on the first build, 276 on the second, 471 on the third.
``mmpdb fragment`` barely moves (72 to 83 seconds) because the compound count
barely moves; ``mmpdb index`` grows with the properties it indexes.

**Heap and the GDS projection are not the constraint.** Peak heap plateaued at
about 1.6 GiB of the 2.00 GiB configured, the load being batched, and the
projection of 1,576,011 relationships took 25 MiB and six seconds.

.. warning::

   ``gds.graph.project.cypher.estimate`` is not a usable feasibility check here.
   It does not run the queries: on the third build it predicted 307,634
   relationships where the projection built 1,576,011, a 5.1-fold undercount,
   and its memory estimate was 4,684 KiB against the 25 MiB the projection took.
   Project it and measure it.

**``Document`` degree is not a problem.** The highest went from 28,084 to 30,347
across the three builds. A document is attached to the compounds and fragments
it yielded, not to pairs or statistics, so its degree follows the compound
count; and spreading a build over more documents spreads the degree, the four
added documents sitting at 6,959 to 10,241.

Is ten documents feasible?
--------------------------

Yes on this machine, and the next doubling is not. Extrapolating the measured
near-linearity in property columns, ten documents of this kind at ``A``, ``P``,
``B`` and ``F`` come to roughly 280 columns, about four million
``MMP_RULE_ENVIRONMENT`` relationships, an hour or more of load, and some 12 GiB
of store with as much again in transaction logs. *That is an estimate from three
points, not a measurement.*

What would have to change beyond that is the **per-assay property key** itself.
Pooling measurements onto an endpoint key *alongside* the per-assay key, which
is what the graph needs for modelling, does not reduce the relationship count:
it adds a field, not a column. Cutting the count means computing the statistics
per endpoint **instead of** per assay, which is a different change and loses the
per-assay calibration that document provenance exists to preserve. Whole-ChEMBL
is a statement about property columns, not about compounds.

Predicting a property change
============================

The graph exists to be modelled over, and :mod:`mmp_kg.ml` is the layer that
makes modelling it honest. It answers one question -- does the graph structure
predict a property change better than methods that ignore it? -- and it answers
the easier half of that question first, because the easier half can make the
harder half pointless. If the mean delta of a transformation already predicts
an endpoint as well as anything could, there is no reason to train a network
for that endpoint.

Nothing in this package pools, tunes or selects. There is one configuration per
baseline, it is run once per split, and the figures below are the figures it
produced.

.. code-block:: console

    $ python tools/run_ml_baselines.py -o baselines.json \
        --mmpdb-sample 120 --fragdb mmpkg_work/fragments.fragdb

Four leaks, and what closes each
--------------------------------

**A random split over matched pairs leaks.** The two compounds of a matched
pair differ by one transformation, so a compound on both sides of a random
split hands the model the answer: it scores by recognising compounds, which is
not the question. :mod:`mmp_kg.ml.splits` offers no random splitter. Both
splitters assign every *compound* to exactly one fold, so a pair whose
compounds land in different folds belongs to neither and is dropped --
"no compound crosses the boundary" is then true by construction rather than by
audit, and the dropped pairs are reported as part of the result.

**The stored** ``z`` **scale is fitted over the whole build.** ``centre`` and
``spread`` are computed over every compound, evaluation rows included;
:func:`~mmp_kg.utils.property_scaling.scaling_report` says so in the note it
writes beside the properties file. :mod:`mmp_kg.ml.scaling` refits them on the
training split alone, and nothing in this package uses a stored ``z`` column as
a label. The leak is quiet -- it lifts every arm of a comparison together, so
nothing looks wrong and only the transferability of the figures is lost.

"Nothing uses it" is enforced rather than observed:
:func:`~mmp_kg.ml.export.assert_scale_is_safe_for_modelling` refuses any scale
outside :data:`~mmp_kg.ml.export.MODELLING_SCALES`, ``export_graph`` calls it,
and ``--scale`` takes those three choices and no others. Before that guard the
option was a free string, so ``--scale z`` read the standardised deltas and
handed them to every arm while the fold-local refit was recorded beside them as
though it had been applied. The size of it, on four values with ``ddof=1`` as
the build computes the spread: changing one *held-out* value from 3 to 300
moves the same training delta from 0.5855 to 0.006726, a factor of 87. A
caller that is measuring the stored scale rather than training on it passes
``allow_stored_standardised_scale=True`` and says so at the call site.

**Selecting a build selects its documents and its scales too.** ``Property``
nodes carry no ``document_key``, and neither does ``MEASURED_IN``, so a second
build in the same database could decide two things for the one being modelled:
which assays count as having a ``log`` column -- dropping a ``--property-scale
raw`` build's rows in favour of log rows it does not have, leaving that assay
with no labels at all -- and which document a compound belongs to, moving it
into a fold of its own so that every pair it is in crosses the boundary and
leaves the evaluation unremarked. With ``document_key`` given, the log decision
is read from that build's own ``HAS_PROPERTY`` rows and ``MEASURED_IN`` is
restricted to the documents the key names (the key is its documents' ChEMBL ids
joined with ``+``). On the five-document build the two derivations agree
exactly, 43 assays either way, so nothing in this report depends on the
change.

**A rule's statistics contain the labels being predicted.** This is the one
that would invalidate the experiment unaided. ``MMP_RULE_ENVIRONMENT.avg`` is
the mean of that rule environment's deltas for that property, computed over
every pair *including the ones held out*, so offering it as an input feature
hands a model a fraction of its own label -- at ``count = 3``, a third of it; at
``count = 1``, all of it. ``median``, ``std``, ``paired_t`` and ``p_value``
carry the same label in different clothes.

Two things close it. :func:`~mmp_kg.ml.export.export_graph` does not read the
statistics at all unless asked, and
:func:`~mmp_kg.ml.leakage.assert_no_stored_statistics` refuses any frame that
has acquired one; and
:func:`~mmp_kg.ml.leakage.training_rule_statistics` recomputes each rule
environment's mean and count from the training pairs alone, returning
**absence** rather than nought where a rule environment has no training pair.

That recomputation is itself checked, because a recomputation that is merely
self-consistent proves nothing.
:func:`~mmp_kg.ml.leakage.audit_against_stored` recomputes every statistic over
*all* pairs and compares it with mmpdb's own ``avg``::

    python tools/run_ml_baselines.py -o audit.json --audit-only

On the five-document build that reads 1,310,676 ``MMP_RULE_ENVIRONMENT``
relationships on the ``log`` and ``raw`` scales, of which 316,188 carry
``count = 0`` -- the censored relationships, which hold no statistic to compare.
The recomputation produces 581,523 rule-environment means from the deltas, and
every one of them matched a stored row with a statistic. **581,467 of the
581,523 (99.99%) agree to within 1e-9 relative.** All 56 that do not are rows
where mmpdb's ``count`` is larger than the number of distinct unordered pairs
-- the same pair recorded under more than one constant, which mmpdb weights
twice and the recomputation once -- and **none** disagree on a row where the
two counts match, which is the shape a wrong sign convention or a wrong join
would have. The audit reports those two kinds separately for that reason.

That agreement is what licenses the training-only figures; it is also the
control that makes the leakage test meaningful, since a guard which passes
because its query returned nothing has shown nothing.

**The labels are already a biased sample.** Censored measurements are dropped
before the properties file is written, and a transformation that works well is
what pushes a compound past an assay's limit, so the discarded pairs are
disproportionately the ones where the chemistry mattered most. A model trained
on what survives inherits that bias and its errors will be smallest where the
effect was smallest. This cannot be fixed here, nothing is imputed, and the
share is reported per endpoint instead -- see `The censored share`_.

Which scale the labels are on
-----------------------------

Not one of the three the graph stores. The ``log`` column is written only where
it would differ from ``raw``, so a property already on a log scale gets none:
``LogD7.4`` has ``raw`` and ``z`` columns and no ``log`` column at all. Asking
for ``log`` alone therefore returns 41,457 deltas rather than the 57,316 the
``raw`` scale holds, and the largest endpoint on this build is among what it
leaves out: 15,784 of those deltas are on properties with no ``log`` column at
all, 13,421 of them ``LogD7.4``'s. :data:`~mmp_kg.ml.export.MODELLING_SCALE`
takes the ``log`` column where one exists and the ``raw`` column where it does
not, giving one row per (pair, assay) on the scale the quantity belongs on:
57,241 deltas over 47 property columns and 34 endpoints. Errors are therefore
in log10 units for the quantities that have a log column, and in the property's
own units for the rest, which the ``scale`` column on the export records.

The two splits, and what each asks
----------------------------------

================ ============================================ ===================================
Split            Grouping                                     Question
================ ============================================ ===================================
``scaffold``     The largest scaffold constant a compound      Can it generalise to new
                 holds (``Constant``, ``HAS_CONSTANT``)        chemistry?
``document``     The ChEMBL document a compound was measured   Can it generalise to a new assay
                 in (``MEASURED_IN``)                          campaign?
================ ============================================ ===================================

Neither subsumes the other. The document split is leave **one campaign** out --
one fold per document rather than documents dealt into hashed folds, which on
five documents left two folds holding none -- and it is much the harder of the
two, for a structural reason worth stating plainly:

**A property column is an assay column, and an assay belongs to one ChEMBL
document.** A column's name is built from its ``assay_id``, so on a
leave-one-document-out split a held-out column has training rows only where
some of its compounds were measured in another document as well -- and a
baseline fitted per column can otherwise not answer a single held-out pair of
it. Pooling on ``endpoint_key`` is what lets such a fold be predicted, and then
only where another document measured the same endpoint: on this build **6 of
the 34 endpoints** can be answered at all under a document split, and **4 of
those 6 only when the assays are pooled**. That is the (b)/(d) question of
issue #19 arriving a stage earlier than expected, and it is why the tables
below carry each baseline twice -- once fitted per assay column and once per
endpoint.

The exception is worth measuring rather than waving at, because it is thinner
than it looks. Two of the 5,294 compounds were measured in two documents, which
is enough to leave two assay columns -- ``3431936_LogD_none_none`` and
``3431937_Permeability_nm_s-1_none__log``, both from CHEMBL3431459 -- with rows
on each side of the CHEMBL3301361/CHEMBL3431459 boundary. They are the only
reason the per-assay arms answer anything at all on this split, and of the
3,886 rows they answer, 3,884 are predicted from a *single* training pair. A
coverage figure that counts those rows without saying so would be reporting an
accident of two compounds as evidence that a per-assay baseline transfers
between campaigns.

The four baselines
------------------

Ordered by how much they know. The second is the one that matters.

``global_mean``
    (a) The mean training delta of the property column. The floor: anything
    that cannot beat it is broken rather than weak.

``fragment_pair_mean``
    (b) The mean delta of the pair's own rule environment, recomputed on the
    training pairs and chosen with mmpdb's radius back-off (the first cutoff of
    ``10, 5, 0`` is tried at every radius before the next, so ten pairs of
    evidence anywhere beat four at the finest radius). This is close to what
    mmpdb itself does, needs no model, and uses most of what the graph knows.

``descriptor_gbm``
    (c) A gradient-boosted regressor on RDKit descriptors of both compounds and
    their difference, one model per column, with nothing from the graph. It
    says what structure alone buys.

``mmpdb_predict``
    (d) mmpdb's own answer through its own command line, against a database
    indexed over the **training compounds only**. ``mmpdb index --properties``
    computes a rule environment's statistics over the pairs whose two compounds
    both have a value, so withholding the held-out compounds' *values* -- while
    leaving the compounds themselves in the fragdb, so that the same pairs
    exist -- gives a database whose statistics saw no held-out pair.

What the baselines score
------------------------

One run, seed 0, five folds per split, the ``log_or_raw`` scale, nothing tuned
and nothing repeated::

    python tools/run_ml_baselines.py -o baselines.json \
        --mmpdb-sample 120 --workers 4 --fragdb fragments.fragdb
    python tools/render_ml_table.py baselines.json --format rst --min-n 150

``mmpdb predict`` is capped at 120 test rows per endpoint and fold, so its
column is measured on a sample and carries its own ``n``; the other three are
measured on the whole held-out set. Every figure below was read from that one
run's JSON by ``tools/render_ml_table.py``, which is why the two are separate
scripts.

scaffold split, 16827 rows scored

=========================================== ==== ======== ============ ============= ============ ============= =========== ============ =========== ============= ==============
endpoint_key                                n    censored MAE (a) mean RMSE (a) mean MAE (b) rule RMSE (b) rule MAE (c) GBM RMSE (c) GBM n (d) mmpdb MAE (d) mmpdb RMSE (d) mmpdb
=========================================== ==== ======== ============ ============= ============ ============= =========== ============ =========== ============= ==============
logd7.4|(unknown)|(unknown)                 3868 0        0.8501       1.148         0.7926       1.113         0.6217      0.863        190         0.395         0.5721
ic50|nm|homo sapiens                        2581 0.05758  0.3895       0.5017        0.389        0.5072        0.417       0.5508       208         0.3777        0.503
solubility|nm|(unknown)                     1909 0.001504 0.7065       0.9627        0.6763       0.929         0.6073      0.8036       195         0.6106        0.8049
inhibition|%|mammarenavirus lassaense       1122 0        1.056        1.427         1.107        1.495         1.237       1.612        95          1.191         1.597
ic50|nm|rattus norvegicus                   854  0.0781   0.3796       0.4898        0.3812       0.4984        0.3797      0.485        150         0.4           0.5222
ic50|nm|mus musculus                        829  0.003027 0.2874       0.3748        0.2908       0.3763        0.3102      0.4084       163         0.2649        0.3274
ppb|%|homo sapiens                          819  0        0.497        0.6676        0.4811       0.6679        0.437       0.5823       218         0.3844        0.5584
permeability|nm s-1|(unknown)               598  0        0.2841       0.4049        0.2945       0.4286        0.3214      0.4548       110         0.3253        0.5461
solubility|ug.ml-1|(unknown)                548  0.1695   0.6064       0.7656        0.5994       0.7594        0.5743      0.7357       109         0.6028        0.7825
logd|(unknown)|(unknown)                    473  0.007285 0.6995       0.9838        0.6604       0.8968        0.5914      0.8481       86          0.7221        1.042
ec50|nm|mammarenavirus lassaense            307  0.05411  0.4291       0.5411        0.4602       0.5844        0.5434      0.7012       57          0.5071        0.6638
ec50|nm|mammarenavirus juninense            292  0.04848  0.3939       0.5025        0.4039       0.5074        0.4952      0.6202       44          0.403         0.4974
ec50|nm|mammarenavirus machupoense          277  0.06689  0.3544       0.4434        0.3915       0.4944        0.4149      0.5153       53          0.471         0.6174
permeability|10^-6 cm/s|(unknown)           268  0.1674   0.8797       1.102         0.8852       1.096         0.6091      0.7695       46          0.7118        0.8439
cl|ml.min-1.g-1|homo sapiens                228  0.1776   0.3241       0.4268        0.3467       0.4703        0.3423      0.443        47          0.4795        0.6545
permeability|10'-6 cm/s|(unknown)           224  0.052    0.3858       0.5393        0.4046       0.5571        0.4331      0.5573       68          0.4922        0.645
ec50|nm|homo sapiens                        223  0.005664 0.1723       0.2168        0.1842       0.2279        0.208       0.2654       100         0.2043        0.2533
ppb|%|rattus norvegicus                     186  0        0.4015       0.525         0.3968       0.5221        0.4153      0.5499       37          0.2194        0.2781
t1/2|hr|rattus norvegicus                   170  0.2386   0.3894       0.4762        0.4008       0.4826        0.4268      0.5241       26          0.403         0.471
cl|ul.min-1.(10^6cells)-1|rattus norvegicus 159  0.05325  0.3383       0.4447        0.3696       0.4817        0.3562      0.4537       40          0.4624        0.562
inhibition|%|homo sapiens                   154  0        8.203        16.96         8.539        17.12         9.406       18.18        52          8.192         14.8
=========================================== ==== ======== ============ ============= ============ ============= =========== ============ =========== ============= ==============

Read down the ``n`` column first. LogD7.4 holds 3,868 of the 16,827 scored rows
and ``pka_a2`` holds two, so no row of this table may be averaged into any
other, and there is no pooled figure anywhere in this package for that reason.
The table is cut at 150 rows; the thin endpoints are in the run's JSON.

On the whole held-out set the fragment-pair mean is *diluted*: a training rule
was found for 4,922 of the 16,827 rows, and on the other 11,905 the property
mean stood in for it. Its column therefore mixes two different predictions and
cannot be read against the property mean's. Scored on exactly the rows where a
rule existed, with every arm re-scored on those same rows:

scaffold split, rows with a per-assay training rule, 4922 rows scored

===================================== ==== ======== ============ ============= ===================== ====================== =========== ============ =========== ============= ==============
endpoint_key                          n    censored MAE (a) mean RMSE (a) mean MAE (b) rule, covered RMSE (b) rule, covered MAE (c) GBM RMSE (c) GBM n (d) mmpdb MAE (d) mmpdb RMSE (d) mmpdb
===================================== ==== ======== ============ ============= ===================== ====================== =========== ============ =========== ============= ==============
logd7.4|(unknown)|(unknown)           1236 0        0.5588       0.7608        0.3786                0.5715                 0.4146      0.5846       190         0.395         0.5721
ic50|nm|homo sapiens                  821  0.05758  0.374        0.4878        0.3724                0.5055                 0.376       0.517        208         0.3777        0.503
solubility|nm|(unknown)               610  0.001504 0.6688       0.8919        0.5741                0.772                  0.5552      0.7373       195         0.6106        0.8049
ppb|%|homo sapiens                    313  0        0.419        0.5438        0.3773                0.5445                 0.3934      0.5187       218         0.3844        0.5584
ic50|nm|rattus norvegicus             252  0.0781   0.3842       0.5022        0.3895                0.5299                 0.3469      0.4597       150         0.4           0.5222
ic50|nm|mus musculus                  229  0.003027 0.2713       0.357         0.2838                0.3627                 0.3106      0.4111       163         0.2649        0.3274
inhibition|%|mammarenavirus lassaense 192  0        1.112        1.492         1.409                 1.84                   1.157       1.572        95          1.191         1.597
permeability|nm s-1|(unknown)         154  0        0.2625       0.4243        0.3028                0.5066                 0.2694      0.4261       110         0.3253        0.5461
===================================== ==== ======== ============ ============= ===================== ====================== =========== ============ =========== ============= ==============

That is the question the graph is here to answer, and the answer is partial.
Where a transformation has been seen before, its mean beats the property mean
on LogD7.4 (0.379 against 0.559 MAE, n 1,236), on solubility in nM (0.574
against 0.669, n 610) and on human plasma-protein binding (0.377 against 0.419,
n 313). On the potency endpoints it does not: IC50 against human targets is a
wash, and on IC50 in rat, IC50 in mouse, Lassa inhibition and permeability the
property mean is better. Those IC50 columns pool several assays against
different targets under one endpoint key, which is reason enough on its own to
distrust a transformation mean over them.

The descriptor model is the control for "could structure alone have done
this?", and on LogD7.4 it could not: 0.415 against the rule mean's 0.379 on the
covered rows, and 0.622 against 0.793 over the whole set, where it has no
coverage problem at all.

``mmpdb predict`` is the external check on arm (b). Scored on the rows mmpdb
answered, with the others re-scored on the same rows:

scaffold split, rows 'mmpdb predict' answered, 2316 rows scored

===================================== === ======== ============ ============= ============ ============= =========== ============ ============= ==============
endpoint_key                          n   censored MAE (a) mean RMSE (a) mean MAE (b) rule RMSE (b) rule MAE (c) GBM RMSE (c) GBM MAE (d) mmpdb RMSE (d) mmpdb
===================================== === ======== ============ ============= ============ ============= =========== ============ ============= ==============
ppb|%|homo sapiens                    218 0        0.4404       0.5589        0.3909       0.5647        0.3946      0.5131       0.3844        0.5584
ic50|nm|homo sapiens                  208 0.05758  0.3899       0.5176        0.3922       0.5343        0.3888      0.5532       0.3777        0.503
solubility|nm|(unknown)               195 0.001504 0.6497       0.8602        0.6057       0.7986        0.59        0.7472       0.6106        0.8049
logd7.4|(unknown)|(unknown)           190 0        0.5758       0.7566        0.392        0.5738        0.3968      0.5577       0.395         0.5721
ic50|nm|mus musculus                  163 0.003027 0.2655       0.3462        0.2677       0.3259        0.3029      0.398        0.2649        0.3274
ic50|nm|rattus norvegicus             150 0.0781   0.3896       0.5283        0.4033       0.5482        0.3646      0.4863       0.4           0.5222
permeability|nm s-1|(unknown)         110 0        0.2942       0.4689        0.3289       0.5625        0.2934      0.4632       0.3253        0.5461
solubility|ug.ml-1|(unknown)          109 0.1695   0.6812       0.8579        0.5996       0.7837        0.6587      0.8278       0.6028        0.7825
ec50|nm|homo sapiens                  100 0.005664 0.1674       0.2145        0.2121       0.2558        0.1962      0.2569       0.2043        0.2533
ti|(unknown)|homo sapiens             97  0.005215 0.328        0.4022        0.3374       0.4228        0.3568      0.4749       0.3372        0.4292
inhibition|%|mammarenavirus lassaense 95  0        1.023        1.398         1.268        1.657         0.8828      1.261        1.191         1.597
===================================== === ======== ============ ============= ============ ============= =========== ============ ============= ==============

The recomputed rule mean and mmpdb's own answer track each other to within a
few thousandths on every endpoint (LogD7.4: 0.392 against 0.395), which is the
evidence that arm (b) is mmpdb's method rather than an approximation of it. Its
coverage is thinner than arm (b)'s because a database indexed over the training
compounds' *values* holds no rule for 5,752 of the 8,068 pairs it was asked
about.

Then the harder split. Leave one campaign out, and the per-assay arms answer
3,886 of 57,241 rows -- the accident of two compounds, described above. Pooled
on the endpoint they answer 21,891, over six endpoints rather than two:

document split, 57241 rows scored

=========================================== ===== ======== ================== ==================== ===================== ================== ==================== ===================== ================= =================== ==================== ========== ============ =============
endpoint_key                                n     censored n (a) mean, pooled MAE (a) mean, pooled RMSE (a) mean, pooled n (b) rule, pooled MAE (b) rule, pooled RMSE (b) rule, pooled n (c) GBM, pooled MAE (c) GBM, pooled RMSE (c) GBM, pooled n (a) mean MAE (a) mean RMSE (a) mean
=========================================== ===== ======== ================== ==================== ===================== ================== ==================== ===================== ================= =================== ==================== ========== ============ =============
logd7.4|(unknown)|(unknown)                 13421 0        0                                                             0                                                             0                                                          0
ic50|nm|homo sapiens                        9210  0.05613  9210               0.3981               0.518                 9210               0.4081               0.5317                9210              0.455               0.5817               0
solubility|nm|(unknown)                     6403  0.001425 6403               0.6989               0.934                 6403               0.6982               0.9315                6403              0.6478              0.8417               0
inhibition|%|mammarenavirus lassaense       3271  0        0                                                             0                                                             0                                                          0
ic50|nm|mus musculus                        3128  0.002154 0                                                             0                                                             0                                                          0
ic50|nm|rattus norvegicus                   2982  0.0776   0                                                             0                                                             0                                                          0
ppb|%|homo sapiens                          2433  0        0                                                             0                                                             0                                                          0
permeability|nm s-1|(unknown)               2133  0        2133               0.3099               0.4476                2133               0.3099               0.4476                2133              0.3099              0.4476               2133       0.3099       0.4476
solubility|ug.ml-1|(unknown)                1976  0.1602   1976               0.5702               0.7355                1976               0.5832               0.7511                1976              0.6159              0.7815               0
logd|(unknown)|(unknown)                    1753  0.007504 1753               1.726                1.931                 1753               1.726                1.931                 1753              1.726               1.931                1753       1.726        1.931
permeability|10^-6 cm/s|(unknown)           1211  0.1417   0                                                             0                                                             0                                                          0
ec50|nm|mammarenavirus lassaense            958   0.0479   0                                                             0                                                             0                                                          0
ec50|nm|mammarenavirus juninense            948   0.04414  0                                                             0                                                             0                                                          0
ec50|nm|mammarenavirus machupoense          857   0.06052  0                                                             0                                                             0                                                          0
t1/2|hr|rattus norvegicus                   783   0.2088   0                                                             0                                                             0                                                          0
ec50|nm|homo sapiens                        746   0.005212 0                                                             0                                                             0                                                          0
permeability|10'-6 cm/s|(unknown)           706   0.05066  0                                                             0                                                             0                                                          0
cl|ml.min-1.g-1|homo sapiens                693   0.1559   0                                                             0                                                             0                                                          0
ppb|%|rattus norvegicus                     489   0        0                                                             0                                                             0                                                          0
t1/2|hr|homo sapiens                        455   0        0                                                             0                                                             0                                                          0
ti|(unknown)|homo sapiens                   454   0.005327 0                                                             0                                                             0                                                          0
cl|ul.min-1.(10^6cells)-1|rattus norvegicus 422   0.04408  0                                                             0                                                             0                                                          0
inhibition|%|homo sapiens                   416   0        416                8.871                15.45                 416                9.247                15.8                  416               10.42               16.18                0
cc50|nm|chlorocebus sabaeus                 355   0.1856   0                                                             0                                                             0                                                          0
pka_b1|(unknown)|(unknown)                  250   0        0                                                             0                                                             0                                                          0
ic50|nm|(unknown)                           221   0.001499 0                                                             0                                                             0                                                          0
pka_a1|(unknown)|(unknown)                  179   0        0                                                             0                                                             0                                                          0
cl|ul.min-1.(10^6cells)-1|homo sapiens      138   0.03247  0                                                             0                                                             0                                                          0
ppb|%|canis lupus familiaris                122   0        0                                                             0                                                             0                                                          0
ppb|%|mus musculus                          60    0        0                                                             0                                                             0                                                          0
pka_b2|(unknown)|(unknown)                  32    0        0                                                             0                                                             0                                                          0
ppb|%|cavia porcellus                       31    0        0                                                             0                                                             0                                                          0
pka_a2|(unknown)|(unknown)                  4     0        0                                                             0                                                             0                                                          0
kd|nm|homo sapiens                          1     0        0                                                             0                                                             0                                                          0
=========================================== ===== ======== ================== ==================== ===================== ================== ==================== ===================== ================= =================== ==================== ========== ============ =============

The two rows with an ``n (a) mean`` of their own are the per-assay accident;
the other four are the endpoints that only pooling reaches. On every one of
them **no arm that uses the graph beats the pooled property mean**: IC50 0.398
against the pooled rule mean's 0.408, solubility in nM a wash at 0.699 against
0.698, solubility in ug/ml 0.570 against 0.583, inhibition 8.87 against 9.25.
The descriptor model takes solubility in nM (0.648) and loses the rest.
Restricted to the 2,632 rows where a pooled training rule exists, the rule mean
is worse still:

document split, rows with a training rule when the assays are pooled, 2632 rows scored

============================ ==== ======== ==================== ===================== ============================= ============================== =================== ====================
endpoint_key                 n    censored MAE (a) mean, pooled RMSE (a) mean, pooled MAE (b) rule, pooled, covered RMSE (b) rule, pooled, covered MAE (c) GBM, pooled RMSE (c) GBM, pooled
============================ ==== ======== ==================== ===================== ============================= ============================== =================== ====================
ic50|nm|homo sapiens         1419 0.05613  0.3903               0.5093                0.4548                        0.5941                         0.4225              0.5441
solubility|nm|(unknown)      1017 0.001425 0.5976               0.7836                0.5931                        0.7647                         0.5521              0.7105
solubility|ug.ml-1|(unknown) 176  0.1602   0.5726               0.7429                0.718                         0.9006                         0.604               0.7845
inhibition|%|homo sapiens    20   0        18.82                27.6                  26.63                         31.43                          23.04               28.96
============================ ==== ======== ==================== ===================== ============================= ============================== =================== ====================

So the honest summary of this split is that on a campaign the model has not
seen, the graph's transformation statistics add nothing, and pooling the assays
onto a shared endpoint is what makes a prediction possible at all. That is the
baseline a graph network has to beat, and it is a low bar standing on very few
rows.

The censored share
------------------

``MMP_RULE_ENVIRONMENT.censored_pairs`` counts the pairs a rule environment lost
to a detection limit. Those pairs are not in the labels at all, so the share is
not a correction to anything; it is the size of the bias the labels carry.
Summed in mmpdb ``pair`` rows over the **radius-0** rule environments the
training pairs occupy, because every pair has an environment at each radius it
was indexed at and summing over all six would multiply both counts by about six
while leaving the ratio looking unchanged.

Which rule environments a training pair occupies is a join, and the two sides
run in different directions: ``MEASURED_PAIR`` keeps mmpdb's direction and
``PROPERTY_DELTA`` the string ordering of the two ids, and on this build 50.1%
of the 391,954 pair-rule rows disagree with that ordering. The ids are put in
the same order before they are matched. Matching them as stored loses about
half the training pairs' rule environments and still labels the result
``training rules``, which moved the share on 19 of the 34 endpoints -- for
permeability in 10^-6 cm/s, from 0.202 to 0.142. No error metric is affected:
the censored share is reported beside the metrics and is not an input to any of
them.

The share is computed **fold by fold**, from each fold's own training pairs,
and the folds' counts are then summed -- which makes the reported figure the
mean of the folds' shares weighted by each fold's evidence, and is why the
``scope`` column reads ``training rules, pooled over folds``. A
cross-validated run has no single training set, and passing every delta
instead gives the whole build's figure, including the rule environments only
the held-out pairs reach: a number that is right for no fold, under a label
that says otherwise. A rule environment two folds both train on is counted
twice, which is what weighting by evidence means and is why this is a share
and not a population.

An endpoint no arm could answer stays in the table as a row of blanks beside
its row count, rather than disappearing: ``kd|nm|homo sapiens`` holds a single
held-out pair on each split, and no arm answers it. A table that drops such an
endpoint reports a coverage failure as an absence, which is the one reading it
must not have.

A fold whose training pairs reach no rule environment at radius 0 reports
**nothing** rather than the build's figure: the join is applied even when it
matches no key, so an endpoint no fold could speak for carries no row instead
of a number borrowed from the whole build and labelled as the training rules.
The scope a fold reports is carried through the pooling rather than overwritten,
so a build-wide fallback stays visible as one.

A null ``censored_pairs`` is not nought.
:func:`mmp_kg.utils.censored_edges.clear_counts` gives the column three
readings deliberately -- nought is *counted, nothing blocked*, a positive
number is *counted*, and null is *not counted by the build that wrote these
statistics* -- so summing a null as nought asserts that nothing was blocked,
which is the imputation this whole section exists to avoid, in the one column
meant to warn the reader. The share is therefore computed over the counted
rows only; an endpoint with no counted row at all reports an unknown share
rather than a clean one, and ``censoring_coverage`` says what fraction of each
endpoint's rule environments carried a count, so a figure drawn from part of
an endpoint cannot pass for the whole of it.

Training a model on the graph
=============================

The baselines above are the bar; :mod:`mmp_kg.ml.gnn` is the attempt to clear
it. A pair's representation is assembled from the graph and from nothing else
-- the two fragments of every rule environment the pair belongs to, in the
label's direction, the environment SMARTS of each, the constants its two
compounds share, and a task embedding -- after two rounds of message passing
over the fragment-environment-constant graph that
:func:`mmp_kg.ml.features.message_passing_edges` builds from the fold's
**training pairs only**.

The decomposition is what makes the attempt possible at all. The five-document
build holds 50,266 distinct transformations against 9,638 distinct fragments
and 17,828 distinct environment SMARTS, so a model embedding whole rule keys
could only answer where the fragment-pair mean already answers. Embedding the
parts is the one way a transformation seen nowhere in training can be placed,
and placing those is the only thing a graph model could add.

.. code-block:: console

    $ python tools/run_ml_experiment.py --seed 0 --folds 5 -o experiment.json

Three arms, and what separates them
-----------------------------------

================================ ================== ===================================
arm                              target scope       task the head is conditioned on
================================ ================== ===================================
``gnn (assay)``                  ``property_name``  the assay
``gnn (endpoint + assay)``       ``endpoint_key``   the endpoint, with the assay beside
``gnn (endpoint)``               ``endpoint_key``   the endpoint alone
================================ ================== ===================================

Identical folds, identical hyperparameters, one seed. The first against the
third is the whole cost or benefit of pooling the assays of an endpoint; the
second against the third is the whole value of knowing which assay a row came
from. One caveat belongs with the first comparison: all three arms share a
trunk, so ``gnn (assay)`` is a per-assay *task*, not a per-assay *model*, where
the fragment-pair mean's per-assay arm is a genuinely separate statistic per
assay.

Fitted on the rows the baselines are fitted on
----------------------------------------------

Early stopping is a hyperparameter, so the slice it is chosen on must not be
the held-out set. It is fold ``(f + 1) % n`` of the training rows -- and it has
to be cut the way the outer split cuts, both compounds in the fold or neither.
Selecting instead by the fold a row is *held out* in looks equivalent and is
not: a row whose two compounds sit in two different folds is held out in
neither, so it stays in the inner training rows while one of its compounds
appears in the validation slice.

On fold 0 of the scaffold split the model reached an inner-validation MSE of
**0.4026** against a slice cut the first way and **1.0518** against the same
fold cut properly. Cutting it the wrong way more than halved the error on it,
and no test row was involved in either, which is why nothing but a test of the
compound guarantee itself would have shown it.

Cutting it properly costs the inner boundary's own crossing pairs: on fold 0 of
the scaffold split the inner training rows are 22,117 of the fold's 35,811, a
third of them gone. A model fitted on what is left, against baselines fitted on
all 35,811, would lose the comparison partly for that reason -- so
:func:`mmp_kg.ml.gnn.train_arm` fits twice. The first fit chooses the number of
epochs on the inner slice. The second refits from scratch on **every** outer
training row for exactly that many epochs, rebuilding the target scales, the
vocabularies and the message-passing edges from those rows, and it is the
second that predicts. The difference is not cosmetic: before the refit no arm
beat the fragment-pair mean on any endpoint where that mean beats the global
mean, and after it three do.

Two values that saw another fold's test rows
--------------------------------------------

Per fold the selection is clean. A fold's epoch count is chosen on the slice
cut from *its* training rows, which is another fold's test set, never its own,
so no row is predicted by a model whose own selection saw it.

Two values are not per fold. The batch size and the learning rate were chosen
once, on fold 0's inner validation slice -- which is fold 1's test rows, 2,687
of the scaffold split's 16,827 scored rows, as the run's own log shows under
fold 0's ``validation_rows`` and fold 1's test count. Those two values were then
used for every fold, fold 1 included, so for 2,687 rows they were informed by
the rows they went on to predict.

The honest fix is to select them inside each outer training set, which costs a
run per configuration per fold. What is reported instead is that the probe
ranked nothing -- six configurations all bottoming out at epoch 1 between
1.0372 and 1.0518 -- and a sensitivity run of the whole scaffold split at the
other end of the probe's range:

.. code-block:: console

    $ python tools/run_ml_experiment.py --seed 0 --folds 5 --split scaffold \
        --batch-size 4096 --learning-rate 6e-3 -o sensitivity.json

That configuration was run twice, 649.3 s and 722.7 s over the same five folds,
and the pair is more informative than either. Both reach the same conclusion as
the defaults on the large endpoints, and both differ from the defaults in the
same small way: a graph arm has the lower MAE on 22 and 21 of the 33 endpoints,
and among the 17 eligible endpoints an interval is clear **for** an arm on two
(251 rows) in the first run and one (23 rows) in the second, where the reported
configuration has none. But the two runs do not agree on *which*: only
``ppb|%|mus musculus``, 23 rows in 21 components, is clear for an arm in both.
Nor do they agree on the other direction -- three endpoints clear against,
holding 6,596 rows, in the first; six, holding 7,727, in the second.

That disagreement is the run-to-run variation of the section above, arriving in
the counts rather than the decimals. It lands on the small endpoints, where a
difference of a few hundredths is both the whole signal and within the noise
between runs. Read the alternative configuration as saying that the picture is
not quite as flat as the defaults make it look, that the one candidate win
worth a second look holds 23 rows, and that no count of clear intervals on
small endpoints should be trusted from a single run.

Note also the direction of the bias. Anything these two values gained from
seeing fold 1's rows can only flatter the model, and the model still loses, so
the exposure cannot have manufactured the conclusion on this page -- but it
could have hidden a slightly worse one, which is why the figure, the
sensitivity run and the cost of the real fix are recorded rather than argued
away.

What the arms are allowed to know
---------------------------------

**A vocabulary fitted over every pair is not a leak of a label, and is still
wrong.** It gives each held-out fragment, SMARTS and constant an embedding row
trained from the other unseen rows' gradient, and it converts the honest answer
the fragment-pair mean gives as a gap into a prediction. Every vocabulary here
is fitted through the training pairs, with index nought reserved for everything
else, and what falls in that slot is reported per fold:

============================= ============== ==============
share of held-out rows'       scaffold split document split
============================= ============== ==============
fragments unseen in training  31.2%          46.9%
environment SMARTS unseen     10.7%          44.4%
constants unseen              37.3%          **100%**
assays unseen                 0.0%           **94.0%**
endpoints unseen              0.0%           59.0%
============================= ============== ==============

**A message-passing graph over every pair is the same mistake in the
neighbourhood.** It lets a held-out pair's own existence shape the
representation used to predict it. The edges come from the training rows, so a
held-out token reaches the model only as the unseen slot.

**And the unseen slot contributes nothing, because nothing trains it.** No
training row carries index nought -- every training token sits above it, and
the message-passing edges hold only those indices -- so the row takes no
gradient from any label. Left at ``nn.Embedding``'s initialisation it would be
a random vector as long as a trained one, pointing in an arbitrary direction,
contributed identically by every held-out token that fell in it: on the
document split, by every constant. It starts at nought instead, as the head's
``missing_radius`` and ``missing_constant`` vectors do, so an unknown token
contributes nothing, which is what is known about it. Training the slot itself,
by masking a share of training tokens into it, would be a different experiment
with a rate to choose.

The last row of that table is why the document split cannot answer the question
the assay covariate was built for. With 94% of held-out assays unseen, the
covariate is one constant on almost every row there, so any difference between
``gnn (endpoint + assay)`` and ``gnn (endpoint)`` on that split is a difference
of architecture -- one more embedding table, one wider head -- and not evidence
about campaign identity. On the scaffold split, where no held-out assay is
unseen, the comparison means what it says.

What the three arms did
-----------------------

scaffold split, 16827 rows scored

===================================== ==== ======== ============ ============= ============ ============= ====================== ======================= =========================== ============================ =================== ====================
endpoint_key                          n    censored MAE (a) mean RMSE (a) mean MAE (b) rule RMSE (b) rule MAE (e) gnn, per assay RMSE (e) gnn, per assay MAE (f) gnn, pooled + assay RMSE (f) gnn, pooled + assay MAE (g) gnn, pooled RMSE (g) gnn, pooled
===================================== ==== ======== ============ ============= ============ ============= ====================== ======================= =========================== ============================ =================== ====================
logd7.4|(unknown)|(unknown)           3868 0        0.8501       1.148         0.7926       1.113         0.8515                 1.146                   0.8569                      1.151                        0.85                1.14
ic50|nm|homo sapiens                  2581 0.05758  0.3895       0.5017        0.389        0.5072        0.4087                 0.5253                  0.4001                      0.5116                       0.3938              0.507
solubility|nm|(unknown)               1909 0.001504 0.7065       0.9627        0.6763       0.929         0.7031                 0.945                   0.6986                      0.9464                       0.7021              0.9492
inhibition|%|mammarenavirus lassaense 1122 0        1.056        1.427         1.107        1.495         1.099                  1.409                   1.151                       1.46                         1.177               1.486
ic50|nm|rattus norvegicus             854  0.0781   0.3796       0.4898        0.3812       0.4984        0.3947                 0.4983                  0.4063                      0.5168                       0.414               0.5247
ic50|nm|mus musculus                  829  0.003027 0.2874       0.3748        0.2908       0.3763        0.3094                 0.3994                  0.3019                      0.3883                       0.2993              0.389
ppb|%|homo sapiens                    819  0        0.497        0.6676        0.4811       0.6679        0.5024                 0.6629                  0.4985                      0.6592                       0.4926              0.6508
===================================== ==== ======== ============ ============= ============ ============= ====================== ======================= =========================== ============================ =================== ====================

On the document split the per-assay arms answer almost nothing -- every property
column belongs to one document, so a held-out document's assays have no
training rows, and the arm declines 57,239 of the split's 57,241 rows for want
of a scale to answer on, leaving two. It still trains: on four of the five folds
it ran to the 60-epoch ceiling and drove its training MSE to 0.044, which is
most of an hour of the run spent learning something it could then answer two
rows with.

document split, 57241 rows scored

===================================== ===== ======== ================== ==================== ===================== ================== ==================== ===================== ========================= =========================== ============================ ================= =================== ====================
endpoint_key                          n     censored n (a) mean, pooled MAE (a) mean, pooled RMSE (a) mean, pooled n (b) rule, pooled MAE (b) rule, pooled RMSE (b) rule, pooled n (f) gnn, pooled + assay MAE (f) gnn, pooled + assay RMSE (f) gnn, pooled + assay n (g) gnn, pooled MAE (g) gnn, pooled RMSE (g) gnn, pooled
===================================== ===== ======== ================== ==================== ===================== ================== ==================== ===================== ========================= =========================== ============================ ================= =================== ====================
logd7.4|(unknown)|(unknown)           13421 0        0                                                             0                                                             0                                                                                  0
ic50|nm|homo sapiens                  9210  0.05613  9210               0.3981               0.518                 9210               0.4081               0.5317                9210                      0.4199                      0.5402                       9210              0.4297              0.5516
solubility|nm|(unknown)               6403  0.001425 6403               0.6989               0.934                 6403               0.6982               0.9315                6403                      0.7075                      0.9393                       6403              0.7066              0.942
inhibition|%|mammarenavirus lassaense 3271  0        0                                                             0                                                             0                                                                                  0
ic50|nm|mus musculus                  3128  0.002154 0                                                             0                                                             0                                                                                  0
ic50|nm|rattus norvegicus             2982  0.0776   0                                                             0                                                             0                                                                                  0
ppb|%|homo sapiens                    2433  0        0                                                             0                                                             0                                                                                  0
permeability|nm s-1|(unknown)         2133  0        2133               0.3099               0.4476                2133               0.3099               0.4476                1                         0.0677                      0.0677                       1                 0.0202              0.0202
===================================== ===== ======== ================== ==================== ===================== ================== ==================== ===================== ========================= =========================== ============================ ================= =================== ====================

No pooled endpoint agrees on a curated target
----------------------------------------------

The pooled arms treat an endpoint as one task. On the build these runs used --
``CHEMBL3301361``, ``CHEMBL3431459``, ``CHEMBL5050861``, ``CHEMBL1151935`` and
``CHEMBL4364343``, assay types ``A``, ``P``, ``B`` and ``F`` -- nine endpoints
are measured by more than one assay, and **none of the nine pools assays that
agree on a curated molecular target**:

===================================== ====== ======= ================ =============================
endpoint                              assays targets ``target_type``  what the agreement rests on
===================================== ====== ======= ================ =============================
``ic50|nm|homo sapiens``              6      6       mixed            nothing: six different values
``inhibition|%|homo sapiens``         3      2       mixed            nothing: two different values
``ic50|nm|rattus norvegicus``         2      2       SINGLE PROTEIN   nothing: two different values
``solubility|nm|(unknown)``           3      1       NO TARGET        a placeholder
``solubility|ug.ml-1|(unknown)``      2      1       NO TARGET        a placeholder
``t1/2|hr|homo sapiens``              2      1       ADMET            a placeholder
``t1/2|hr|rattus norvegicus``         2      1       ADMET            a placeholder
``ec50|nm|mammarenavirus juninense``  2      1       UNCHECKED        an uncurated target
``ec50|nm|mammarenavirus lassaense``  2      1       UNCHECKED        an uncurated target
===================================== ====== ======= ================ =============================

Three disagree outright. The other six share one value, but that value is
``ADMET``, ``No relevant target`` or ``Unchecked`` -- ChEMBL recording that the
assay has no molecular target or that none has been curated. For solubility and
half-life that is correct and expected, and pooling them is defensible on other
grounds; what it is not is evidence that two assays measure the same thing.
A shared placeholder is not biological agreement.

**So a comparison restricted to endpoints whose assays agree on a real target
has no rows in this build.** Answering whether pooling helps needs documents
chosen so that two assays under one endpoint name the same curated protein,
which is a dataset-selection question rather than a modelling one.

Why absence from ``endpoints_with_several_targets`` is not the filter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~mmp_kg.utils.endpoints.endpoint_targets` reports the targets an
endpoint's assays *name*, and drops the unknown sentinel in doing so, which is
right for that question and wrong as a test of agreement. Its output does not
collapse the cases -- four of them give three different lists, and only the
middle two coincide. What they share is **membership**: none is named by
``endpoints_with_several_targets``, because none has more than one named
target.

========================================= ========================== ============================== ===============
columns                                   ``endpoint_targets()``     what it means                  in the report?
========================================= ========================== ============================== ===============
two assays, both target unknown           ``[]``                     nothing is known               no
one target known, one unknown             ``['CHEMBL203']``          one target is unknown          no
two assays, same curated target           ``['CHEMBL203']``          genuine agreement              no
two assays, same placeholder              ``['CHEMBL2362975']``      ChEMBL disclaims a target      no
========================================= ========================== ============================== ===============

Only the third is agreement, and the field names none of the four, as it names
no endpoint measured by a single assay. A missing join says the target is
unknown here and nothing about whether ChEMBL has curated it: that is what
``target_type`` ``UNCHECKED`` records, and it is a value, not an absence. A selection for the comparison therefore starts from the endpoints
measured by more than one assay, requires every one of their columns to carry a
target, requires one distinct value across them, and then asks what
``target_type`` that value has. The last step needs the target's type, which the
graph does not carry: the figures in the table above come from
``target_dictionary`` in the build database, not from the graph.

Lower is not the same as better
-------------------------------

A table of mean errors says which arm had the lower figure, not whether the
difference is worth anything, and the endpoints where a graph arm has the lower
figure here are small. So each comparison is also made row by row, paired over
the rows both arms answered, with a bootstrap interval for the mean difference
in absolute error (``tools/compare_arms.py``, 10,000 resamples, seed 0):

.. code-block:: console

    $ python tools/compare_arms.py experiment.json --split scaffold \
        --against fragment_pair_mean

**The rows are not independent, and the resampling says so.** Every pair built
from one compound carries that compound's measurement error and that compound's
fragments into its own error, so the errors of the pairs around a well-measured
compound move together. The unit resampled is therefore a component of the
compound-sharing graph -- rows joined when they name a compound in common, and
whole components drawn with replacement -- not a row. The difference this makes
is not a technicality on this build: ``inhibition|%|mammarenavirus lassaense``
holds 1,122 rows in **9** components, and ``ic50|nm|homo sapiens`` holds 2,581
in 126. Resampling rows there would count 1,122 fresh observations where there
are 9, and narrow the interval accordingly -- the direction that turns noise
into a result.

A resample over a handful of components resolves nothing either, and with
components of very unequal size it can come out *narrower* than the row-level
interval, because whether the few large components were drawn is most of the
variation. So the component count is reported beside every comparison and the
endpoints below twenty components are set aside. On the scaffold split that
leaves 17 endpoints of the 33, holding 13,300 rows. Those counts are of
**paired** rows, not scored ones: the split scores 16,827 rows, which is every
held-out row (``tools/run_ml_experiment.py``, ``run_split``), and a comparison
drops the rows either arm declined. Against the fragment-pair mean the two
pooled arms pair on 16,826 of them and the per-assay arm on 16,824, so 13,300
of 16,826 is the figure for a pooled arm. An
endpoint of a single shared row gets a point estimate and no interval at all,
rather than the interval of width nought that resampling one unit produces.

Among those 17, with a positive figure meaning the graph arm's error minus the
fragment-pair mean's. The arm shown is the *best* of the three on that endpoint,
which is the generous reading; the last column asks the separate question of
whether **any** of the three is distinguishably worse:

=================================== ===== ========== ============== ==================== ==========
endpoint                            n     components best arm       its 95% interval     any worse
=================================== ===== ========== ============== ==================== ==========
``logd7.4|(unknown)|(unknown)``     3,868 755        endpoint       [+0.0293, +0.0903]   yes
``ic50|nm|homo sapiens``            2,581 126        endpoint       [-0.0076, +0.0219]   yes
``solubility|nm|(unknown)``         1,909 349        endpoint+assay [+0.0014, +0.0428]   yes
``ic50|nm|rattus norvegicus``         854 80         assay          [-0.0092, +0.0262]   yes
``ic50|nm|mus musculus``              829 30         endpoint       [-0.0091, +0.0510]   no
``ppb|%|homo sapiens``                819 261        endpoint       [-0.0161, +0.0376]   no
``permeability|nm s-1|(unknown)``     598 65         endpoint+assay [-0.0042, +0.0189]   yes
``solubility|ug.ml-1|(unknown)``      548 82         assay          [-0.0322, +0.0259]   yes
=================================== ===== ========== ============== ==================== ==========

**Not one of the 17 endpoints has an interval wholly below nought for any arm.**
Six of them have an interval wholly above nought for at least one arm, holding
10,358 rows between them -- the three largest endpoints of the split among them.
On two of those six, holding 5,777 rows, it is the *best* arm whose interval is
wholly above nought: ``logd7.4`` and ``solubility|nm``. On the other four the
claim is the weaker one, that at least one of the three arms is distinguishably
worse while the best is not distinguishable either way. Both counts are given
because they answer different questions, and the stronger-sounding one is the
weaker claim.

The document split says the same, from the three endpoints of twenty components
or more that a pooled arm answered: nothing clear for a pooled graph arm, and
``solubility|nm|(unknown)``'s 6,403 rows clear against it.

``--cluster rows --min-groups 1`` reproduces the row-level resampling over every
endpoint, which is what the comparison looked like before the dependence was
accounted for. Both flags are needed: with rows as the unit each endpoint has as
many "components" as rows, so the twenty-component floor alone would still
exclude the smallest endpoints and the two comparisons would differ in their
eligibility as well as in their resampling. Under it the same run reports six
endpoints clear for a graph arm (829 rows, one of them holding 2 rows) and
twelve clear against (13,818 rows). Twelve become six for two separate reasons,
worth keeping apart: **two** of them -- ``inhibition|%|homo sapiens`` at 154 rows
in 15 components, and the 1,122-row Lassa endpoint in 9 -- are set aside by the
component floor rather than re-measured, and **four** -- ``ic50|nm|mus
musculus``, ``logd|(unknown)|(unknown)``, ``pka_b1|(unknown)|(unknown)`` and
``ppb|%|homo sapiens`` -- keep their rows and lose the claim, their intervals
widening across nought. All six of the apparent wins go the same way. The
figures reported above are the clustered ones.

The answer
----------

**The graph does not beat the fragment-pair mean on a single endpoint where
the difference can be told from noise.** It has the lower figure on 22 of 33
endpoints, and on none of the 17 endpoints that carry enough independent
chemistry to bootstrap is that difference distinguishable from nought. Where
the difference *is* distinguishable it runs the other way: on six endpoints
holding 10,358 of the 16,826 rows a pooled arm pairs on (the split scores
16,827) at least one arm is
distinguishably worse, and on two of those, holding 5,777 rows, so is the best
arm.

**Pooling the assays of an endpoint is a wash.** ``gnn (endpoint)`` has the
lower MAE than ``gnn (assay)`` on 18 of 33 endpoints, 12,618 of the 16,824 rows
the two arms both answer -- and among the eligible endpoints the interval is
clear for pooling on one (``ppb|%|rattus norvegicus``, 186 rows) and against it
on four (2,159 rows), with ``ppb|%|homo sapiens``'s 819 rows marginal and on the
clear side in the other run. On the document split pooling is nonetheless the only reason a model arm
answers more than two rows.

**The assay covariate is worth little on the split where it can be read.** On
the scaffold split, where no held-out assay is unseen, ``gnn (endpoint +
assay)`` is lower than ``gnn (endpoint)`` on 19 of 33 endpoints, with the
interval clear for it on three (816 rows: two clearance endpoints and
``permeability|nm s-1``) and against it on one (186 rows). On the document
split it is clear for the covariate on ``ic50|nm|homo sapiens``'s 9,210 rows --
but 94% of held-out rows *across that split* have an unseen assay, so the
covariate is one constant on almost every row of it, and that difference is
more readily one of architecture, an embedding table and a wider head, than of
campaign identity. The share is reported for the split and not per endpoint,
so the rate on those 9,210 rows is not established here.

**Coverage is the document split's other answer.** A pooled arm answered 18,007
of the 57,241 scored rows against the pooled means' 21,891, and the per-assay
arm answered 2, because a model declines a row whose scope had no spread in
that fold's training rows. A nought spread is not a small spread, and returning
the training mean under a model's name would make the model look like a mean on
exactly the rows where it knows nothing.

The seed does not make the run reproducible
-------------------------------------------

The same commit, the same seed and the same folds, run twice, do not give the
same predictions. Measured: two runs of identical code at seed 0 agreed on every
baseline column to the bit and differed on all three model columns, on 16,826 of
the scaffold split's 16,827 rows, by a median of 0.005 and a maximum of 2.43 in
standardised units. Four threads reduce the scatter-mean in whatever order they
finish in, and floating-point addition is not associative, so the seed fixes the
draws and not the sums.

What that costs is precision in the last digits, not the answer. Across the 99
endpoint-and-arm figures of the scaffold table the two runs' MAE differs by a
median of 0.0010, a 90th percentile of 0.0048 and a maximum of 0.059 -- the
maximum being a two-row endpoint. On the three largest endpoints every arm moves
by less than 0.0015. Against the fragment-pair mean no conclusion moves at
all: both runs have a graph arm lower on 22 of 33 endpoints, both have none of
the 17 eligible endpoints clear for an arm, and both have the same six clear
against, holding the same 10,358 rows. Every one of those 17 verdicts is
identical between the runs, as are all 17 of the covariate comparison's.

One verdict of the 51 does move, and it is worth naming rather than averaging
away. In the **pooling** comparison ``ppb|%|homo sapiens`` -- 819 rows in 261
components -- reads clear for pooling in one run, at [-0.0220, -0.0002], and
not clear in the other, at [-0.0206, +0.0008]. Its interval ends within a
thousandth of nought either way, which is precisely the case this section says
not to trust from one run. So the count of endpoints favouring pooling is one
or two depending on the run; the body of this page gives the quoted run's one,
and the honest reading of both is that pooling clears nought on
``ppb|%|rattus norvegicus``'s 186 rows and is marginal on
``ppb|%|homo sapiens``'s 819.

So the MAE figures on this page are quoted to four decimal places because that
is what the tool prints, and the fourth is noise. Treat a difference of less
than about 0.005 on a large endpoint, or 0.05 on a small one, as a difference
between runs rather than between arms -- which is the same thing the intervals
say, by another route. Where a figure has to be reproduced exactly, the
predictions file carries its own digest in the run's summary, so at least the
file the figures came from is identifiable.

Is the model broken, or is the signal absent?
---------------------------------------------

A flat validation curve has two explanations and only one of them is a finding,
so both were checked.

The training loss moves. On the scaffold split the epoch-selecting fit falls
from 0.96-1.01 to 0.35-0.49 across its fifteen arm-folds, while the inner
validation it is measured against lands between 0.80 and 1.21 on slices whose
own variance is 0.79 to 1.14 -- the model fits the training rows and transfers
nothing. (The refit's own curve stops where the first fit stopped, one to a few
epochs in, so it ends between 0.60 and 1.00: it is fitted to the epoch count the
inner validation chose, not to convergence.)

And ``tests/test_ml_gnn.py::test_the_model_can_learn_a_signal_the_graph_does_carry``
fits a target the graph fully determines and requires the model to beat the
global mean by more than a factor of two on held-out rows. If that test fails,
the result on this page is a bug report and should be read as one.

What would change the answer is more documents rather than a larger model. Both
splits are starved in the same way: 37% of held-out constants unseen on the
scaffold split and every one of them unseen on the document split, against five
documents and 5,294 compounds. A model cannot place a transformation on a
scaffold it has never met, and no amount of capacity invents the measurement
that was never taken.


Configuration
=============

Settings come from the environment, or from a ``.env`` file in the working
directory. Every setting takes an ``MMPKG_`` prefix; see
:mod:`mmp_kg.settings` and ``.env.example`` in the repository root.

.. code-block:: ini

    MMPKG_CHEMBL_SQLITE_DB=/data/chembl/chembl_37.db
    MMPKG_NEO4J_URI=bolt://localhost:7687
    MMPKG_NEO4J_USER=neo4j
    MMPKG_NEO4J_PASSWORD=change-me

Contents
========

.. toctree::
   :maxdepth: 2

   Module Reference <api/modules>
   License <license>
   Authors <authors>
   Changelog <changelog>

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
