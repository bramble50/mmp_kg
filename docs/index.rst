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

Everything is written into a single graph, and every write is a ``MERGE``, so
loading more documents adds to the graph and re-running a document changes
nothing.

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

The target is therefore not in the key and is not claimed to be: the ChEMBL
query this is derived from does not fetch it. What is carried instead is
``assay_type`` on each ``Property``, so a query grouping columns by endpoint can
leave ``B`` and ``F`` out of the grouping in one clause:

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
Using a censored value properly means a Tobit or survival model over the
per-pair deltas ``PROPERTY_DELTA`` carries, which is separate, planned work.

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
