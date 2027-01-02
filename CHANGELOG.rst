=========
Changelog
=========

Unreleased
==========

Measured pair loading
---------------------

- Look up measured pairs through the rule environment index and create only
  missing pairs. Serial re-runs preserve provenance and relationship counts.

Streaming rule statistics
-------------------------

- Export measured rule relationships in batches and bound both agreement
  checks. Multi-batch exports use compressed temporary storage so CSV and
  Neo4j consume the same annotated rows.

One-sided differences
---------------------

- Added ``PROPERTY_DELTA_BOUND`` for raw and log differences constrained
  by censoring. CHEMBL3301361 yields 881 raw bounds across six assays with
  censoring. The exact-value policy and stored statistics are unchanged.

No pooled endpoint agrees on a curated target
----------------------------------------------

- Corrects two statements left stale by the target work -- the module docstring
  of ``mmp_kg.utils.endpoints`` and ``docs/index.rst`` both still said the
  ChEMBL query does not fetch the target, which it now does.
- Records, for the five-document build the experiment arms were run on, what
  the agreement under each of its nine multi-assay endpoints actually rests on.
  Three disagree outright. The other six share one value, but that value is
  ``ADMET``, ``No relevant target`` or ``Unchecked`` -- ChEMBL recording that
  the assay has no molecular target or that none has been curated. **None of
  the nine pools assays agreeing on a curated molecular target**, so a
  comparison restricted to endpoints that do has no rows in this build. That
  makes it a dataset-selection question, not a modelling one.
- **Absence from** ``endpoints_with_several_targets`` **is not that filter, and
  this says why.** :func:`~mmp_kg.utils.endpoints.endpoint_targets` reports the
  targets an endpoint's assays name and drops the unknown sentinel. Its output
  does not collapse the cases: two assays both with an unknown target, one
  known beside one unknown, two sharing a curated target and two sharing a
  placeholder give three different lists, and only the middle two coincide.
  What they share is that the report names none of them, because none has more
  than one named target -- as it names no endpoint measured by a single assay.
  Only one of the four is agreement. A missing join says the target is unknown
  and nothing about curation status, which is what ``target_type``
  ``UNCHECKED`` records. Distinguishing the cases needs ``target_type``, which
  the graph does not carry; the figures recorded here come from
  ``target_dictionary`` in the build database.

Interval regression for rule statistics
----------------------------------------

- Added ``tools/interval_statistics.py`` for analysis of exported pair
  deltas and bounds. It reports changes in location and magnitude, checks
  normality and compares significance with and without censored evidence.

A model over the graph, in three arms
-------------------------------------

- **New modules** ``mmp_kg.ml.features`` and ``mmp_kg.ml.gnn``, and
  ``tools/run_ml_experiment.py`` to run them. The model passes messages over
  the fragment-environment-constant graph and predicts a pair's delta from the
  rule environments it belongs to at each of the six radii, the constants its
  two compounds share, and a task embedding. ``gnn`` is **not** imported by
  ``mmp_kg.ml.__init__``: it imports PyTorch at module level, and CI installs
  the ``dev`` extra only.
- **Three arms, differing only in the task identity.** ``assay`` gives each
  assay its own task and standardises the target within it; ``endpoint_with_assay``
  pools the assays of one endpoint and supplies the assay as an input feature;
  ``endpoint`` pools them with no assay covariate. Identical folds, identical
  vocabularies, identical hyperparameters, one seed.
- **Every vocabulary is fitted on the training pairs alone**, with index nought
  reserved for the tokens training never saw, and the message-passing graph is
  built from the training rows only. Passing messages over the whole graph
  leaks no label but lets a held-out pair's own existence shape the
  representation used to predict it.
- **The six radii are six channels to the end.** Nothing averages radius 0 with
  radius 5; several environments at one radius are pooled within that radius.
- **The rule environment is read in the label's direction.** ``MEASURED_PAIR``
  is stored in mmpdb's direction and ``PROPERTY_DELTA`` in the canonical
  ordering, and the two disagree on about half the rows, so the two fragments
  are swapped where they do. Reading the stored direction raises nothing: it
  mirrors half the training signal.
- **The target is standardised on the training deltas of the fold**, per assay
  or per endpoint as the arm requires, and every reported error is multiplied
  back into the property's own units so that it sits beside mmpdb's answer. A
  scope whose training deltas have no spread is declined rather than guessed.
- **Early stopping is chosen on an inner validation slice cut the way the outer
  split cuts.** Selecting it by the fold a row is held out in leaves a row
  whose compounds sit in two different folds in the inner training rows while
  one of its compounds appears in the validation slice, so the model stops on
  rows sharing compounds with its training rows. The outer fold's own test rows
  are not involved, so nothing shows it but a test of the compound guarantee
  itself.
- ``batch_size`` and ``learning_rate`` were chosen on the inner validation of
  one training fold -- which is **another fold's test rows**, 2,687 of the
  scaffold split's 16,827 scored rows, and they were then used for every fold.
  Per fold the selection is clean: a fold's epoch count is chosen on another
  fold's rows, never its own, so no row is predicted by a model whose own
  selection saw it. Both probes are recorded on ``Hyperparameters``, including
  the first one's figures being worthless -- it predates the fix above -- and
  the second's six configurations all bottoming out at the first epoch; a
  sensitivity run at the other end of that range reaches the same conclusion.
- **Two fits per arm per fold.** The first chooses the number of epochs on the
  inner validation slice; the second refits from scratch on every outer
  training row for that many epochs, rebuilding the target scales, the
  vocabularies and the message-passing edges, and is the one that predicts.
  Without it the arms were fitted on the inner training rows -- a third fewer
  than the fold has, once the inner boundary's crossing pairs are gone -- while
  every baseline they are compared against was fitted on all of them.
- **The unseen slot starts at nought.** No training row carries it, so it takes
  no gradient from any label; left at its initialisation it is a random vector
  as long as a trained one, contributed identically by every held-out token
  that falls in it, which on the document split is every constant.
- **New** ``tools/compare_arms.py``: the paired difference in absolute error
  between two arms, row by row over the rows both answered, with a bootstrap
  interval. A table of mean errors says which figure is lower, not whether the
  rows can tell the two apart. The resampled unit is a component of the
  compound-sharing graph rather than a row, because pairs built from one
  compound carry its measurement error and its fragments into their own error:
  one endpoint's 1,122 rows are 9 such components. Endpoints below twenty
  components are set aside rather than shown with an interval that resolves
  nothing, a single independent observation gets no interval rather than one of
  width nought, and the resample matrix is generated in bounded batches (1.5 GiB
  in one allocation at the sizes reported here).
- **Each predictions file is bound to the run that wrote it, by digest.** The
  file is written before the summary that vouches for it, the summary carries
  its SHA-256, and the comparison verifies that digest before reading a row. A
  row count is far too weak a check: the default and sensitivity runs cover the
  same folds, so their files match row for row in length and differ only in the
  predictions.
- **The seed does not make the run reproducible, and the docs say by how much.**
  Two runs of identical code at seed 0 agree on every baseline column to the bit
  and differ on all three model columns, by a median of 0.005 in standardised
  units, because four threads reduce the scatter-mean in whatever order they
  finish in. Per-endpoint MAE moves by a median of 0.0010 and at most 0.059 (a
  two-row endpoint). Against the fragment-pair mean not one verdict moves, nor
  any of the covariate comparison's; one of the 51 does, and it is the marginal
  case -- ``ppb|%|homo sapiens`` reads clear for pooling at [-0.0220, -0.0002]
  in one run and not clear at [-0.0206, +0.0008] in the other, so the count of
  endpoints favouring pooling is one or two depending on the run. At the
  alternative hyperparameters the counts move further, on the small endpoints:
  two runs of that configuration report two and one endpoints clear for an arm
  and three and six clear against, agreeing on only one endpoint of 23 rows.
- **New** ``--batch-size`` and ``--learning-rate`` on the runner. The batch
  size and learning rate were chosen once on fold 0's inner validation slice,
  which is fold 1's test rows -- 2,687 of the scaffold split's 16,827 scored
  rows -- so a reader is entitled to see the conclusion under another
  configuration. Per fold the selection is clean: a fold's epoch count is
  chosen on another fold's rows and never its own.
- **An unknown token contributes nothing after the rounds, not only before.**
  Zeroing the embedding was not enough: index nought has no incident edge, so
  both of its pooled neighbourhoods are nought and the round's update sees an
  all-nought input, which a biased ``nn.Linear`` sends to ``relu(bias)``. That
  was one arbitrary vector shared by every unknown token and compounded each
  round -- on the document split, standing in for every held-out constant. The
  slot is masked back to nought after each round.
- **Coverage follows the endpoint column it was given.** It read
  ``pairs["endpoint_key"]`` whatever ``endpoint_column`` said, so a frame with
  a different endpoint column reported the share of a column the indices never
  came from, or raised where the default column was absent. Both shares now
  come from the indices already computed.
- **The result is negative, per endpoint, with the test-set size beside every
  figure.** No graph arm beats the fragment-pair mean on a single endpoint
  where the difference can be told from noise. A graph arm has the lower MAE on
  22 of 33 endpoints; of the 17 endpoints carrying twenty or more independent
  components, not one has an interval wholly favouring an arm, and six --
  holding 10,358 of the 16,826 rows a pooled arm pairs on (the split scores
  16,827 and the comparison drops the rows either arm declined), the three
  largest among them -- have one wholly against. Pooling the assays of an
  endpoint is a wash: clear for it on one endpoint (186 rows) and against it on
  four (2,159). The assay covariate is worth little where it can be read at all --
  clear for it on three small scaffold-split endpoints and against on one --
  and on the document split its one clear endpoint is more readily an
  architecture difference, since 94% of held-out rows across that split have an
  unseen assay; the share is reported per split, not per endpoint. A control test
  fits a target the graph fully determines, so the flat validation curve is a
  generalisation failure rather than a broken model.

A machine-learning layer, with its baselines
--------------------------------------------

- **New package** ``mmp_kg.ml``, and ``tools/run_ml_baselines.py`` to run it.
  Installed with the ``ml`` extra (``pip install -e '.[dev,ml]'``), which is
  deliberately not part of ``dev`` so that the main install and CI are
  unchanged. The export reads the graph by Cypher into frames, deterministically
  and with every count read from the server rather than from a loader report.
- **No random splitter, by design.** The two compounds of a matched pair differ
  by one transformation, so a random split over pairs puts a compound on both
  sides and lets a model score by recognising compounds.
  ``mmp_kg.ml.splits`` assigns every *compound* to exactly one fold -- by its
  largest constant scaffold, or by the ChEMBL document it was measured in -- so
  a pair whose compounds land in different folds is dropped rather than leaked,
  and the dropped count is reported with the result.
- **The rule-statistics leak is closed and tested.**
  ``MMP_RULE_ENVIRONMENT.avg`` is the mean of that rule environment's deltas
  for that property **including the held-out pairs**, so using it as an input
  feature while predicting a held-out delta hands the model a fraction of its
  own label -- all of it at ``count = 1``. The export carries no statistic
  computed from the deltas unless explicitly asked, a guard refuses any frame
  that has acquired one, and every statistic a model sees is recomputed from
  the training pairs. The recomputation is checked against mmpdb's own ``avg``
  over *all* pairs (``--audit-only``): 581,467 of the 581,523 comparable rule
  environments on the five-document build agree to within 1e-9 relative, all 56
  that do not are rows where mmpdb's ``count`` is larger than the number of
  distinct unordered pairs, and none disagree where the two counts match --
  which is the shape a wrong sign convention or a wrong join would have taken.
- **The stored** ``z`` **columns are never used as labels.** Their centre and
  spread are fitted over every compound in the build, evaluation rows included;
  ``mmp_kg.ml.scaling`` refits them on the training split alone.
- **Labels are read on the scale the quantity belongs on**, which is not one of
  the three stored. The ``log`` column is only written where it would differ
  from ``raw``, so ``LogD7.4`` has none at all and asking for ``log`` alone
  drops the largest endpoint on the build silently: 41,457 deltas come back
  rather than the 57,316 the ``raw`` scale holds, and 15,784 of those are on
  properties with no ``log`` column at all, 13,421 of them ``LogD7.4``'s.
  ``MODELLING_SCALE`` takes ``log`` where it exists and ``raw`` where it does
  not.
- **Four baselines**, each per endpoint on both splits, with MAE, RMSE, the
  test-set size and the censored share of that endpoint's training data: the
  global mean delta, the fragment-pair mean recomputed on training pairs with
  mmpdb's radius back-off, a gradient-boosted regressor on RDKit descriptors,
  and ``mmpdb predict`` through mmpdb's own command line against a database
  indexed over the training compounds only. Two further tables re-score every
  arm on the rows ``mmpdb predict`` answered and on the rows where a training
  rule existed, because an arm measured on a subset cannot otherwise be read
  against one measured on the whole held-out set. ``tools/render_ml_table.py``
  redraws any of them from the run's JSON, and the run writes every arm's
  prediction for every scored row beside it.
- **A property column is an assay column and an assay belongs to one ChEMBL
  document**, so under a leave-one-document-out split a held-out column has
  training rows only where some of its compounds were measured in another
  document too. Pooling on ``endpoint_key`` is what makes such a fold
  predictable, and only where another document measured the same endpoint: 6 of
  the 34 endpoints on the five-document build can be answered at all, 4 of them
  only when the assays are pooled. Each baseline is therefore reported twice,
  per assay column and per endpoint. On this build the exception is two
  compounds wide: two assay columns straddle the boundary and account for all
  3,886 rows the per-assay arms answer, 3,884 of them from a single training
  pair.
- **What the baselines score, from one run** (seed 0, five folds, nothing
  tuned, ``runs: 1``), reported per endpoint with its test-set size beside it
  and no pooled headline figure anywhere. On the scaffold split, scored on the
  4,922 rows where a training rule exists and with every arm re-scored on those
  same rows, the fragment-pair mean beats the property mean on LogD7.4 (0.379
  against 0.559 MAE), solubility in nM (0.574 against 0.669) and human
  plasma-protein binding (0.377 against 0.419), and loses on the potency
  endpoints. On the document split **no arm that uses the graph beats the
  pooled property mean on any endpoint**. Arm (b) and ``mmpdb predict`` agree
  to within a few thousandths on the rows mmpdb answered, which is the evidence
  that the recomputation is mmpdb's method rather than an approximation.
- **Censoring is reported, not corrected.** Censored measurements were dropped
  before the properties file was written and a transformation that works well
  is what pushes a compound past an assay's limit, so the discarded pairs are
  disproportionately the ones where the chemistry mattered most. Nothing here
  imputes them; the share is reported per endpoint from ``censored_pairs``,
  summed at radius 0 so each pair is counted once and matched to the training
  pairs on the ordered pair rather than as stored -- ``MEASURED_PAIR`` keeps
  mmpdb's direction and ``PROPERTY_DELTA`` the string ordering of the two ids,
  and half the pair-rule rows disagree with that ordering.
- **The stored** ``z`` **scale is refused at the modelling boundary.**
  ``export_graph`` and ``--scale`` accept only ``log_or_raw``, ``raw`` and
  ``log``; the stored ``__z`` columns were standardised over the whole build,
  so a delta on that scale is a function of the held-out values -- changing one
  held-out value from 3 to 300 moves the same training delta by a factor of 87.
  A caller measuring the stored scale rather than training on it says so
  explicitly.
- **The censored share is computed fold by fold** from each fold's own
  training pairs and pooled, rather than once from every delta in the build
  under the label ``training rules``; a null ``censored_pairs`` is reported as
  unknown rather than summed as nought, and ``censoring_coverage`` says how
  much of each endpoint the figure speaks for.
- **Each run gets its own scratch directory** and ``index_training_mmpdb``
  refuses an output path that already holds a file, so two runs cannot write
  one another's mmpdb training sets. Nonfinite values in the results JSON are
  written as ``null``, which strict readers accept and which is what an
  unanswered arm means.
- **A selected build brings its own documents and scales.** With
  ``document_key`` given, the ``log``-or-``raw`` decision is read from that
  build's ``HAS_PROPERTY`` rows rather than from ``Property`` nodes, which carry
  no document, and ``MEASURED_IN`` is restricted to the documents the key names;
  otherwise another build could empty a raw build's labels or move a compound
  into a fold of its own, dropping every pair it belongs to.
- **The export refuses to add two builds together.** ``PROPERTY_DELTA``,
  ``HAS_PROPERTY`` and ``MMP_RULE_ENVIRONMENT`` are merged on ``document_key``
  as well as their own identity, so a document indexed on its own and again
  inside a larger set is stored twice and reading both counts the same
  measurement twice. ``export_graph(document_key=...)`` chooses one, and with
  no selector a database holding more than one build is refused rather than
  silently summed.

The graph no longer stores mmpdb's paired_t placeholder
-------------------------------------------------------

- **``paired_t`` is now NULL where mmpdb wrote** ``100000000``, and ``p_value``
  with it. That placeholder is what ``compute_aggregate_values`` writes when
  ``std`` is nought and ``avg / std`` therefore has no value; it is not a
  measurement, and NULL is already what this graph means by one -- mmpdb writes
  NULL for all five spread statistics on a single-pair rule environment, and a
  ``count = 0`` relationship carries its statistics as nulls on the principle
  that a build which counted nothing can assert nothing. 2,323 relationships on
  the CHEMBL3301361 build, 13 of which also lose a ``p_value`` of 6.4e-09 that
  was computed from a t statistic the same placeholder replaced.
- **Why it mattered**: the placeholder was included in ``avg()`` and the other
  aggregations, which NULL is excluded from; it passed a threshold such as
  ``WHERE r.paired_t > 5``, which NULL fails; and it reached a model as a
  feature eight orders of magnitude from any real value. It was also unsigned,
  so 1,121 relationships whose ``avg`` is negative carried the largest positive
  t statistic in the table.
- **Nothing is lost.** ``count > 1 AND paired_t IS NULL`` selects exactly the
  relationships whose statistic was suppressed -- mmpdb writes a null
  ``paired_t`` only where ``count`` is 1, so nothing else can match it --
  while ``count > 1 AND std = 0``, the condition mmpdb branched on, gives the
  2,310 zero-spread rows and misses the 13 that were clipped. Counting the
  suppressions against the mmpdb file is
  ``WHERE paired_t = 100000000`` on ``rule_environment_statistics``. ``avg``
  still carries the size and the direction of the change -- which is what separates the rows whose t statistic
  is genuinely infinite from the 111 whose ``avg`` is nought too, where the
  quantity is an undefined ``0 / 0`` and the row is evidence of no change at
  all. The stored ``rule_environment_statistics`` table is untouched and the
  agreement check still reads it raw, so what mmpdb computed is still checked
  against the deltas in full.
- **This is the one place the export deliberately differs from mmpdb.** It is
  applied in ``get_fragment_fragment_edges`` alone, and asserted as a deviation
  rather than silently expected.
- **Rankings over any statistic need the column constrained.** Neo4j returns
  NULLs *first* in descending order, so ``ORDER BY r.paired_t DESC`` is led by
  the 632,762 relationships that carry no ``paired_t`` -- mostly the 93.4% with
  a single pair -- whatever is done about the placeholder. ``WHERE r.paired_t
  IS NOT NULL`` is needed either way; documented in ``docs/index.rst`` with the
  matching note on aggregations, which skip NULLs instead.

Testing the rule statistics against mmpdb's own definitions
-----------------------------------------------------------

- **Every statistic on** ``MMP_RULE_ENVIRONMENT`` **is now checked numerically.**
  ``paired_t`` and ``p_value`` are the two an analyst filters and ranks on and
  nothing checked either; ``std``, ``kurtosis``, ``skewness`` and the quartiles
  were likewise unchecked. ``mmp_kg.utils.rule_statistics`` recomputes all ten
  from mmpdb's definitions over the deltas the same database holds and reports
  any that disagree, in the pattern established for ``count`` and ``avg``:
  nothing is recomputed into the graph and a disagreement is a finding, not
  something reconciled. No statistic of the CHEMBL3301361 build disagrees, to
  within 1e-9 relative (largest difference 2e-09). Of its 674,873 statistics,
  674,535 were checked in every column; the other 338 carry at least one value
  the definitions do not determine at double precision, and the check reports
  those as unverified rather than as matching.
- **The definitions are pinned where they are read from**, so a later mmpdb
  computing a population standard deviation, a one-tailed p-value or a
  non-excess kurtosis fails a test instead of changing what a column means.
  ``std`` is the case worth naming: the population form differs by
  sqrt(n/(n-1)), which at ``count = 20`` is 2.6% -- small enough to read as
  rounding, large enough to move a t statistic across a threshold.
- **The** ``paired_t`` **ceiling carries no sign, and 1,121 relationships
  contradict their own** ``avg``. Where every pair moved by exactly the same
  amount mmpdb writes ``paired_t = 100000000`` and a NULL ``p_value``; the
  branch is taken before ``avg / std``, so the ceiling is positive whatever the
  direction. ``ORDER BY r.paired_t DESC`` therefore returns transformations
  that lowered the property in every measured pair ahead of every genuine
  measurement. 111 of the 2,323 at the ceiling have an ``avg`` of exactly
  nought, where ``avg / std`` is an undefined ``0 / 0`` rather than an infinite
  limit: the ceiling reports "every pair moved by exactly nothing" with the
  same number it uses for the strongest evidence in the table. Pinned as the
  documented behaviour it is; the stored value is unchanged, and whether to
  handle it is the owner's call.
- **A t statistic can be a rounding error.** Where a rule environment's deltas
  differ only in their final bit, the standard deviation is of order 1e-17 and
  the t statistic of order 1e16: 46 relationships on this build, 35 of them
  with a ``p_value`` under 0.05 and 22 with the largest ``paired_t`` magnitudes
  in the table. So significance filtering admits them and any ranking on
  ``paired_t`` meets them first.
- **A transformation with no spread can carry** ``skewness = 0.544``. Unlike
  ``std`` and ``kurtosis``, skewness is computed from ``sum(deltas) / count``,
  which for a delta of -0.4 is not that value, so mmpdb divides one rounding
  error by another; three deltas of -0.5, exactly representable, give 0.0
  instead. 27 of the 292 relationships with ``count > 2`` and ``std = 0`` carry
  a value above 0.5 in magnitude.
- **Statistics are enforced not to move between builds.** Over three real
  builds, every statistic on a shared ``rule_key`` is identical between a
  single-document build and a joint one, ``num_pairs`` excepted -- that being
  ``rule_environment``'s own column, which counts a rule environment's pairs
  whatever was measured on them (376 against 381 on one key; 1,206 of 674,873
  keys differ). A statistic that moved would mean document provenance had
  leaked into a measurement.
- **mmp_kg never negates a statistic**, and that is now tested, end to end and
  including the round trip through Neo4j. mmpdb's own reverse-direction
  queries negate ``avg``, ``median`` and the swapped quartiles while carrying
  ``paired_t`` and ``skewness`` through unchanged, so a reversed row
  contradicts its own mean; mmp_kg reads ``rule_environment_statistics``
  directly and is unaffected. Recorded for an upstream report, with a test that
  will say so if mmpdb changes it.
- ``count = 1`` and ``count = 0`` are covered: the first carries five NULL
  statistics -- 93.4% of this build's relationships, so a filter on ``r.std``
  drops them silently -- and the second, mmp_kg's own censored marker, carries
  no statistic at all, ``avg`` included.
- ``docs/index.rst`` gains "What the rule statistics mean": the twelve
  definitions, the three stored values that are not measurements, where a
  statistic is NULL, and the cross-build invariant.

What the assays of an endpoint were measured against
----------------------------------------------------

- Each ``Property`` node carries the ``target_chembl_id`` of its assay, and each
  ``Endpoint`` carries ``target_chembl_ids``, every target its assays name. The
  canonical CHEMBL id rather than the dump's integer ``tid``, for the reason
  ``canonical_document_ids`` gives for ``doc_id`` -- the integer key is local to
  one dump. Empty where no assay names a target, which is the usual case for
  ADME and physicochemical endpoints.
- The endpoint's list **accumulates**, like a relationship's ``documents``.
  ``node_query`` previously assigned every node property unconditionally, so a
  build naming one target overwrote a build that had found two: verified
  against a live server, an endpoint written with two targets and then with one
  read back as having one. ``ACCUMULATING_NODE_PROPERTIES`` is the node-side
  counterpart of the existing relationship list.
- ``endpoint_pooling.json`` gains ``endpoints_with_several_targets``, the
  per-build view the accumulating list cannot give -- and the thing that says
  whether two columns disagreeing is about calibration at all.
- ``assays_for_docid`` and ``assay_compounds_for_assay_ids`` join
  ``target_dictionary``. A LEFT JOIN, because most ADME and physicochemical
  assays name no target and an inner join would silently drop every one of
  their measurements.
- The fixture builder populates ``tid`` and the ``target_dictionary`` table it
  points into, from the REST assay payload's ``target_chembl_id``. The column
  was previously written NULL on every row, so no test exercised a real target.

Ranking candidate documents, and testing whether their assays may be pooled
---------------------------------------------------------------------------

- **New tool** ``tools/rank_candidate_documents.py``, which ranks the documents
  of a ChEMBL SQLite dump as candidates for expanding a build. Analysis only:
  it writes CSV and changes nothing about the graph or the pipeline. Three
  stages, separate because their costs differ by orders of magnitude.
  ``rank`` is one grouped pass over ``docs``/``assays``/``activities``, giving
  compounds per assay, ``doc_type``, distinct property types, the censoring
  rate and the compound overlap with the documents already loaded. ``compare``
  pairs up assays that measure the same quantity and reports whether they
  agree. ``pairs`` fragments and indexes a document's compounds with mmpdb and
  counts the matched pairs that actually form.
- **The censoring rate is counted by the repository's own definition**, not a
  second one: the tool imports ``BELOW`` and ``ABOVE`` from
  ``mmp_kg.utils.censoring``, so ``<<`` and ``>>`` count and ``~`` and ``!=``
  do not. A ranking that drew its own line would report a rate the build does
  not recognise.
- **The** ``docs`` **identifier column is read from the database rather than
  assumed.** The published ChEMBL 37 schema documentation names it
  ``chembl_id``; ``tools/build_test_fixture.py`` names it
  ``document_chembl_id``, after the REST API field it is built from. ``source``
  and ``assays.src_id`` exist only in the full dump, so the depositor columns
  report empty against the fixture instead of failing the query.
- **An assay pair with no shared compounds still gets a row** in the
  comparability table, carrying ``n_shared = 0`` and no statistics. Those rows
  are what says whether pooling-on-evidence is possible at all; dropping them
  would make a thin overlap look like no candidate pairs, which is a different
  and far more encouraging statement.
- Bounded measurements are left out of the comparison. A ``<3`` and a ``3`` are
  not two measurements that can be compared, and letting the limit stand in for
  a value is the imputation this repository refuses to perform.
- Replicates are averaged per ``(column, compound)`` before any statistic, so a
  compound measured twice in one assay does not weigh twice. The column, not
  the assay, is the unit: an assay recording two ``standard_type`` values makes
  two columns, as it does in the build, rather than one average of two
  different quantities under whichever label came first.
- **A report is never written over the tool's input.** ``--output`` naming
  ``--chembl-db`` truncated the ChEMBL dump and replaced it with CSV while
  reporting success; a read-only connection does not protect the file from a
  separate write to the same name. The output is checked against the input's
  device and inode, so a symlink, a hard link or a second spelling of the file
  is caught, and it is checked before the run reads anything rather than after
  ``pairs`` has fragmented for hours.
- ``compounds_per_assay`` **is the mean distinct-compound count of an assay in
  the document**, not the document's distinct compounds over its assay count.
  The old figure fell as assays shared compounds, so two assays measuring the
  same 100 compounds scored 50 and read as thin coverage when coverage was
  complete. The ratio is kept beside it as
  ``compounds_per_document_assay_ratio``, which is what it always measured:
  how much the panel overlaps.
- **The comparability statistics apply the build's exactness policy**, keeping
  ``=``, NULL and empty and failing closed on anything else. They previously
  excluded bounds only, so ``~`` and ``!=`` were averaged in as measurements --
  which is the right rule for the censoring *rate* and the wrong one for a
  correlation that claims to describe what the build indexed.
- **Candidate columns are enumerated before the exactness filter.** A column
  whose values are all censored is a real column with no usable measurement,
  and is now reported with ``n_shared = 0``; filtering first dropped it and its
  pairs, raising the apparent share of candidate pairs that can be tested.
- **The uninstalled fallback is as strict as the installed guard.**
  ``path_identity`` is imported from the package; its fallback, for running the
  tool from a checkout, compared resolved path strings, which is not an
  identity. Two hard links to one database resolved to different names, so the
  output guard accepted the input under another name and the write truncated
  it -- the guard was weakest exactly where the package was not available. The
  fallback now stats the file for device and inode, as the real one does.
- **The two paths strip one shared set of characters**, derived from the
  Unicode tables. SQLite's ``TRIM`` strips only what it is handed, so a set
  naming the ASCII controls left a relation padded with U+00A0 looking like
  neither an exact value nor a bound in SQL, while ``.str.strip()`` read it as
  exact -- the same tool giving two answers.
- **Relations are stripped before they are classified**, as
  ``split_censored_measurements`` strips. A relation recorded as ``" = "`` is
  an exact measurement to the build; it was read as inexact here, so an assay's
  measurements silently vanished from the comparison, and a padded bound was
  not counted as censored.
- ``--chembl-db``, ``--assay-type`` and ``-o`` are **declared on each
  subcommand**, so the documented commands run. They were on the root parser
  only, while every usage example put them after the subcommand, so each
  exited with ``unrecognized arguments``.

Loading several documents, and measuring what it costs
------------------------------------------------------

- **Loading more than one document needs no new command line.** ``--doc-id`` was
  already repeatable and :func:`~mmp_kg.create_graph.fetch_assay_data` already
  took a list, so five documents are five ``--doc-id`` flags and nothing in the
  pipeline changed. Verified end to end on a five-document build.
- ``tools/build_test_fixture.py`` **takes** ``--document`` **more than once**,
  so a multi-document build can be tested without the 5.4 GiB dump. A compound
  measured in two of the requested documents is **one** ``compound_structures``
  row under one ``molregno``, as it is in the dump -- that overlap is the thing
  a multi-document load has to merge on, so the fixture must not duplicate it
  into two compounds. Two documents reporting different SMILES for one molecule
  are refused rather than silently resolved to the first. Where the payload
  carries no ``activity_id`` and rows have to be numbered, the numbering is
  offset by the document's own key so two documents cannot collide; the first
  document's offset is nought, so a single-document build numbers from 1 exactly
  as it did before.
- ``tools/measure_build_scale.py`` **reports what a build cost**, every count
  read from Neo4j by Cypher rather than from the loader: node and relationship
  counts by label and type, the degree of each ``Document``, the store's size on
  disk broken down per database, the configured heap and page cache, peak heap
  sampled through a load, and whether a GDS projection of the matched-pair graph
  fits. See "What a build costs" in the documentation for the measured figures.
- The headline from those measurements: **the relationship count follows the
  property columns, not the compounds.** From one document at ``A``/``P`` to
  five at ``A``/``P``/``B``/``F``, compound nodes grew 1.26 times and
  ``MMP_RULE_ENVIRONMENT`` grew 2.85 times, tracking the property columns, which
  grew 3.64 times -- 39 to 142. A rule-environment statistic is one row per
  (rule environment, property), so each column multiplies the whole
  transformation set again. Relationships in all: 1,251,229, 1,920,545,
  2,911,262.
- **The Neo4j load is where the time goes**, 84% of the largest build's 1,624
  seconds, and its cost per relationship worsens as the store grows: 205
  microseconds, then 276, then 471. ``mmpdb fragment`` barely moved, 72 to 83
  seconds, the compound count barely moving with it.
- **Heap, the GDS projection and** ``Document`` **degree are not the
  constraint.** Peak heap plateaued near 1.6 GiB of the 2.00 GiB configured; the
  projection of 1,576,011 relationships took 25 MiB and six seconds; the highest
  ``Document`` degree went from 28,084 to 30,347, a document being attached to
  compounds and fragments rather than to pairs or statistics.
- ``gds.graph.project.cypher.estimate`` **cannot be used as the feasibility
  check**: it does not run the queries. On the largest build it predicted
  307,634 relationships where the projection built 1,576,011, and 4,684 KiB
  against the 25 MiB the projection took.
- **Disk is what decides a larger build.** Store on disk went 1.83, 3.08, 5.62
  GiB, and the graph's transaction logs reached 3.32 GiB on the largest -- the
  same order as the store, not pruned while a load runs, and under the same
  directory as the ``system`` database's own logs, which is why ``store_size``
  reports both per database.
- **Identifier availability is decided for the whole build**, not per document.
  ``activity_id`` is one table's primary key, so an unnumbered first document
  numbering from 1, beside a second document carrying the real activity 1,
  failed the insert with a UNIQUE constraint. A build mixing the two is now
  refused, with the same reasoning that already refused a mixture inside a
  single document.
- **A projection this tool did not create is left alone.** ``projection``
  dropped its ``--name`` before projecting, which destroyed whatever already
  held that name -- on a successful run too, and across concurrent runs, since
  the default name was a constant. A collision is now reported and nothing is
  touched, the default name is unique to the invocation -- from a random
  suffix, since two calls in one second share a clock and two containers can
  share a process id -- and only a graph the run created is dropped. The drop also moved into a nested ``finally``, so a
  failing heap reading, which is a JMX call that can fail by itself, can no
  longer leave the run's own projection behind.
- **An activity is validated against its own document's assays.** ``assay_pk``
  spans every requested document, so an activity naming another document's
  assay was inserted with ``activities.doc_id`` and ``assays.doc_id``
  disagreeing. The pipeline reads a measurement's provenance from its assay's
  document, so the measurement changed documents depending on which documents
  were fetched together. Such a payload is now refused, naming both
  identifiers, and the previous output is left untouched.
- The growth in censored relationships is **attributed to what the columns
  censored, not to what they never measured**. A compound a column never tested
  is in neither ``measured`` nor ``censored_only``, so ``blocked_pairs``
  excludes its pairs; the measured rise tracks the censored-only compounds and
  the columns holding them, which the build's censoring report records.

What each property column measures, and the evidence for pooling two of them
----------------------------------------------------------------------------

- **Every** ``Property`` **node now carries** ``assay_id``, ``assay_type``,
  ``standard_type``, ``standard_units``, ``assay_organism`` **and**
  ``endpoint_key``, and there is an ``Endpoint`` node per distinct
  ``(standard_type, standard_units, assay_organism)`` with a ``MEASURES``
  relationship from each column to it. ``endpoint_key`` also rides beside
  ``property_name`` on ``HAS_PROPERTY``, ``PROPERTY_DELTA`` and
  ``MMP_RULE_ENVIRONMENT``. A property column's name is built from the assay id
  and those three fields together, and an assay belongs to exactly one
  document, so the endpoint used to be a substring of a name and nothing else --
  which is why the graph could not be asked for "every human liver microsome
  clearance delta".
- **Nothing is pooled.** Nothing is merged, averaged or renamed.
  ``endpoint_key`` is **never part of a merge key**: the per-assay column stays
  the identity of every measurement, delta and statistic, two assays measuring
  one endpoint remain two columns with two sets of statistics, and a graph
  loaded before this gains the fields without a single value changing. A test
  asserts it of the spec itself
  (:func:`~mmp_kg.utils.endpoints.merge_keys_unchanged`), because merging two
  assays' statistics is something ``MERGE`` would do silently.
- That is deliberate rather than cautious. A model can treat each column as its
  own task and ignore the endpoint, or treat the endpoint as the task and the
  column as a calibration covariate, and **the same graph supports both**, which
  is what lets the two be compared on one dataset. Merging the columns would
  settle that question by discarding the losing option, and would take the
  per-assay calibration with it.
- **The evidence for pooling any two columns is recorded rather than acted on.**
  ``COMPARABLE_WITH`` carries, for every unordered pair of columns measuring one
  endpoint, ``n_shared``, ``pearson_r``, ``spearman_rho``,
  ``mean_difference``, ``sd_difference``, ``median_abs_difference`` and a
  ``verdict`` of ``no_overlap``, ``too_few_shared`` or ``measured``. **Pairs
  with no compounds in common are written too**: across ChEMBL they are the
  usual case, and a record of only the comparable pairs would read as though
  pooling were generally supported. The same figures go to
  ``endpoint_pooling.json`` beside the scaling and censoring reports, whatever
  they are -- a build whose assays share no endpoint is itself the answer to
  "may these be pooled?", and an absent report cannot be told from a question
  never asked.
- Correlations are over the compounds two assays share, on **the measurements
  the build kept** -- ``CensoredMeasurements.exact``, the rows that survived the
  same exact-value policy and the same settings that decide what reaches the
  properties file -- with replicates averaged as the properties file averages
  them, and are omitted below five shared compounds, where a perfect correlation
  is as likely to be chance as agreement. Where a figure cannot be computed it
  is written as ``(unknown)`` rather than left null, because a null cell removes
  a stored property rather than leaving it.
- A ``COMPARABLE_WITH`` relationship is written **only between ``Property`` nodes
  this export actually wrote**. The evidence names columns by their base
  property, and a column can have no node: ``--property-scale z`` alone writes
  only ``<base>__z``, and a column whose every measurement was censored is
  dropped before the properties file is pivoted. Those comparisons stay in
  ``endpoint_pooling.json`` and are left out of the graph, where the row would
  either fail the load or attach itself to a node left by an earlier build and
  state a comparison this build did not make.
- **One** ``COMPARABLE_WITH`` **per pair of columns, whatever scales a build
  wrote.** The relationship carries ``base_start`` and ``base_end``, the pair of
  property columns it compares, because which ``Property`` node a comparison
  hangs from depends on which scales the export wrote -- a default build
  attaches it to the unsuffixed nodes and a ``--property-scale z`` build of the
  same columns to the ``__z`` nodes. ``MERGE`` matches between *named* nodes, so
  loading both into one graph would otherwise leave two relationships for one
  pair of columns, double-counted by any query and able to carry contradictory
  verdicts. ``neo4j_loader.fold_comparison_scales`` removes the stale one,
  scoped to the base pairs in the batch being written as the matched-pair
  direction fix is scoped to its own rows: a load folds no comparison it is not
  itself writing. Only relationships are removed, so every scale's ``Property``
  node stays and the surviving comparison carries the latest build's evidence
  rather than an average of two.
- **The old evidence is removed only once its replacement has landed.** The
  write of each batch of comparisons and the removal of what it replaces share
  one explicit write transaction, and the shortfall between rows sent and rows
  written is raised *inside* it. A failed write -- a missing endpoint, a server
  error, a batch the load never reached -- therefore rolls the removal back with
  it and leaves the graph as it was. Consuming the removals up front, in their
  own auto-commit transactions, lost the previous comparisons for every pair in
  the frame including the batches that were never attempted; a graph could be
  left holding neither the old comparison nor the new one. ``RowsNotWritten``
  says which of the two happened, because what an operator retries differs: an
  ordinary batch keeps whatever landed, a comparison batch leaves no trace and
  the retry starts from it.
- ``endpoint_pooling.json`` **is in the preflight path check**, beside the
  scaling and censoring reports. ``--mmpdb-file`` pointed at it was accepted by
  ``validate_paths`` and refused only later by the report's own guard, after
  fragmenting and indexing had already run.
- **Nothing counts the assays reaching an endpoint.** An ``Endpoint`` is shared
  by key across every build and ``node_query`` assigns each incoming node
  property unconditionally, so a stored count would be overwritten by whichever
  document was loaded last -- two assays, then one document holding one of them,
  would leave ``assays = 1``. The ``MEASURES`` relationships are the record and
  ``count(DISTINCT p.assay_id)`` over them is right whatever the load order; the
  per-build figure stays in the report, which describes one build.
- Measured on the ``CHEMBL3301361`` build: **15 columns, 15 endpoints, no two
  of them sharing one**, so within that document there is nothing to pool and
  grouping on the endpoint alone would change nothing. On a five-document build
  of assay types ``A``, ``P``, ``B`` and ``F``: 51 columns, 36 endpoints, **9
  measured by more than one assay, giving 27 candidate pairs -- 19 with no
  compounds in common, 2 with too few to compare, 6 measured**.
- **The key does not separate potency assays by target**, and the evidence shows
  it. An ``IC50`` in nM against human is one endpoint whatever protein it was
  measured against. Every one of those 6 measurable pairs was a potency pair and
  five of them disagreed, Pearson *r* from -0.49 to 0.28 -- the expected result
  for assays against different targets, not a finding about pooling. The target
  is not in the key and is not claimed to be; the ChEMBL query does not fetch
  it. ``assay_type`` on each ``Property`` is what lets a query leave ``B`` and
  ``F`` out of an endpoint grouping without parsing names.
- ``standard_units`` **is free text**, so the key normalises whitespace and case
  and nothing else. ``Papp`` is in ChEMBL 37 as ``10^-6 cm/s``, ``10'-6 cm/s``,
  ``10-6 cm/s`` and ``nm/s`` -- four keys for one endpoint, one of them a
  different unit. Deciding two spellings mean the same unit is a chemistry
  judgement, and guessing it would pool assays on a typo.
- **The supervision table is unchanged**, which is the check that nothing was
  pooled. Every one of the 15 columns the ``CHEMBL3301361`` build holds keeps
  exactly the usable-delta count it had -- LogD7.4 13,421, Solubility 4,221,
  PPB human 2,433, human liver microsome clearance 693, down to pKa_B3 at
  nought, 22,495 in all -- and the five-document build adds 36 entirely new
  columns beside them for 57,316, **without changing a single one of the 15**.
  More documents still add no supervision to a property already loaded.
- The decomposition is derived from the run's own assay data, as the document
  provenance and the censoring record are, and is gated the same way: a
  ``--force-reuse`` export of a database that could not be verified as this
  request's carries no endpoint fields, because the evidence would then describe
  a dataset the graph does not hold.

Censored pairs reach the graph
------------------------------

- **Every** ``MMP_RULE_ENVIRONMENT`` **relationship now carries**
  ``censored_pairs``, nought included, beside the ``count`` it cost. Nought and
  "nobody counted" are different statements, so the column is on every
  relationship rather than only the affected ones. The worked example reads
  ``count = 3, num_pairs = 123, censored_pairs = 11``. ``avg``, ``std`` and
  ``p_value`` are untouched -- they are what mmpdb computed over the pairs it
  had, and this does not correct them.
- **A transformation that lost every candidate pair for a property now has a
  relationship at all.** It has no statistics row, so it had none: the graph
  could not be asked about the case censoring hit hardest. It is written as the
  same relationship type, on the same ``rule_key``, carrying ``count = 0`` and
  **no statistics property whatsoever** -- no ``avg``, no ``p_value``, no
  quartiles, because none was computed. ``r.avg IS NULL`` is therefore the
  truthful reading, and **a query that means "a transformation we measured"
  must say** ``r.count > 0``. A GDS projection weighted on ``r.avg`` must say
  it as well.
- On the CHEMBL3301361 build that is 45,792 further relationships, 6.8% more
  than the 674,873 the statistics produce. They are not new transformations:
  92.9% of the rule environments they belong to already carry a relationship
  for another property, and they are separate only because the relationship is
  keyed per property. 127 pairs of fragments, 0.4% of the 29,962 connected, are
  newly connected by any relationship. 1,611 of the measured relationships
  carry ``censored_pairs`` above nought, 3,096 pair rows in all.
- ``censored_pairs`` is the **narrow** reading, ``blocked_by_censoring``: every
  member without a value had one, and it was a threshold. It is counted in
  ``pair`` **rows** rather than distinct unordered pairs, because ``count``
  is -- verified on this build, where ``rule_environment_statistics.count``
  equals the number of ``pair`` rows with a value on both sides for all 674,873
  statistics, and the number of distinct pairs for all but 819. Mixing the two
  units on one relationship would make the pair of numbers incomparable. The
  two halves reconcile with the report: for
  ``3301370_CL_mL.min-1.g-1_Homo_sapiens``, 875 pair rows on measured
  relationships and 10,825 on ``count = 0`` ones sum to the 11,700 the
  per-property report counts.
- ``censored_pairs_decrease``, ``censored_pairs_increase`` and
  ``censored_pairs_no_direction`` partition that total by what the reported
  bounds entail: 7.0 against ``<3.0`` fell, by more than 4.0 and by an unknown
  amount, while both members at ``<3.0`` settle nothing, and so does an exact
  value inside the limit. **This is not imputation** -- a direction is an
  inequality, not a substituted value, and says nothing about magnitude. A
  compound bounded in both directions in the same assay contributes to none of
  the three. Across the build the 49,260 censored pair rows split 14,943
  decrease, 15,093 increase and 19,224 no direction, which is itself why no
  direction is claimed for the bias: the loss is substantial at both tails.
- **The inequality is read strictly.** ``<`` and ``>`` exclude their limit;
  ``<=`` and ``>=``, which the policy also accepts
  (``censoring.BELOW``/``ABOVE``), do not. An exact 3.0 against a partner
  reported as ``<=3.0`` therefore proves nothing -- the two values may be
  equal -- while ``<3.0`` proves a fall. Equality counts as movement only where
  one of the two bounds excludes the point they meet at, and a bound passed as
  a bare number rather than a ``Bound`` is read as non-strict, which proves
  less rather than more. ChEMBL document 3301361 carries only ``<`` and ``>``,
  so no figure in this release depends on it.
- **Several censored results bound the mean of themselves, not the tightest of
  them.** The quantity being bounded is the one the build would have indexed,
  and the build indexes the mean of a compound's replicates, so
  ``mean(v) < mean(L)`` is all that follows: ``<3.0`` and ``<15.0`` permit true
  values of 2 and 14, whose mean is 8, and against an exact 5.0 they prove
  nothing -- while the smallest limit would claim a fall, treating two separate
  observations as constraints on one identical value. One strict row makes the
  bound on the mean strict.
- **A direction is proved on the scale the relationship is for**, not in the
  raw data. The transforms are non-decreasing, so a raw inequality usually
  carries over, but they are not all injective: ``log10`` sends a non-positive
  value to NaN and ``logit`` clips the fraction 0.1% either side, so two
  distinct percentages below 0.1% are one number on the ``log`` and ``z``
  scales. An exact 0.08% against ``<0.05%`` is a fall in the raw data and no
  fall on the other two, and the three relationships now count it accordingly;
  claiming one on all three would contradict what ``avg`` means on them. New
  ``property_scaling.is_order_faithful``, and the measurement record carries
  the transform each property was resolved to. ``censored_pairs`` itself is the
  same on every scale -- a missing value is missing whatever the units.
- **A bound's strictness survives the clipping endpoint it points away from.**
  ``is_order_faithful`` excluded both of the logit's clipping endpoints
  whatever direction the bound pointed, but the collapse there is one-sided:
  every valid percentage above 0.1% has a strictly larger logit, so a
  ``>0.1%`` result proves an increase on the indexed scale, and only the values
  *below* 0.1% come out together. The symmetric test discarded that evidence.
  It now takes a required ``direction``, and the comparison is made in
  percentage units against ``100 * eps`` and ``100 - 100 * eps`` rather than on
  the fraction ``apply_transform`` clips. Whether a value's own fraction is
  clipped is a different question from whether the values on one side of it
  collapse, and at 99.9% the answers differ: ``99.9 / 100`` rounds a
  representable step above the clip point, yet no percentage lies between them,
  so every smaller one still maps strictly lower and ``<99.9%`` does prove a
  fall. ``100 - 100 * eps`` is exactly ``99.9``.
- **The record resolves a property's transform on the rows the build indexes.**
  It resolved on the whole of ``assay_data``, censored rows included, while
  ``write_properties_file`` resolves on the rows it keeps. ``choose_transform``
  reads the values to decide whether a column reported as a percentage behaves
  like one, so a single censored ``>105`` result moved a genuine percentage
  property from ``logit`` to ``log10`` in the record while the build held it on
  ``logit`` -- and the record then reported a fall on ``__log`` and ``__z`` for
  a pair whose endpoints both clip to the same indexed value. New
  ``mmpdb_utils.prepared_properties`` is the preprocessing both now share; it
  also sanitises the labels before the grouping rather than after it, so two
  labels sanitising alike are resolved as the one property the writer pivots
  them into.
- **An export with no censoring record clears the columns rather than writing
  nought.** It counted nothing, so it asserts nothing: nought would claim that
  nothing was blocked, and leaving the columns out would let an earlier build's
  counts stay attached to statistics this build recomputed, whose ``count`` and
  ``avg`` may already include the pairs those counts describe. So the columns
  have three readings -- a positive number and nought both mean counted, null
  means not counted by the build that wrote these statistics.
- **A censored relationship supersedes the statistics it lands on**, writing
  every one of them as an explicit null rather than leaving it. Within a build
  the two frames share no key, so the only relationship a ``count = 0`` row can
  merge onto is one an earlier build wrote, whose statistics describe pairs
  this build finds censored; the incoming build is authoritative for its
  document set. Leaving them would publish ``count = 0`` beside a live ``avg``:
  absent from the ``r.count > 0`` queries this release documents, yet still
  measured to anything reading ``avg``. A different document set remains a
  different relationship and is untouched.
- **A compound's replicate measurements are averaged**, as
  ``write_properties_file`` averages them with ``aggfunc="mean"`` before
  indexing. Reading the last row instead would judge a direction against a
  value the build never indexed, and would change the counts when the input
  rows arrived in a different order. Five compound/assay groups on this build
  have disagreeing replicates, all in LogD7.4, which carries no censoring.
- **Which transformations already have a statistic is read from the database**,
  not inferred from the export's own frames. A caller selecting a spec without
  ``get_fragment_fragment_edges`` would otherwise have every measured
  transformation look unmeasured and be written a ``count = 0`` relationship,
  which on load would overwrite a real ``count`` with nought and hide measured
  evidence from the ``r.count > 0`` queries this release documents. New query
  ``get_rule_environment_statistic_keys``.
- New module ``mmp_kg.utils.censored_edges``. The censored relationships are a
  frame of their own writing the same relationship type, merged on the same key
  by the loader, rather than extra columns on the statistics frame: a missing
  cell in an export frame is written as ``null``, which **deletes** the stored
  property, so a censored row riding along in the statistics frame with a blank
  ``avg`` would erase a real statistic of a row it sat beside. Kept apart, and
  with the key sets provably disjoint within a build, the censored frame can
  write the statistics as explicit nulls, and the deletion becomes the wanted
  one -- see the entry above. ``num_pairs`` and ``radius`` are carried through from
  ``rule_environment`` exactly as the statistics frame carries them, nulls
  included, so the two kinds cannot disagree about either.
- The censored relationships take the build's whole document set and its
  ``document_key``, as the statistics do: which pairs censoring blocked is a
  fact about this build's measurements, not about either document alone. An
  export with no censoring record writes the frame **empty** rather than
  omitting it, for the reason the provenance frames are written empty.
- This still does not correct the bias. Nothing is imputed, no statistic is
  adjusted, and using the censored information properly means a Tobit or
  survival model over the per-pair deltas ``PROPERTY_DELTA`` carries, which is
  machine-learning work, separately planned, and **not started here**.

The analysis notebooks are removed
----------------------------------

- ``notebooks/mmpkg_analysis.ipynb`` and ``notebooks/nodes2020.ipynb`` are
  deleted. Neither was executed by any test or CI step, and a worked example
  that encodes a schema still under revision teaches the wrong one -- the
  change above is the second schema change in two releases, and
  ``mmpkg_analysis.ipynb``'s GDS projection weighted on ``r.avg`` is precisely
  what the new ``count = 0`` relationships would have entered with a null
  weight. They will be written again once the schema has settled.
- The two rules such a notebook has to follow are kept in the README instead of
  in a cell: filter on ``r.scale`` before ranking or counting rule
  relationships, and say ``r.count > 0`` where "measured" is meant.
- The ``notebook`` extra stays in ``pyproject.toml`` for the replacements; the
  ruff ``extend-exclude`` for the directory, the GDS requirement line and the
  CI comment that referred to them are gone. The installation instructions no
  longer install the extra by default.

Censored measurements are counted and reported
----------------------------------------------

- ``drop_censored_measurements`` ended at ``return frame.loc[keep]``, so the
  rows it removed were gone and nothing downstream could see them. It is now a
  wrapper over a new ``split_censored_measurements``, which returns
  ``(kept, censored)``; the policies are unchanged and **nothing is imputed**,
  the rows are retained only to be counted.
- New module ``mmp_kg.utils.censoring``, and a new report
  ``property_censoring.json`` written beside ``property_scaling.json``, holding
  for every indexed property the measurements excluded by direction, the
  compounds whose only result was censored, and the matched pairs made
  unusable against those still usable -- as distinct unordered pairs and at
  ``pair``-row granularity. Every property appears, zeros included, so "nothing
  was censored" is stated rather than inferred from an absence.
- **The loss is concentrated, and the log now says where it falls.** One
  aggregate warning covered all fifteen assays at once; a build now reports the
  total and then one line per assay that lost measurements, with the direction
  counts. On the CHEMBL3301361 build 732 of 11,649 selected measurements are
  censored (6.3%) -- but 358 of 1,102 (32.5%) for assay 3301370, human liver
  microsome clearance, and nothing at all for nine of the fifteen assays.
- **Why it matters, as the documentation now states.** A matched pair needs a
  value for both compounds, and whether a pair survives depends on where its two
  measurements fell -- the quantity the statistics are about. For clearance low
  is the good outcome, so a transformation pushing a compound below the floor
  produces a pair that vanishes, and the same holds at the ceiling. This is
  selection on the outcome, not missing data at random, and an affected rule's
  ``count``, ``avg``, ``std`` and ``p_value`` are computed over a subset chosen
  partly by the outcome -- not ``num_pairs``, which the export reads from
  ``rule_environment`` rather than from the property's statistics row. The
  **direction and size of the resulting bias are not claimed**: truncation
  bounds the measurements rather than the paired differences, discarding pairs
  whose difference was near zero can raise the mean magnitude of what remains,
  and a pair censored against the *same* bound on both sides has no knowable
  delta and so gives no direction -- though opposite bounds do give one,
  ``<3.0`` against ``>150.0`` being an increase of more than 147. What a
  corrected ``p_value`` would have been is unknown from these counts.
- For ``3301370_CL_mL.min-1.g-1_Homo_sapiens``, measured on this build: 693
  unordered pairs usable (9,030 ``pair`` rows) against 920 that censoring alone
  made unusable (11,700 rows) and 1,775 with a censored member (19,926 rows).
  Rat hepatocytes 422 against 287 and 1,293; human hepatocytes 138 against 110
  and 438; the two pKa assays are negligible at 18 and 6 blocked pair rows.
- **Two readings of "censoring cost us this pair", and both are reported rather
  than one being chosen.** ``blocked_by_censoring`` counts a pair whose every
  member without a value had a censored one, so censoring alone is why the pair
  contributes nothing; ``blocked_with_a_censored_member`` also counts pairs
  whose other member was never measured for the property, and so overstates
  what censoring cost. For the rule ``[*:1]Cl -> [*:1][H]`` at radius 0 they are
  11 and 15 pair rows against 3 used, the difference being four pairs that
  would be unusable whatever the instrument had reported.
- The record is derived from the run's assay data, as the document provenance
  is, rather than threaded out of the indexing step, so a ``--skip-mmpdb``
  export -- which writes no properties file -- still reports the loss. A build
  whose database could not be verified as this request's gets no report at all:
  counting this request's censored measurements against another dataset's pairs
  would describe neither.
- ``property_censoring.json`` is validated as an output before the run starts,
  like every other path the pipeline writes, and the database being exported is
  passed to the writer as a protected input as well -- by then it exists, so
  filesystem identity catches a report path naming it under another spelling,
  which the up-front check cannot while neither file exists, and which a direct
  ``export_graph_elements`` call does not run at all.
- An export carrying no censoring record **removes** a report it finds rather
  than leaving it. An absent report means "this export counted nothing"; an
  earlier export's figures sitting beside these CSVs, with nothing in them to
  say which dataset they describe, would be read as these. This is the case
  ``provenance.empty_document_frames`` exists for, answered the same way.
- **Threshold censoring is reported apart from the policy's other
  exclusions.** A row rejected for carrying ``~`` or ``!=``, or -- under
  ``MMPKG_REQUIRE_EXACT_RELATION=1`` -- for carrying no relation at all, is not
  evidence of a detection limit. Censored-only compounds, and therefore the
  blocked-pair counts, are now derived from ``<``/``<=``/``<<`` and
  ``>``/``>=``/``>>`` alone; the remaining exclusions are kept and reported as
  ``excluded_other``. Before this, strict mode counted a null-relation row as
  censored and could report a pair as blocked by censoring with neither
  endpoint at a bound.
- **An assay that lost every measurement is reported too.** Such an assay is
  removed before the pivot, so mmpdb never indexes it and no property node
  exists to iterate over; its exclusions counted towards the totals while its
  per-assay figures vanished -- exactly the 100%-censored case the report is
  for. These now appear under ``unindexed_properties``, with ``indexed: false``
  and a null scale, carrying their direction counts and blocked pairs without
  inventing graph nodes or a scale for them.
- An assay can be absent from the graph **without having lost everything**:
  a ``z`` column needs spread to standardise, so under ``--property-scale z``
  an assay measured exactly on one compound and censored on the other is
  written on no scale at all. Each ``unindexed_properties`` entry therefore
  carries ``unindexed_reason``, and the compounds that kept an exact value come
  from the record rather than being assumed to be none -- which had reported
  that compound as unmeasured, dropped the pair censoring blocked for it, and
  had the log claim every row was excluded.

Scaffolds: the part of a matched pair that does not change
----------------------------------------------------------

- New node ``Constant``, one per ``constant_smiles`` row some ``pair`` row uses,
  and new relationship ``(:Compound)-[:HAS_CONSTANT]->(:Constant)``, one per
  (compound, scaffold). In the database built from CHEMBL3301361 that is 7,021
  nodes and 20,547 relationships over all 4,190 compounds, verified in Neo4j.
- This is what makes the first sentence of ``README.rst`` and ``docs/index.rst``
  -- "compounds linked through the scaffolds they share" -- true of the graph.
  Until now ``constant_smiles`` reached Neo4j only as a string property on
  ``MEASURED_PAIR``, and two compounds cannot be joined on a string property.
  Both sentences now name the relationship, and the Cypher that does the join is
  in the documentation.
- Both endpoints of each ``pair`` row contribute, because both compounds of a
  matched pair hold its constant, so the export is a UNION of ``compound1_id``
  and ``compound2_id``. A join on one would halve the links and leave every
  compound that is only ever a ``compound2`` with none.
- One link per (compound, scaffold), not one per context: a compound holds one
  scaffold across however many pairs, rule environments and partners. The
  per-context detail stays on ``MEASURED_PAIR``, whose ``constant`` property
  holds the same SMILES, so the two can be joined where a query needs both.
- ``Constant`` and ``Fragment`` are separate labels, both keyed on a SMILES: the
  fragment is the part that changes, the constant the part that does not, mmpdb
  keeps them in separate tables, and a SMILES may appear as both.
- **Scaffold degree is skewed and it is reported rather than assumed away.**
  ``[*:1]c1ccccc1`` is held by 104 compounds, against a mean of 2.93 and a median
  of 2; 19 of the 7,021 scaffolds are held by 20 or more. Anchored on a compound
  that costs nothing -- "which other compounds share a scaffold with this one"
  is 339 dbHits for a compound on that hub, against 239 for the equivalent
  ``IS_MMP_OF`` lookup -- but expanding a hub is quadratic in its degree: the
  benzene node alone yields 10,712 ordered compound pairs, and the whole-graph
  two-hop takes about 105 ms.
- **Within one build it adds no adjacency, and the documentation says so --
  with the limit of that claim.** On this build the unordered compound pairs
  sharing a scaffold are exactly the ``IS_MMP_OF`` pairs -- 21,481 either way,
  and 0 share a scaffold without being a matched pair -- because ``mmpdb index``
  enumerates every pair inside a constant group. The equality does **not**
  survive accumulation: ``Constant`` nodes merge across builds while pairs are
  enumerated per build, so A--B on one scaffold in one document and C--D on the
  same scaffold in another leave four compounds on the node, offering six
  unordered two-hop combinations against two measured pairs. README, the docs
  and a regression test now say so, and give the query for "observed as a
  matched pair on this scaffold" -- an undirected ``MEASURED_PAIR`` with
  ``m.constant`` equal to the scaffold's SMILES, ``IS_MMP_OF`` alone being able
  to record a pair measured on a different scaffold. What the node adds is the
  scaffold itself: which scaffold two compounds share, which compounds sit on
  one, and something to group, rank or project on.
- ``get_pairs_with_unresolvable_constants`` now also refuses a ``pair`` row whose
  constant resolves but whose ``smiles`` is NULL, which mmpdb's schema allows
  (``smiles VARCHAR(255)``, no NOT NULL). It would put a null in
  ``MEASURED_PAIR``'s merge key and ask for a node keyed on nothing, which
  Neo4j's uniqueness constraint does not constrain. The refusal now reports
  which of the three cases each row is, and names the offending ``constant_id``
  as a plain integer.
- The check also guards an export of the ``Constant`` nodes alone. The node
  query filters a NULL ``smiles`` out before anything can see it, so a spec
  holding only ``get_constant_nodes`` returned a scaffold list short by exactly
  the unkeyable rows with nothing said, where the same database exported as
  ``HAS_CONSTANT`` raised. Reproduced and covered by a regression test.
- ``tests/conftest.py``'s ``constant_smiles`` fixture declared ``smiles NOT
  NULL``, which mmpdb does not; corrected, verified against a database built by
  mmpdb 3.1.6.
- ``HAS_CONSTANT`` carries the ``documents`` of the compound at its start. The
  ``Constant`` node takes no provenance of its own: a scaffold is shared by
  every compound that holds it, so unioning their documents in would give one
  compound's link the documents of compounds it has nothing to do with.

Compound property values: the measurements themselves
-----------------------------------------------------

- New node ``Property``, one per mmpdb ``property_name`` row, and new
  relationship ``(:Compound)-[:HAS_PROPERTY]->(:Property)``, one per
  ``compound_property`` row, carrying ``value``, ``base_property``, ``scale``,
  ``documents`` and ``document_key``. In the database built from CHEMBL3301361
  that is 39 nodes and 19,284 relationships, over all 4,190 compounds.
- ``compound_property`` and ``property_name`` were in the database and nothing
  read them. The graph held ``MMP_RULE_ENVIRONMENT``'s aggregate statistics --
  ``avg``, ``median``, ``count``, ``p_value`` over a rule's pairs -- but not the
  per-compound values those were computed from.
- Two of the 39 properties carry no measurement: ``3301374_pKa_B3_none_none``
  and its ``__z`` variant. The properties file holds that column for exactly two
  compounds and neither survives into mmpdb's ``compound`` table, so
  ``mmpdb index`` recorded the name and no values. Both are exported as nodes
  with no relationship rather than filtered out, so the graph does not quietly
  disagree with the database about how many properties the build defined.
- **A key per property on the ``Compound`` node was rejected.** Up to 39 sparse
  keys per node (the modes are 2 and 5, the maximum 26), no useful index, and --
  decisively -- ``node_query`` emits ``SET n.<p> = row.<p>``, so a second
  document measuring the same compound and property would replace the first
  document's number with nothing to say it ever held another. Two ChEMBL
  documents measuring one compound can calibrate their assays differently and
  report very different values.
- The relationship is keyed on ``document_key``, as the rule statistics are,
  because the value is a function of the build: it is the mean of that
  compound's measurements across the build's documents
  (``write_properties_file``, ``aggfunc="mean"``), and on the ``log`` and ``z``
  scales it is transformed and standardised over every compound in the build. A
  second build does not correct the first value, it produces a different one.
  Which relationships take the key is now declared rather than inferred from a
  ``rule_key`` column, which a measurement does not have:
  ``provenance.DOCUMENT_KEYED_QUERIES`` for the export's own provenance, and
  ``provenance.DOCUMENT_KEYED_TYPES`` for the loader's ``UNATTRIBUTED``
  fallback. The loader keys that fallback on the relationship **type**, with the
  old ``rule_key`` test kept beside it, because ``load_frames(spec=...)`` takes
  a frame under any query name the caller likes -- an aliased frame writing
  ``HAS_PROPERTY`` or ``MMP_RULE_ENVIRONMENT`` is the same relationship in the
  graph, and keyed on its endpoints alone an unattributed row of it would match
  every attributed copy at once and one ``SET`` would replace their values.
- A compound measured twice for one property is refused before the export, by
  ``require_unique_measurements``, naming the compound, the property and the
  values. mmpdb only indexes ``(compound_id, property_name_id)``; it does not
  make it unique, so a database built by other means can hold two rows, both
  would reach the same ``MERGE`` under the same ``document_key``, and the
  loader's count -- input rows whose endpoints matched -- would report a
  complete load with one value in the graph. This pipeline's own properties file
  cannot produce one, being pivoted to a single value per (compound, property)
  before ``mmpdb index`` sees it; the CHEMBL3301361 build holds 19,284 rows and
  19,284 distinct keys.
- ``documents`` on the same relationship stays the *compound's* -- the documents
  it was measured in, which can be a subset of the build's set. The two answer
  different questions and both are kept.
- ``base_property`` and ``scale`` are carried on the measurement and on the
  ``Property`` node, split from the written name by
  ``property_scaling.annotate_property_scale`` during the export, so a query can
  ask for one scale without matching suffixes in Cypher. The raw value is
  present and unchanged: verified against ``compound_property`` for all 19,284
  rows after a load.
- One composite index, ``HAS_PROPERTY(base_property, scale, value)``, and the
  ``Property.name`` uniqueness constraint. Measured on this build: selecting
  compounds by a property's value took 47,947 dbHits as a relationship type scan
  and 864 as an index seek; the index built in 0.2 s. The compound-anchored and
  property-anchored lookups are served by the node constraints already (111 and
  9,382 dbHits) and are unaffected.

A load reports what the server wrote
------------------------------------

- ``load_frames`` counted the rows it *submitted* and reported them as loaded.
  ``edge_query`` MATCHes both endpoints before the MERGE, so a row whose
  endpoint is not in the graph writes nothing -- and a load where that was true
  of every row reported every row as written, raising nothing. The number was
  not evidence that anything had been written at all.
- Each generated query now unwinds its batch **by index** and ends with
  ``RETURN count(DISTINCT input_index)``. Being an aggregate it returns one
  record per batch, holding the number of input positions whose MATCH succeeded.
  ``load_frames`` returns and logs that, so its number is the server's. It costs
  no extra round trip.
- Counting the bound node or relationship instead is not exact, and the
  difference hides exactly the loss this change exists to surface. ``MERGE``
  binds an existing match the way ``MATCH`` does, so where the graph already
  holds two parallel relationships satisfying the merge key, one input row comes
  back twice: a batch of (A, B) and (A, missing) returns 2 for 2 inputs and
  raises nothing. Verified on a live server against ``HAS_PARENT_ENVIRONMENT``,
  whose merge key is empty. Nothing in this loader creates a parallel
  relationship -- ``MERGE`` is what cannot -- but mmp_kg 0.1 loaded with the bulk
  importer, which does not de-duplicate. Counting distinct input positions also
  keeps two identical input rows distinct.
- A batch that comes back short now raises ``RowsNotWritten``, naming the
  element, the shortfall and the first row's key and its Python type -- the type
  being the tell for the commonest cause, a node frame and an edge frame
  disagreeing on the key's type after a CSV round trip. The refusal is not a
  rollback: each batch is its own auto-commit transaction, so rows written
  before the short batch stay written, and loading again once the frames are
  fixed is safe.
- The result summary's counters are not used for this: they cannot tell a total
  failure from an idempotent reload. Measured on a live server, an identical
  reload reports ``relationships_created=0, properties_set=1``, and for the three
  queries carrying no ``SET`` -- ``IS_FRAGMENT_OF``, ``IS_IN_ENVIRONMENT``,
  ``HAS_PARENT_ENVIRONMENT`` -- it reports ``0, 0``, which is exactly what a
  batch matching nothing reports.
- **A behaviour documented in the environment-hierarchy work changes.** A parent
  row naming an environment that is not a node used to be dropped silently and
  counted as sent; it is now refused. The test that pinned that behaviour has
  been rewritten to assert the refusal, covering the same scenario. A normal run
  is unaffected, the export filtering roots and unused parents itself.

``MEASURED_PAIR``: the transformation behind a matched pair
---------------------------------------------------------------

- New relationship ``(:Compound)-[:MEASURED_PAIR]->(:Compound)``, one per row of
  mmpdb's ``pair`` table, carrying ``rule_environment_key``, ``constant``,
  ``rule_smiles``, ``environment_smarts``, ``environment_pseudosmiles`` and
  ``radius``. In the database built from CHEMBL3301361 that is 264,432
  relationships, against ``IS_MMP_OF``'s 21,481.
- Until now ``get_compound_compound_edges`` was the only Compound-to-Compound
  export and selected ``DISTINCT`` on the two identifiers, discarding
  ``rule_environment_id`` and ``constant_id``. "What changed between these two
  compounds" -- the first question anyone asks of a matched pair -- could not be
  answered from the graph at all. The worst case in this build is
  ``207687 -> 208048``, whose 234 ``pair`` rows over 234 distinct rule
  environments were one property-less edge.
- **The direction is mmpdb's own and is kept**, deliberately differing from
  ``IS_MMP_OF``, which canonicalises it away. ``pair.compound1_id`` holds the
  rule's from-fragment and ``compound2_id`` its to-fragment, so the arrow is the
  direction the transformation applies in. Verified by heavy-atom arithmetic on
  this build: of 264,432 rows, 264,426 are consistent with that assignment and
  none with *only* the opposite. 66,798 are consistent with both, those being
  the rows whose from and to fragments have equal heavy-atom counts, so swapping
  them changes nothing; the evidence is the 197,628 (74.7%) consistent with the
  from/to assignment and not its reverse, against none the other way about. The
  6 that fit neither are one compound pair under a hydrogen substitution, where
  the arithmetic cannot settle it. ``IS_MMP_OF``'s
  direction was an artefact *because the rule was discarded*; with the rule on
  the relationship the direction carries meaning, and discarding it would lose
  information.
- **The constant is part of the merge key**, and has to be. 197 (compound pair,
  rule environment) groups in this build hold more than one constant, across 580
  rows; keying on the rule environment alone merges each to one relationship and
  loses 383 rows with nothing raised. ``MERGE_KEY_PROPERTIES`` therefore gains
  ``rule_environment_key`` and ``constant``. The written count was verified in
  Neo4j at 264,432, equal to the ``pair`` row count and to
  ``sum(IS_MMP_OF.context_count)``.
- ``MEASURED_PAIR`` carries ``documents`` but takes no ``document_key``: a pair
  row is a fact about two structures and a transformation, the same fact
  whichever document measured it, so a second document's load accumulates onto
  the same relationship. Rule *statistics* differ because a statistic is
  computed over a document set.
- One index is created, on ``MEASURED_PAIR(rule_environment_key)``. Measured on
  this build: a lookup by rule environment took 203 ms and 528,865 dbHits
  unindexed against 1.8 ms and 20 indexed, the index building in 1.4 s. The
  anchored "what changed between a and b" query is served by the
  ``Compound.public_id`` constraint and needs no relationship index, so no
  composite including ``constant`` is created; ``radius`` holds six values over
  the whole set and is not indexed either.
- Radii are unaffected: one rule environment per radius, 0 to 5, remains one
  relationship per radius -- 44,072 at each in this build -- and nothing is
  aggregated.
- ``graph_summary`` now takes its relationship types from the spec instead of a
  hand-written list. The list had been written by hand, and adding
  ``MEASURED_PAIR`` to the spec left it out, so a run loaded 264,432
  relationships and then reported a graph holding none of them.
- The per-pair property **deltas** are not included. They need mmpdb's
  ``compound_property`` table, which the pipeline does not query, and are
  separately planned work; ``MEASURED_PAIR`` is the relationship they will live
  on.

Matched pairs are undirected
----------------------------

- ``IS_MMP_OF`` now holds exactly one relationship per *unordered* pair of
  compounds, and is documented as undirected in meaning: ``-[:IS_MMP_OF]-`` is
  the only correct form.
- ``get_compound_compound_edges`` previously selected ``DISTINCT`` on
  ``compound1_id`` and ``compound2_id`` as mmpdb stores them. That order comes
  from mmpdb's canonicalisation of the *rule* -- from-fragment to to-fragment
  -- not from any asymmetry between the two compounds, so the exported
  direction was an artefact. In the database built from CHEMBL3301361 it gave
  24,036 ordered pairs, 18,926 of them stored in one direction only and 5,110
  with the reverse stored as well, against 21,481 unordered pairs.
- **The consequence was a silent under-report.** Compound ``482192`` is
  ``compound1_id`` for 4 of its pairs and ``compound2_id`` for 9, over 12
  distinct partners, so the natural query
  ``MATCH (c:Compound {public_id:'482192'})-[:IS_MMP_OF]->(x) RETURN x``
  returned 4 of 12 with no error and nothing in the result to say rows were
  missing. The same pair of compounds could also carry two relationships.
- The two ``public_id`` values are ordered **lexicographically**, under
  SQLite's default ``BINARY`` collation -- the collation the column carries,
  mmpdb leaving its ``$COLLATE$`` placeholder empty for SQLite. Not numerically:
  ``public_id`` is ``VARCHAR(255)``, and a ChEMBL-derived build happens to write
  a molregno into it but nothing in mmpdb requires that, so a ``CAST`` would
  collapse every non-numeric id to 0 and order those arbitrarily. What the
  convention has to be is total and stable, so that the loader's ``MERGE``
  reaches the same relationship on every re-run; which compound lands at
  ``start_id`` carries no chemical meaning.
- New ``context_count`` property: the number of mmpdb ``pair`` rows the
  relationship stands for, summed over both collapsed directions, so the
  collapse is visible on the edge rather than hidden by it. Across the
  CHEMBL3301361 build the counts sum to 264,432 -- the ``pair`` row count --
  with a maximum of 318 on a single edge.
- ``context_count`` says how many contexts there were, not what they were. The
  identity of each -- which transformation, in which environment, against which
  constant -- is discarded by the grouping and cannot be recovered from the
  relationship, so "what changed between these two compounds?" is still not
  answerable from the graph. It is ``SET`` on merge rather than accumulated, so
  in a graph built from several documents it describes the build that last
  wrote the edge; the ``documents`` list is accumulated as before, so provenance
  stays complete. Both limits are stated in ``README.rst``.
- **The one-relationship-per-pair guarantee is about a graph built by this
  release.** Loading this export over a graph an earlier version built leaves
  the stale reverse relationship beside the canonical one, because
  ``edge_query()`` MERGEs a directed pattern and cannot match it: verified on a
  live server, seeding ``b -> a`` and loading ``a -> b`` gave two relationships
  for one partner, only one with a ``context_count``. ``README.rst`` and
  ``docs/index.rst`` say so, recommend ``DISTINCT`` for partner lookups and
  ``count(DISTINCT x)`` for degree, give the query that counts the affected
  pairs. On totals it says what actually goes wrong: Cypher's aggregations
  ignore nulls, so a stale relationship does not corrupt a sum (``[3, null]``
  sums to 3); what does is an undirected match, which traverses each
  relationship from both ends and doubles the total (6 against 3, measured),
  a pair the export never wrote contributing no count at all, and overlapping
  loads keeping only the latest count per pair. To match the ``pair`` row count,
  load one export into an empty graph and sum over a directed match.
- The collapse loses no document provenance: ``IS_MMP_OF`` is attributed from
  the union of its two endpoints' documents (``mmp_kg.utils.provenance``), and a
  union is symmetric, so the reciprocal rows contributed nothing the surviving
  row does not.

Fixed
-----

- **A missing cell of an accumulating property no longer clears the stored
  list.** ``_accumulate()`` now coalesces ``row.<prop>`` as well as
  ``r.<prop>``. Without it a null cell made the whole expression null --
  ``[d IN null WHERE ...]`` is null and ``[] + null`` is null -- so the ``SET``
  removed the documents the relationship already held. Verified on a live
  server: a relationship holding ``['A']`` came back with none. Reachable
  wherever an attributed frame is concatenated with an unattributed one, and it
  affected every accumulating property on every relationship type:
  ``IS_MMP_OF``, ``IS_FRAGMENT_OF``, ``IS_IN_ENVIRONMENT`` and
  ``MMP_RULE_ENVIRONMENT`` all carry ``documents``.

The environment hierarchy
-------------------------

- mmpdb's chemical environments now form a traversable hierarchy in the graph.
  ``environment_fingerprint.parent_smarts`` -- the next environment outwards in
  the containment hierarchy -- was already exported and loaded, but only as a
  string property on the ``Environment`` node, so "give me this environment's
  more general context" was a string comparison in application code rather than
  one hop in Cypher.
- New ``HAS_PARENT_ENVIRONMENT`` relationship, ``Environment`` ->
  ``Environment``, pointing from the specific environment to the general one.
  The direction is documented in ``README.rst`` with the Cypher for walking it
  both ways, and with a worked radius back-off -- the fall-back from a specific
  environment to a more general one that ``mmpdb predict`` performs, and the
  baseline a model trained on this graph has to beat. That query names a
  ``document_key`` on both the starting statistic and the backed-off ones, so
  that an accumulated graph does not mix two builds' statistics, and pins step
  zero to the starting relationship itself, because an environment used at
  several radii matches its own ``environment_smarts`` at every one of them.
- ``parent_smarts`` stays on the node. The relationship is additional, not a
  replacement.
- New ``get_environment_parent_edges`` query, which exports an edge only where
  both ends are ``Environment`` nodes. ``edge_query()`` MATCHes both endpoints
  before its ``MERGE`` and drops a row naming a missing one without raising,
  while ``load_frames()`` counts rows *sent*, so an unfiltered export would
  have lost rows with no error and no log line. Two filters: mmpdb stores a
  root's parent as the empty string, which is no environment at all, and
  ``get_environment_nodes`` keeps only the fingerprints some ``rule_environment``
  uses, so a parent outside that set is not a node.
- New ``get_environment_parent_gaps`` query and
  ``report_environment_parent_gaps()``, which log how many children name a
  parent that is not a node. Nothing in mmpdb's schema guarantees a parent is
  used by a rule environment, so the gap is counted on every export rather than
  assumed to be zero. A build from one ChEMBL document has produced none so
  far.
- Both hierarchy queries filter the used fingerprints once, in a shared
  ``WITH`` clause, rather than testing membership inside the join. SQLite
  re-checks such a test for every candidate parent of every child, which is
  quadratic: on the 15,198-environment database built from CHEMBL3301361 the
  edge export took 7.2 s against 0.1 s for the present form, for identical
  rows, and the gap query 3.2 s against 0.06 s. The gap query is also DISTINCT
  on the pair, so a SMARTS mmpdb records twice counts as one missing edge
  rather than two.
- ``_required_tables()`` subtracts the names a query binds in its own ``WITH``
  clause. It derives the validation list by scraping ``FROM`` and ``JOIN``,
  which cannot otherwise tell a table from a name the query just defined, and a
  common table expression counted as a table is one no mmpdb database has --
  every build would then fail validation as "not an mmpdb one".
- **Test for a root on ``parent_smarts = ''``, not on the absence of an
  outgoing relationship.** The two differ: an environment whose parent is not
  in the graph has no outgoing relationship either, and nor does any
  ``Environment`` loaded before this release. Counting those as roots reports
  them as radius-0 contexts and, in a depth query, as depth 0. ``README.rst``
  gives the corrected root, gap and depth queries.
- ``graph_summary()`` counts ``HAS_PARENT_ENVIRONMENT``, so the run summary
  reports it beside the other relationship types.
- ``HAS_PARENT_ENVIRONMENT`` carries no ``documents`` list. Containment is a
  fact about mmpdb's environments, true whatever document the build covered, so
  attributing it to one would be an invention; document-scoped analysis reaches
  the hierarchy through the ``Environment`` nodes at its ends, which do carry
  provenance.
- No index or constraint was added. A variable-length traversal anchors on
  ``(:Environment {smarts: ...})``, which the existing
  ``environment_smarts_unique`` constraint already indexes; the expansion walks
  the relationship store and is not something an index participates in. Chains
  are at most five steps, with one parent per environment.
- ``radius`` was **not** added to ``Environment``, and no test asserts a
  one-radius step between parent and child. A fingerprint can be used at
  several radii -- a bromine substituent has nothing further to enclose, so its
  environment stops growing and the same SMARTS serves radii 1 to 5 -- so
  radius is a property of the *rule environment* and stays on
  ``MMP_RULE_ENVIRONMENT``, and a parent is one step out in containment rather
  than one step down in radius. Depth in the parent chain is the invariant the
  tests check.

Document provenance
-------------------

- The ChEMBL document(s) a measurement came from now reach Neo4j. They were
  resolved in ``build_graph()`` and recorded in the mmpdb dataset title, but
  were passed to neither the export nor the loader, so an accumulated graph
  could not be split by document again -- and because two documents containing
  the same assay can calibrate or design it differently, blending them was a
  silent loss.
- New ``Document`` node, keyed on ``chembl_id``, with ``MEASURED_IN`` from
  ``Compound`` and ``DERIVED_FROM`` from ``Fragment`` and ``Environment``.
  Nodes are deliberately shared between documents -- a compound measured in two
  documents is one node -- so a scalar property on the node would have been
  overwritten by whichever document loaded second; a relationship to a document
  node lets a node belong to any number of them.
- Every relationship between graph elements carries ``documents``, the list of
  ChEMBL document ids it came from, appended to on each load rather than
  replaced, so a second document adds to the list instead of erasing the first.
  ``MEASURED_IN`` and ``DERIVED_FROM`` need no such list, their endpoint being
  the document itself.
- ``MMP_RULE_ENVIRONMENT`` is now merged on ``rule_key`` **and**
  ``document_key``, the build's document set as one sorted ``+``-separated
  scalar. ``mmpdb index`` computes a rule statistic over every pair in the
  build that has a value for the property, so a statistic from a build covering
  two documents is a joint statistic; keyed on ``rule_key`` alone, rebuilding
  ``{A, B}`` into a graph already holding ``A`` replaced A's figures with the
  joint ones. Both now coexist. Loading documents one at a time, as usual, adds
  no relationships at all, because their rule keys are already disjoint.
- Attribution is as precise as the data allows: a compound's documents come
  from the assays it was measured in, a fragment's from the compounds it is a
  fragment of, an environment's from the fragments in it, and a rule
  statistic's is the build's whole document set.
- ``assay_compounds_for_assay_ids`` returns ``doc_id``, and
  ``fetch_assay_data()`` maps it to the canonical ``document_chembl_id``; the
  dump's integer ``doc_id`` is local to that dump and does not reach the graph.
- New uniqueness constraint on ``Document.chembl_id``, a composite index on
  ``(r.rule_key, r.document_key)`` for the merge, and an index on
  ``r.document_key`` for restricting an analysis to one document.
- Fixed: a relationship property holding a list raised
  ``ValueError: The truth value of an array ... is ambiguous`` in
  ``_batches()``, because ``pd.isna()`` of a list is element-wise. A
  single-element list happened to work, so this only affected a build covering
  more than one document.
- A row loaded without a ``document_key`` column -- an export from before this
  change, or a build whose provenance could not be verified -- is keyed as
  ``(unattributed)`` instead of merging on ``rule_key`` alone. Merging on
  ``rule_key`` alone matches every attributed copy of that rule at once, so a
  single ``SET`` would have overwritten all of them while leaving their
  ``document_key`` labels in place, i.e. a legacy load could silently replace
  every document's figures. Unattributed statistics now sit beside the
  attributed ones instead.
- An mmpdb reused with ``--skip-mmpdb --force-reuse`` is attributed only if its
  provenance digest verifies. ``--force-reuse`` downgrades a digest mismatch to
  a warning, and the export is now left with no document provenance at all --
  no ``Document`` node, no provenance relationships, ``documents: []`` and
  ``document_key: null`` -- because the database may have been built from other
  documents entirely, and labelling it with the requested ones would assert
  something false. The run summary reports ``provenance_verified`` and the
  ``requested_documents``.
- Provenance is attributed from the start element of a directed membership
  relationship, not from both endpoints. ``IS_FRAGMENT_OF`` takes the
  compound's documents and ``IS_IN_ENVIRONMENT`` the fragment's; a union of
  both endpoints let a fragment shared between two documents attribute a
  single-document compound's edge to both. ``IS_MMP_OF`` still takes the union,
  both of its endpoints being measured compounds.
- A CSV export (``write_csv``) that attributes nothing now writes header-only
  provenance CSVs instead of omitting them. Omitted, an earlier attributed
  export's ``get_document_nodes.csv`` and ``*_document_edges.csv`` stayed in
  the directory beside the new graph CSVs, so a reader would associate the new
  graph with documents it was never attributed to. Affects an export without
  ``documents``, one whose document set turned out empty, and a forced
  mismatch following an attributed export.
- Nothing previously in the graph is removed and no existing property changes
  meaning. Relationships written before this change carry no ``document_key``
  at all; they are left alone, and ``WHERE r.document_key IS NULL`` finds them.
- The mmpdb build is untouched, so ``PROVENANCE_VERSION`` is unchanged and
  ``--skip-mmpdb`` still accepts a database built by the previous version.

Property scales
---------------

- Each assay is now written on up to three scales, which mmpdb indexes as
  separate properties: ``raw`` (the ChEMBL value, unchanged), ``log`` (log10
  for positive concentrations and rates, logit for bounded percentages, and
  omitted where the quantity is already logarithmic) and ``z`` (the ``log``
  scale standardised, so a rule's ``avg`` is an effect size comparable between
  properties). Previously every property was indexed on its raw ChEMBL scale,
  so the arithmetic mean of a transformation's paired differences was taken on
  scales where it is not a usable summary -- solubility in nM, clearance in
  mL/min/g, plasma binding as a percentage -- and any query ranking by the
  change itself was decided by whichever property had the largest numbers.
- ``MMP_RULE_ENVIRONMENT`` relationships carry ``base_property`` and ``scale``
  alongside ``property_name``, so the graph can be filtered by scale without
  matching name suffixes in Cypher.
- New ``--property-scale`` option and ``MMPKG_PROPERTY_SCALES`` setting;
  ``--property-scale raw`` reproduces the previous single-scale output. A set
  of scales that would leave no property column at all -- ``log`` alone on a
  dataset of nothing but logD and pKa, or ``z`` alone where no property varies
  -- is reported before the build, instead of writing a file of compound ids
  that ``mmpdb index`` exits non-zero on.
- ``MMPKG_PROPERTY_TRANSFORMS`` overrides the transform chosen for a property.
  Its keys are matched on the sanitised property name, so an override may be
  written with the assay label as ChEMBL reads it ("3301364 Solubility nM
  none", as in ``.env.example``) or as the properties file spells it
  ("3301364_Solubility_nM_none"); one that matches no property in the build is
  logged rather than silently ignored.
- A quantity whose reported type or units name a concentration, a rate or
  another positive-definite measurement is put on a log scale whatever its
  values hold, so a single reported zero -- a result below the limit of
  detection -- no longer takes the whole column off its scale. The zero itself
  is dropped, as a value with no logarithm.
- The analysis notebook works on one scale at a time, chosen in a cell of its
  own: the fragment-fragment GDS projections are built with Cypher so they
  hold each transformation once rather than once per scale, and the
  cross-property ranking selects the ``z`` scale, falling back to ``raw`` for a
  graph built with ``--property-scale raw``.
- The transform, centre and spread used for every column are written to
  ``property_scaling.json`` beside the properties file, so the ``z``
  standardisation can be refitted on a training split rather than, as written,
  over every compound in the build.
- A property that is constant to within floating-point error gets no ``z``
  column. Three measurements of 0.1 have a sample standard deviation of
  1.7e-17, which passed a test for exactly zero and was divided by, writing
  three identical z scores of -0.82 that looked like data. The test is now
  relative to the property's own magnitude, so a quantity that is genuinely
  small is still standardised.
- The provenance digest covers the scales and any transform overrides, so
  ``--skip-mmpdb`` no longer reuses a database built with different properties.
  ``PROVENANCE_VERSION`` is 5: the same recorded inputs produce different
  properties than they did at version 4, which left a concentration column
  holding a zero unscaled, so a version 4 database is refused for reuse. The
  version is also recorded as a ``version=`` field in the mmpdb title, which
  lets the refusal say that the version is why rather than blaming a change in
  the source data.

Test fixture builder
--------------------

- ``tools/build_test_fixture.py`` retries each request. A page cut short in
  transit (``IncompleteRead``, or a body ending inside a multibyte character),
  a dropped connection, or one of the HTTP 500 bursts the EBI API produces is
  now retried with backoff instead of failing the build. This is what had been breaking CI: the ``fixture`` job failed on
  every attempt, and because the test matrix depends on it, the whole suite was
  skipped rather than run.
- Pages are 200 rows rather than 1000. The large responses were routinely
  truncated in transit -- the CI failure was ``IncompleteRead(253887 bytes
  read, 1300800 more expected)`` -- and a smaller page arrives intact.
  ``--page-size`` and ``--retries`` expose both.
- Paging no longer stops early on a short page. It previously returned whatever
  it had, which produced a fixture smaller than the dataset and a test suite
  that passed against it; it now reports how many rows are missing and fails.
  A result that is genuinely empty is still accepted as complete.
- Rows served twice by overlapping paging are no longer counted twice. Rows
  that carry no identifier at all are kept, since they cannot be told apart.
- A total that changes between pages is refused rather than overwritten: a
  release part-way through a fetch would otherwise mix two datasets.
- Activities keep ChEMBL's own ``activity_id`` rather than being numbered from
  one, so a measurement carries the same key whatever order the API paged it
  in, matching how ``molregno`` and ``assay_id`` are already handled. A payload
  with no identifiers at all is numbered as before; one where only some rows
  carry an identifier is refused, because numbering would replace the real
  ones.
- The database is built in a temporary file and moved into place only once it
  is complete, so a failure part-way through cannot leave a partial fixture
  where the tests, or a CI cache, would take it for a good one.
- ``tests/test_fixture_builder.py`` covers the above; the builder previously
  had no tests.
- CI checks the built fixture is usable before publishing it, and the
  ``fixture`` job has a 30-minute timeout.
- **A graph loaded before this change is brought up to the convention for the
  pairs each load writes**, rather than gaining a second relationship beside each
  stale one. ``edge_query()`` MERGEs a *directed* pattern, so a pair the graph
  already holds the other way round is not matched and the canonical
  relationship would be created beside it: four relationships for two partners
  where there had been three, the stale ones with no ``context_count``, and the
  documented undirected lookup returning each partner twice.
- New ``canonical_pair_frame()`` orders and groups the rows the loader is
  *given*, unioning ``documents``. The export query already does this, so for a
  frame this pipeline produced it changes nothing; the loader repeats it because
  the loader is what must not create a duplicate, and a frame from a CSV an older
  version wrote holds mmpdb's order -- those rows passed to a directed ``MERGE``
  recreate both relationships, on the second load even for a reverse-only row.
  ``context_count`` is summed only where every row of a group has one, and left
  empty where only some do, rather than invented by reading the others as zero.
- New ``normalise_pair_direction()`` then moves any relationship the graph holds
  the other way round *for those pairs* onto the canonical direction, folding it
  into the relationship already there where there is one. **Scoped to the rows
  the load writes**, both endpoints looked up by key: a load reads and writes no
  pair it was not given, so running the suite -- or any load -- cannot rewrite
  relationships belonging to unrelated data, which a graph-wide ``MATCH`` did.
  It runs after the missing/empty check and immediately before the pair rows are
  written, not up front on the strength of the spec, which names the
  relationship whatever the export holds. Idempotent, and it logs how many it
  moved.
- The endpoints are ordered by comparing them as text but written back with the
  type they arrived with. Casting them retyped only those two columns while the
  node frame kept its own dtype, so replaying both exports through a default
  ``pd.read_csv`` -- integers in each -- made the directed ``MATCH`` look up
  ``'10'`` against a node stored as ``10``: 0 of 2 pairs reached the graph, and
  the load reported both as written. ``README.rst`` recommends an explicit
  string dtype at read time, which also keeps a leading zero.
- A pair no load covers keeps whichever direction it was stored in, so
  ``start_id <= end_id`` is a property of the export and not an invariant of an
  accumulated graph, which ``README.rst`` says plainly. **One relationship per
  unordered pair is therefore a guarantee about a graph built by this release,
  not about every pair in one carried over from an earlier version:** a pair an
  earlier version stored in both directions and that no load has covered still
  has two relationships, and the undirected lookup returns that partner twice.
  ``README.rst`` and ``docs/index.rst`` now say so, recommend ``DISTINCT`` for
  partner lookups and ``count(DISTINCT x)`` for degree until every affected
  document has been reloaded, and give the Cypher that counts the pairs still in
  that state.
- **A property conflict is refused, not resolved.** Folding a reciprocal pair
  keeps every property, not only the ones this pipeline writes. Where both
  relationships carry the same property with *different* values there is no way
  to know which to keep, and ``SET c += properties(r)`` followed by ``DELETE``
  would overwrite one and destroy the evidence. New
  ``ConflictingPairProperties`` is raised, with the property and both values
  named. ``documents`` is exempt, the union being its policy. The same holds for
  two incoming rows for one pair that disagree on a property: they are refused
  with the pair, property and both values named, rather than folded to a null --
  which is not an absence to the write that follows but ``SET r.property =
  null``, removing whatever the graph held.
- **Nothing is written before that refusal.** The conflict check is read-only
  and now runs over every batch, and over every pair frame, before the load's
  first write -- before ``create_constraints`` and before the first node. Each
  statement the driver sends is its own auto-commit transaction and no
  transaction could span a migration of this size, so checking a batch and then
  migrating it left the batches before a conflict committed while the exception
  said nothing had been written, and ``load_frames`` had already updated nodes.
  Split out as ``check_pair_property_conflicts()``.
- **``context_count`` is coerced to a nullable integer, or refused.** Read back
  from CSV the counts are text, and ``sum()`` over text concatenates rather than
  adds: 2 and 3 gave ``'23'``. A single row skipped the grouping altogether and
  reached Neo4j as a string, so the property was stored as text and every
  comparison and aggregation over it in the documented queries silently did the
  wrong thing. A value that is not a number raises new
  ``UnreadableContextCount``. A frame the export itself produced is already
  numeric and is left untouched.
- Being numeric is not by itself being a count, so the *values* are checked on
  both paths and not only on the one that arrived as text: 1.5 and 2.0 summed
  to 3.5, -1.0 passed through unchanged, ``True`` and ``False`` became 1 and 0,
  and the string ``'1.5'`` reached ``astype("Int64")`` and raised a bare
  ``TypeError`` about casting rather than naming the data. A fractional,
  negative, infinite or boolean value is now ``UnreadableContextCount`` with
  the cell and its row number; an empty cell stays an absence.
- The offending cell is located by position rather than by index label.
  ``idxmax`` returns the label, so a frame indexed ``['x','y','z']`` raised
  ``ValueError: invalid literal for int() with base 10: 'z'`` instead of the
  real error, and on the repeated index ``concat`` produces, looking the label
  up returned every matching cell and printed them all as the value.
- **The exclusive-writer assumption is documented** rather than implied. The
  check is a guarantee about a load -- it reads every pair before writing any,
  so it cannot half-migrate on a conflict already present -- not a lock on those
  pairs, which Neo4j could only give in a transaction spanning the whole
  migration. A conflict introduced between the check and the migration is caught
  by the second check, after nodes have been written, or folded unseen. The
  message now says "nothing has been written" only for the check that runs
  before the load's first write.
- **A list property that arrived as text is refused** rather than read as an
  absence. ``to_csv`` writes a list's ``repr`` and ``read_csv`` gives back the
  string ``"['CHEMBL3301361']"``; the union saw neither list nor tuple and wrote
  an empty list over the provenance, and a string that reached Cypher untouched
  is a type error in the list append. New ``UnreadableListProperty`` names the
  column and the cell and suggests ``ast.literal_eval``. Checked before the
  early return for a frame with no duplicate pairs, which skipped the fold
  entirely.
- It cannot invent a ``context_count`` for a pair the current build does not
  cover -- the count was never recorded and cannot be recovered from the graph
  -- so those relationships carry none and the log says how many. Rebuilding the
  documents concerned gives them one; no rebuild is needed for the direction.
- A row whose two compound ids are equal is left out of the normalisation: its
  "reverse" is the relationship it names, which would be merged with itself and
  then deleted. mmpdb pairs two different compounds, so its own exports hold no
  such row, but a caller passing frames of its own can.

Property deltas: what the transformation did to the measurement
---------------------------------------------------------------

- New relationship ``(:Compound)-[:PROPERTY_DELTA]->(:Compound)``, one per
  (matched pair, property, document set), carrying ``base_property``, ``scale``,
  ``delta``, ``property_name`` and ``document_key``. In the database built from
  CHEMBL3301361 that is 53,599 relationships over 17,089 of the 21,481 matched
  pairs, verified in the graph rather than taken from the loader's report.
- ``get_compound_property_delta_edges`` in ``mmp_kg.connectors.mmpdb_sql`` joins
  ``compound_property`` to itself over the two compounds of a ``pair`` row, one
  row per property both compounds were measured for. A value-by-value
  cross-check of the loaded relationships against that query returns 53,599 rows
  on each side, identical.
- **The direction is canonical, not mmpdb's.** The two ``public_id`` values are
  compared as strings and the lower one leads, as for ``IS_MMP_OF``, and
  ``delta`` is the head's value minus the tail's. A delta belongs to the
  unordered pair; mmpdb's direction belongs to a ``pair`` row, of which one pair
  has several. ``MEASURED_PAIR`` keeps mmpdb's direction and is unaffected.
- **The deltas are deliberately not on** ``MEASURED_PAIR``. That relationship
  exists per rule environment, constant and radius -- 264,432 of them for 21,481
  pairs -- and a delta varies with none of the three. Writing it there would
  store 753,054 values in place of 53,599, each repeated 14 times over on
  average, and leave every read to de-duplicate first.
- Keyed on ``property_name`` and ``document_key`` as well as its endpoints, so
  one pair's several properties are several relationships and a rebuild replaces
  a value rather than adding a second. The merge key comes from the spec entry
  rather than the loader's global ``MERGE_KEY_PROPERTIES``, which would have
  changed ``MMP_RULE_ENVIRONMENT``'s key as well.
- A delta carrying no provenance at all takes the reserved ``(unattributed)``
  key, as a statistic does, so it cannot merge into an attributed one. Which
  relationships that applies to is declared rather than inferred from a
  ``rule_key`` column, which a delta does not have:
  ``provenance.DOCUMENT_KEYED_QUERIES`` for the export's own provenance, and
  ``provenance.DOCUMENT_KEYED_TYPES`` for the loader's fallback. The loader
  keys that fallback on the relationship **type**, with the old ``rule_key``
  test kept beside it, because ``load_frames(spec=...)`` takes a frame under
  any query name the caller likes -- an aliased frame writing ``PROPERTY_DELTA``
  or ``MMP_RULE_ENVIRONMENT`` is the same relationship in the graph, and keyed
  on its endpoints alone an unattributed row of it replaced both builds' values
  (verified: two attributed builds came back as one relationship holding the
  unattributed number).
- An **ambiguous source measurement is refused before the export writes
  anything**. mmpdb indexes ``(compound_id, property_name_id)`` on
  ``compound_property`` without making it unique, so a database loaded by other
  means can hold two values for one key: a compound at 2.5 and 4.5 against its
  partner's 3.5 exports both -1.0 and +1.0 for the same (pair, property,
  document set), the second ``SET`` replaces the first, and the loader counts
  both as written because both rows matched their endpoints.
  ``require_unique_measurements`` raises ``DuplicateMeasurement`` naming the
  compound, the property and the range, and chooses between the values for
  nobody. It runs for the delta export as well as the measurement export,
  including a spec holding the deltas alone. This build: 19,284 rows, 19,284
  distinct keys.
- **A relationship's required merge keys are now required**, present and
  non-null, before the first write (``MissingMergeKey``). They used to be
  filtered by the frame's own columns, which silently narrowed the pattern: a
  delta frame with no ``property_name`` merged on ``document_key`` and the
  endpoints alone, collapsing a pair's properties into one relationship, and
  reported a complete load because every input row matched its endpoints
  (verified: 2 input rows reported written, 1 relationship in the graph holding
  the later value).
- Which keys those are is resolved from the **relationship type**
  (``TYPE_MERGE_KEYS``) as well as from the spec entry's ``merge_keys``. A
  caller's spec writing ``PROPERTY_DELTA`` without declaring any fell back to
  the filtered default -- ``document_key`` alone for a delta frame -- so a
  complete two-property frame lost one of them (verified: 2 reported written,
  the second property's delta the only one held). The type is what the graph
  sees, so a spec cannot route around it. The default
  ``MERGE_KEY_PROPERTIES`` stays filtered by the frame's columns, being a list
  for every relationship type at once.
- The statistic-versus-delta headline counts **statistics, not categories**. One
  statistic differing in both ``count`` and ``avg`` was added twice, reporting
  "2 of 1 rule statistics do not agree"; the count is now the union of the two
  masks plus the statistics with no deltas at all, with the category totals kept
  in the parenthetical, and ``report_statistic_delta_agreement`` returns the
  union as ``disagreeing``.
- 4,392 of the 21,481 matched pairs (20.4%) share no measured property and so
  carry no delta. ``report_pairs_without_deltas`` logs that count on every
  export rather than letting it pass unremarked.
- A missing delta is **ambiguous**, and this release does not resolve it.
  ``drop_censored_measurements`` removes ``<``- and ``>``-qualified activities
  before the properties file is written, so a compound can lack a value that was
  measured, only measured as a bound. Nothing in the graph separates "never
  measured" from "censored".
- ``report_statistic_delta_agreement`` cross-checks mmpdb's rule statistics
  against the deltas they were computed over. The two are loaded independently
  -- the statistics from ``rule_environment_statistics``, the deltas from
  ``compound_property`` -- and neither is derived from the other. On this build
  all 674,873 statistics agree: same ``count``, and ``avg`` equal to the mean of
  the deltas to within 1e-9 relative, the largest difference being exactly 0.
  Most are over a single delta (median ``count`` 1, mean 1.12, maximum 261); the
  165 computed over 20 or more agree exactly as well. A disagreement is logged
  as a warning and does not stop the build.
- One index, on ``PROPERTY_DELTA(base_property, scale, delta)``. An unanchored
  lookup by property, scale and threshold cost 143,175 dbHits as a relationship
  type scan and 849 as an index seek; the compound-anchored shape is 644 either
  way, being served by the ``Compound.public_id`` constraint. The index built in
  0.5 s.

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
