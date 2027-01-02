# Common context — read before any task in this series

Give this file to every agent alongside its own numbered prompt. It carries the
facts, figures and rules the task prompts rely on, so that no prompt depends on
stored memory or on a particular agent product.

Everything below was established by earlier work on this repository and is
recorded in `docs/index.rst` unless marked otherwise. Treat it as established
findings, not as suggestions.

---

## 1. What this repository is, and what was already tried

`mmp_kg` builds a Neo4j knowledge graph of matched molecular pairs from ChEMBL,
and is a research vehicle for graph-ML over it, not a maintained product.

A GNN over this graph was trained to predict the property delta of a matched
pair, in three arms, against four baselines. **The result was negative.** From
`docs/index.rst`:

> The graph does not beat the fragment-pair mean on a single endpoint where the
> difference can be told from noise.

It had the lower figure on 22 of 33 endpoints, and on none of the 17 endpoints
with enough independent chemistry to bootstrap was that difference
distinguishable from nought. Where the difference *was* distinguishable it ran
the other way.

**The new question** is different from the one that was answered: not "what is
the delta of this pair" but "given a novel molecule sharing at least one
environment with the training set, which transformations should be
recommended". The evaluation in this series tests whether that reframing is
worth pursuing, and whether a combination of the matched-pair statistics and
the GNN — using whichever is better for the scope of a given prediction — is
worth building.

## 2. The decisive unmeasured cell

The baseline the GNN lost to, `pred_fragment_pair_mean`, is **diluted**. A
training rule was found for only **4,922 of the 16,827** scored rows on the
scaffold split; on the other **11,905** the property mean stood in for it. So
the column the GNN lost to is roughly 71% a constant.

| Rows | The rule mean is | The GNN is |
|---|---|---|
| 4,922 covered (29%) | a real statistic; works on ADME endpoints | measured: does not beat it |
| 11,905 uncovered (71%) | a constant | **never measured separately** |

`src/mmp_kg/ml/report.py` conditions **only the baselines** on coverage, never
the GNN arms. So it is not known whether the graph beats a constant where the
lookup has nothing to say — and that is the only place a graph model could add
value, and the only place a recommender for novel molecules would operate.

The entire headroom of a combination model sits in that cell.

## 3. Published figures, for sanity checks

These come from a five-document build. A fresh build may not reproduce them
exactly — ChEMBL content reachable through the REST API changes, and the
training run is not bit-reproducible. Treat a close match as confirmation and a
**material** difference as something to explain before going further, not as a
reason to stop.

**Scale.** Scaffold split scores 16,827 rows, every held-out row. 50,266
distinct transformations against 9,638 distinct fragments and 17,828 distinct
environment SMARTS. The five-document build holds 1,310,676
`MMP_RULE_ENVIRONMENT` relationships.

**Rows and components per endpoint** (scaffold split, paired rows; the
component count is of the compound-sharing graph, see §5):

| endpoint | rows | components |
|---|---|---|
| `logd7.4\|(unknown)\|(unknown)` | 3,868 | 755 |
| `ic50\|nm\|homo sapiens` | 2,581 | 126 |
| `solubility\|nm\|(unknown)` | 1,909 | 349 |
| `inhibition\|%\|mammarenavirus lassaense` | 1,122 | 9 |
| `ic50\|nm\|rattus norvegicus` | 854 | 80 |
| `ic50\|nm\|mus musculus` | 829 | 30 |
| `ppb\|%\|homo sapiens` | 819 | 261 |
| `permeability\|nm s-1\|(unknown)` | 598 | 65 |
| `solubility\|ug.ml-1\|(unknown)` | 548 | 82 |

17 of 33 endpoints clear a 20-component floor, holding 13,300 rows.

**Where the rule mean works, on covered rows only** (MAE, rule mean against
property mean): `logd7.4` 0.3786 against 0.5588 (n 1,236); `solubility|nm`
0.5741 against 0.6688 (n 610); `ppb|%|homo sapiens` 0.3773 against 0.4190
(n 313). The descriptor GBM on `logd7.4` covered rows is 0.4146.

On every **potency** endpoint the rule mean does *not* beat the property mean.
The reason is structural: those IC50 columns pool several assays against
different targets under one endpoint key, and separate work established that no
pooled endpoint in this build agrees on a curated target. **Potency deltas on
this build are partly target heterogeneity, so a potency recommender is not well
posed regardless of architecture.** Expect the signal, if any, on ADME
endpoints: LogD, solubility, plasma-protein binding, permeability, clearance.

**The published losses** against the diluted column, component-clustered, best
arm, positive meaning the graph arm is worse: `logd7.4` [+0.0293, +0.0903];
`solubility|nm` [+0.0014, +0.0428]. Six endpoints holding 10,358 rows have at
least one arm distinguishably worse; on two of those, holding 5,777 rows, so is
the best arm. **Not one of the 17 endpoints has an interval wholly below nought
for any arm.**

## 4. The noise floor — do not report a fourth decimal as a finding

`tools/run_ml_experiment.py` is **not bit-reproducible from its seed**. Two runs
of identical code at seed 0 agreed to the bit on every baseline column and
differed on all three model columns, on 16,826 of 16,827 rows. Four CPU threads
reduce the scatter-mean in whatever order they finish in, and floating-point
addition is not associative, so the seed fixes the draws and not the sums.

Per endpoint and arm, MAE moves between runs by a median of 0.0010, a 90th
percentile of 0.0048, and at most 0.059 — that maximum on a two-row endpoint. On
the three largest endpoints every arm moves by less than 0.0015.

**So: a gap under about 0.005 on a large endpoint, or 0.05 on a small one, is a
difference between runs rather than between arms.** An interval whose bound sits
within a thousandth of nought can change side between runs even on a large
endpoint. A count of "clear" intervals that rests on small endpoints must not be
quoted from a single run.

## 5. Statistical rules that are not negotiable

**(a) Pair rows are not independent observations.** Every pair built from one
compound carries that compound's measurement error and its fragments into its own
error, so the errors of pairs around a well-measured compound move together. Any
interval must resample **components of the compound-sharing graph** — rows joined
when they name a compound in common, whole components drawn with replacement —
never rows.

The dependence is severe, not marginal: `inhibition|%|mammarenavirus lassaense`
holds 1,122 rows in **9** components. Resampling rows there would count 1,122
fresh observations where there are 9. Switching the unit from rows to components
removed every one of the five endpoints a row-level bootstrap had called a clear
win, and three of the twelve it had called clear losses.

Two further requirements the data forces:
- Weight each resample's mean by the **rows it drew**, not the mean of the
  components' own means, or one row stands in for a hundred.
- Set aside endpoints below **20 components**. A resample over a handful
  resolves nothing, and with components of very unequal size it can come out
  *narrower* than the row-level interval.

`tools/compare_arms.py` already implements all of this with union-find over
`from_id`/`to_id`, 10,000 resamples at seed 0, and reports the component count
beside every comparison. **Reuse it rather than writing a second bootstrap.**
`--cluster rows --min-groups 1` reproduces the discredited row-level resampling
and exists only for comparison.

**(b) Nothing may be tuned on a test split.** The epoch count comes from an inner
validation slice of the *training* folds; every other hyperparameter was fixed in
`DEFAULT_HYPERPARAMETERS` before any test figure was computed. A blend weight,
routing threshold or per-endpoint arm choice has exactly the same status.

**(c) The inner validation slice must be cut the way the outer split cuts.** A
fold's label comes from `mmp_kg.ml.splits`, which assigns every *compound* to one
fold, so a pair whose two compounds sit in different folds is held out in
**neither** and is dropped as the split's cost. Selecting an inner slice by
`fold_of_pairs(split, train) == chosen` keeps every such crossing row in the
inner training rows while one of its compounds appears in the validation slice.
Use `split.label(train, chosen)`, which returns "train"/"test"/neither.

The size of that error, measured on fold 0 of the scaffold split on a target
standardised to variance 1: inner-validation MSE **0.4026** cut the wrong way,
**1.0518** cut properly. The first reads as 60% of variance explained, the second
as none. No test row is involved in either, so nothing in a run's output looks
wrong. Cutting it properly costs the inner boundary's own crossing rows — on fold
0 the inner training rows are 22,117 of the fold's 35,811.

**(d) Never use a stored rule statistic as an input feature.** `avg`, `median`
and `paired_t` on `MMP_RULE_ENVIRONMENT` are computed over every pair of that
environment, the held-out ones included, so feeding one to a model hands it a
share of its own label. `mmp_kg.ml.features.build_features` asserts their
absence. Recompute from training rows with `mmp_kg.ml.leakage`.

**(e) Predictions are in the canonical direction** — the one `PROPERTY_DELTA`'s
arrow and therefore the label is signed in, with the two `public_id` values
compared as strings, lower first. A prediction in the rule's direction would be
wrong on half the pairs and would look merely noisy.

**"Beneficial" is property-specific**: lower is better for clearance and
plasma-protein binding, higher for solubility and permeability, and LogD has a
target range rather than a direction. Write that mapping down explicitly before
computing any benefit or enrichment figure, or half the endpoints will be scored
backwards and still look plausible.

## 6. Column and API reference

**`tools/run_ml_experiment.py` writes** (three GNN arms plus four baselines):

    pred_gnn_assay, pred_gnn_endpoint_with_assay, pred_gnn_endpoint,
    pred_global_mean, pred_fragment_pair_mean,
    pred_global_mean_endpoint, pred_fragment_pair_mean_endpoint

**`tools/run_ml_baselines.py` writes** (a *different* tool, hence a different
file):

    pred_global_mean, pred_fragment_pair_mean,
    pred_descriptor_gbm, pred_mmpdb_predict,
    covered_fragment_pair_mean, covered_pooled_fragment_pair_mean,
    pooled_global_mean, pooled_fragment_pair_mean, pooled_descriptor_gbm

**`covered_fragment_pair_mean` is the coverage mask.** It is the fragment-pair
mean with `fall_back_to_global=False`: NaN on every row where the transformation
was not seen in training at any radius. So
`covered = covered_fragment_pair_mean.notna()` needs no graph and no retraining.

Both tools write `_scored = deltas.join(predictions)[held_out]` to
`<output>.<split>.predictions.csv.gz` with `index=True`. The index is positional
over the export's deltas frame, so **two runs share it only if they ran over one
export**. Join on `(from_id, to_id, property_name, document_key)` instead.

**Useful functions.**
- `mmp_kg.ml.leakage.rule_mean_features` — returns `rule_mean`, `rule_radius`,
  `rule_train_count`, `rule_cutoff`, with NaN where no environment met even a
  cutoff of nought. `DEFAULT_CUTOFFS` is mmpdb's `10,5,0`: the most specific
  environment meeting the cutoff wins, each cutoff tried at every radius before
  the next is considered.
- `mmp_kg.ml.leakage.training_rule_statistics` — rule statistics from training
  pairs alone.
- `mmp_kg.ml.features.unseen_share_of` — share of indices falling in the unseen
  vocabulary slot; the natural confidence signal for a gate.
- `mmp_kg.ml.features.shared_constants` — one row per (pair, constant the two
  compounds share), recovered from `HAS_CONSTANT`. A pair shares more than one
  often enough that they are pooled rather than chosen between.
- `mmp_kg.ml.splits.scaffold_split`, `document_split`, `crossing_report`,
  `assert_no_compound_crosses`, `fold_of_pairs`.
- `mmp_kg.ml.export.export_graph` — the whole export; see §7 on its memory cost.

**The six environment radii (0–5) are stored deliberately and must not be
aggregated or de-duplicated.** Most MMP analysis fixes one radius; the point of
this graph is that analysis can weight across them. The GNN keeps them apart to
the end for that reason. Any census or feature you build should be per radius,
not pooled.

## 7. Environment and build hazards

**No predictions files or graph exports survive from earlier work.** Anything
that needs them must produce them (task 00).

- **No Docker daemon.** Check `java -version` first; OpenJDK 21 was already
  present in earlier sessions. Otherwise `apt-get update && apt-get install -y
  openjdk-21-jre-headless` is enough to run Neo4j Community from the tarball.
- **The full ChEMBL SQLite dump (~5.4 GiB) cannot be downloaded here** — the
  egress proxy aborts multi-GB transfers after a few MB and `curl -C -` only
  creeps forward. Use `tools/build_test_fixture.py`, which builds a
  schema-faithful fixture from the ChEMBL REST API at `www.ebi.ac.uk`.
  `tools/fetch_chembl_dump.sh` is for a local machine, not here.
- Smaller downloads are fine: `dist.neo4j.org` (Neo4j tarball, 158 MB) and
  `graphdatascience.ninja` (GDS zip, 56 MB) both complete.
- Tested against **Neo4j 5.26.0 Community + GDS 2.13.2**, heap kept small
  (2 GB), GDS jar in `plugins/` and
  `dbms.security.procedures.unrestricted=gds.*` in `conf/neo4j.conf`.
- **Fixture build throughput.** Per-request latency at the ChEMBL API is ~30 s
  whatever the page size, so the request *count* dominates. `--page-size 200`
  (the default) took over 90 minutes without finishing for one document;
  `--page-size 1000` finished in about 25. Use `--page-size 1000 --retries 14`.
  A build that long outlives a background command's time limit, so **run it
  detached** (`setsid nohup ... &`) and poll the log — the script writes the
  database only once every row has arrived, so a killed build starts again from
  nothing.
- **Neo4j started by hand does not survive idle periods.** Observed repeatedly:
  `neo4j.log` ends with a clean `Started.` and no error, memory is nearly all
  free, and the process is simply gone — reclaimed between turns. Restart with
  `/opt/neo4j-community-5.26.0/bin/neo4j start`; it answers within ~10 s and
  nothing is lost. **Check Bolt is up before trusting any live-graph figure.**
- **Set `MMPKG_REQUIRE_NEO4J=1`.** It turns an unreachable server into a hard
  error instead of a skip. Without it a run reports green with roughly a third of
  the suite never executed — which quietly invalidated two earlier results. The
  symptom of a dead server is a pile of *errors* at fixture setup, not failures,
  with pytest still exiting 0. Read what skipped with `pytest -rs` rather than
  trusting the count; the only expected skips are `tests/test_safety.py` wanting
  `tests/data/chembl_fixture.db`, which a fresh container does not have.
- **Clearing the graph needs relationships deleted before nodes**, batched:
  `MATCH ()-[r]->() CALL (r) { DELETE r } IN TRANSACTIONS OF 20000 ROWS`, then
  the same for nodes. A batched `DETACH DELETE` is **not** enough at this scale,
  at 10,000 or 1,000 rows alike — detaching a single high-degree node is itself
  too big for the pool.
- **The export holds every frame at once** and the rule-statistics frame is one
  row per rule environment **per property column**, so it scales with the column
  count. Reducing property columns (`tools/load_tabular.py --endpoint`) is the
  only lever that works without code changes. The export's own verification
  queries make it worse: one returns a frame as long as the statistics frame
  while the frames are still held.
- **A null cell in an export frame removes a stored Neo4j property** rather than
  leaving it alone. Relevant to anything that writes back to the graph.
- **Never write a label-wide `DELETE` in a test.** One in a live test destroyed a
  real graph while the test itself passed.

## 8. Repository hazards for parallel work

Several agents may be working on this repository at once.

- **Work on your own branch**, named `claude/<task-slug>-<timestamp>`. Do not
  merge, rebase onto, or cherry-pick from another agent's branch.
- **Put new code in new files wherever possible.** Feature branches here each
  append to the same few places, and when two such branches merge, the closing
  delimiter of a block is shared context — so git resolves the hunk by keeping it
  once and splicing what follows onto what came before. Observed: query constants
  losing their closing `"""`, `session.run(` calls losing `).consume()`, three
  test functions becoming one, an RST heading losing the blank line before it.
  Some of it compiles.
- **Before committing**, run `python -m py_compile` on every file you touched,
  `ruff check`, and scan for duplicate `^def test_` names. Ruff finds a
  duplicated definition as F811 but **not** a spliced one.
- **Running tests in a git worktree of an older commit still exercises the
  working checkout**, so a figure attributed to an older commit may come from the
  current one. Check which code actually ran.
- **Editing a `tools/` script can leave stale bytecode**, so a run may score the
  previous bytes. Clear `__pycache__` when a result looks impossibly unchanged.
- **Do not test a CLI argument guard by calling `main()`** — such a test cannot
  fail within a test's time budget and hangs the suite.
- **The docs CI job has no `ml` extra**, so adding an autodoc reference to a
  module that imports torch will fail a job that is clean locally. A colon in a
  `#:` attribute comment also fails it, and a local rebuild can hide that.
- A red CI mark can appear on a superseded commit with no test having failed —
  check whether the run was cancelled before investigating a failure.

## 9. How to report

Finish with: the question, the figure, its interval and component count, and a
plain verdict in words.

- State separately what you **measured**, what you **estimated**, and what you
  **assumed**.
- Quote no figure you did not compute. Invent no timing, no test result and no
  interval.
- If a step was blocked, name it and say why, rather than working around it
  silently.
- **A negative result is a useful result and is the expected one here.** Do not
  widen a grouping, drop a floor, or switch to row-level resampling until a
  finding appears. If the answer is "no signal", say so.
