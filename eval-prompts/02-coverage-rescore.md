# Task 02 — Coverage-conditioned re-score of the GNN arms

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

Depends on task 00. Runs in parallel with 01, 03 and 05. Needs no database and no
retraining.

**This is the decisive task in the series.** If it comes back negative, a
transformation recommender built on the GNN has no engine, and tasks 04 and 06
are moot.

## Question

On the held-out rows where the fragment-pair mean had **nothing to say** — no
training rule at any radius, so the baseline fell back to the property mean — do
the GNN arms beat that constant?

This is the only cell where a graph model could add value over a lookup table,
and it is the cell a recommender for novel molecules would operate in. It has
never been measured: `src/mmp_kg/ml/report.py` conditions only the baselines on
coverage, never the GNN arms. See §2 of the common context.

## Input and the mask

The unified predictions file from task 00, digest-verified.

`covered_fragment_pair_mean` is the fragment-pair mean with
`fall_back_to_global=False` — NaN wherever the transformation was unseen in
training at any radius. So:

```python
covered = frame["covered_fragment_pair_mean"].notna()
```

**Sanity-check the mask before using it.** On a five-document scaffold split it
should mark roughly 4,922 of 16,827 scored rows as covered. If task 00 fell back
to a smaller build, that reference does not apply — read its `ARTEFACTS.md` and
say in your report that you had no external check. If the build *is* the
five-document one and your counts differ materially, establish why before going
further.

## Method

Partition the scored rows into covered and uncovered. Within **each** partition,
per endpoint:

1. Compare each GNN arm against **`pred_global_mean`**, not against
   `pred_fragment_pair_mean`.

   This matters and is easy to get wrong. On the uncovered rows
   `pred_fragment_pair_mean` **is** the global mean, so comparing against it
   would pit an arm against a column identical to the one it is being measured
   against on that side of the partition — a comparison of nothing. On the
   covered rows, compare against both: the rule mean is the real baseline there.

2. Component-clustered intervals via `tools/compare_arms.py`, 20-component
   floor. **Recompute the components within each partition** — the covered and
   uncovered rows form different compound-sharing graphs, and an endpoint that
   clears 20 components overall may not clear it in either partition. Report the
   per-partition component count beside every figure, and set aside what does not
   clear the floor rather than quoting it.

3. Do the same for `pred_descriptor_gbm` as the control for "could structure
   alone have done this?". If the GBM beats the GNN off-coverage, the graph is
   not where the signal is, and that is as important a finding as the primary
   one.

## Also: decompose the published loss

The headline negative result is that the best GNN arm lost to the **diluted**
`pred_fragment_pair_mean` on `logd7.4` ([+0.0293, +0.0903], 755 components) and
`solubility|nm` ([+0.0014, +0.0428], 349 components).

Show how much of that loss came from the covered rows and how much from the
uncovered ones. It is possible in principle for the graph to be better than the
constant off-coverage and worse on-coverage; the aggregate figure cannot
distinguish those two and this partition can. Report the decomposition even where
it confirms the aggregate.

## Do not

- Do not retrain anything. The existing predictions answer this question.
- Do not resample rows, and do not drop the component floor to make an endpoint
  reportable.
- Do not pool the two partitions back together for a headline figure. The whole
  point is that they answer different questions.

## Verdict to return

Per endpoint, in plain words: **off-coverage, is any GNN arm distinguishably
better than a constant?**

Then one overall sentence answering whether a transformation recommender built on
this graph has an engine. The prior from the existing evidence is that it does
not. If that is what you find, say it plainly — it is a useful result, it saves
the cost of tasks 04 and 06, and it leaves task 05 as the defensible product.
