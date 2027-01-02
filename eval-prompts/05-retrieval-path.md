# Task 05 — The retrieval path: candidate enumeration for a novel molecule

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

**Depends on nothing. Start immediately**, in parallel with task 00.

## Question

Given a molecule that is not in the graph but shares at least one environment
with it, what transformations could be applied, and what does the graph already
say about each?

This is the half of a transformation recommender that needs no machine learning,
and it is **missing**. `mmp_kg.ml.baselines` wires in `mmpdb predict`, which
scores a pair you already have; nothing enumerates candidates for a single input
structure. mmpdb's own `transform` command does exactly this.

It is also the half most likely to survive the rest of this evaluation. The
existing evidence says the GNN does not beat the matched-pair statistics, and the
statistics *do* work where they have coverage — on LogD, solubility and
plasma-protein binding (§3). A recommender that enumerates candidates and scores
them from stored statistics is defensible and shippable on its own.

## Scope deliberately small

**Build and test this against `tests/data/chembl_fixture.db` or a small fixture
build.** You do not need the five-document graph, and standing up Neo4j would
serialise you behind task 00 for no benefit. Say in your report which fixture you
used and what that does and does not demonstrate.

## Method

1. **Enumerate.** Fragment the input, match its environments against stored rule
   environments, and retrieve applicable transformations using **mmpdb's radius
   back-off** — the same cutoff order as `mmp_kg.ml.leakage.DEFAULT_CUTOFFS`
   (mmpdb's `10,5,0`: each cutoff is tried at every radius before the next is
   considered, and the most specific environment meeting the cutoff wins).

   **Reuse `leakage.rule_mean_features`' back-off logic rather than writing a
   second one.** Two implementations of the same back-off will drift, and the
   drift will be invisible — both will return plausible rules.

2. **Return the evidence, not just the answer.** For each candidate:
   the product structure; the rule environment; **the radius the back-off
   actually settled for**; `rule_train_count`; `rule_cutoff`; the training-only
   rule mean; and the count of contributing pairs. These are the gate signals
   task 06 needs, so return them whether or not you use them yourself.

3. **Cross-check against mmpdb.** Run a sample through `mmpdb transform` on its
   own command line and compare. The enumeration must be mmpdb's, not a
   reimplementation that agrees only with itself. Report the agreement rate and
   investigate any disagreement rather than noting it.

4. **Make abstention first-class.** "No candidate met a cutoff" is a result, not
   an empty list to be padded with low-confidence guesses. A recommender that
   declines most inputs and is right on the rest is a legitimate product; one
   that always answers is not.

## Do not

- **Do not score candidates with a GNN** or fit anything. This task produces
  candidates and the evidence behind them; scoring is a separate decision that
  depends on tasks 01–03.
- **Do not read a stored `avg`, `median` or `paired_t` from the graph** as the
  candidate's score. Those are computed over held-out pairs too (§5(d)). Where
  you want a score for a worked example, recompute from training rows with
  `leakage.training_rule_statistics` and say which rows it came from.
- Do not test the CLI's argument guards by calling `main()` — such a test cannot
  fail inside a test's time budget and hangs the suite (§8).

## Deliverable

A function plus a CLI taking a SMILES and an endpoint; its tests; and a worked
example on a held-out compound showing the candidates and their provenance.

State clearly in your report **what this does not do**: it does not predict, it
does not rank beyond the stored statistics, and its coverage is bounded by the
graph's — on the reference build the rule mean covered only about 29% of held-out
pairs, so expect a high abstention rate and report it as a headline number rather
than a limitation buried at the end.
