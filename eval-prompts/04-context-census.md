# Task 04 — Context-group census and a ranking-evaluation harness

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

Depends on task 00 (needs its cached graph export). Runs in parallel with 05.
Worth starting only if task 02 found signal off-coverage — if it did not, report
that and stop.

## Question

The natural form of "which transformation should I make to this molecule" is a
ranking **within a fixed context**: for one shared constant and one endpoint,
order the transformations applied to it. Matched pairs exist precisely to remove
the context's own level from the comparison, so this framing matches both the
data structure and the deployment question.

It is only evaluable if contexts hold more than one *measured* held-out
transformation. **Find out whether this build does, before anyone writes a
ranking head.** A census is cheap; a ranking head fitted on singleton contexts is
weeks wasted.

## Input

The cached graph export from task 00 — you need `scaffolds`, which carries
`HAS_CONSTANT`. If you must re-export, check Bolt is up and set
`MMPKG_REQUIRE_NEO4J=1`; see §7 of the common context for why the server
disappears and how to restart it.

## Method

1. **Grouping.** Use `mmp_kg.ml.features.shared_constants` for (pair, constant)
   rows. A pair shares more than one constant often enough that the GNN pools
   them rather than choosing between them. **Decide and state how you group a
   pair that belongs to several contexts** — assign to all, to the largest, to
   the smallest? It changes every count that follows, so make it explicit rather
   than letting a merge or a groupby decide it silently.

2. **The census.** Per split, the distribution of held-out rows per
   (constant, endpoint) group. Report the count of groups with at least 2, 3, 5
   and 10 rows, and **what share of all scored rows live in groups of at least
   2** — that share is the ceiling on how much of the held-out set a
   within-context ranking metric can even see.

3. **Per radius, not pooled.** Repeat the census grouping by rule environment
   instead of constant, separately at each radius 0–5. The six radii are stored
   deliberately and must not be aggregated; a census pooled across them hides
   exactly the structure the graph was built to expose.

4. **The harness.** A function taking a predictions frame and a grouping,
   returning per-group NDCG, mean reciprocal rank of the best true
   transformation, and pairwise concordance, with component-clustered intervals.
   Unit-test it on a small synthetic frame with a known order, including the
   degenerate cases: a singleton group, a group where every true delta ties, and
   a group where the arm predicts a constant.

   **Put it in a new file**, not inside `tools/compare_arms.py` — other agents
   are working in parallel and appended blocks in this repository splice on
   merge (§8).

## The answer you must be willing to give

**If contexts are mostly singletons, within-context ranking is not evaluable on
this build, and that is the finding.** Say it. Do not widen the grouping — to
scaffold, to endpoint, to "any pair sharing a fragment" — until numbers appear.
A metric computed over a grouping chosen because it produced groups is not
evidence about the grouping that was asked about.

If the census is thin, the useful output is a statement of **what build would be
needed**: how many documents or how much additional supervision would give
contexts of usable size. That is a planning input and worth more than a ranking
figure computed over 40 groups.

## Do not

- Do not train a ranking model. This task measures feasibility and builds the
  measuring instrument; the model is a separate decision that depends on what you
  find.
- Do not aggregate the radii.
- Do not write a live test containing a label-wide `DELETE` (§7).

## Verdict to return

The census tables, the harness with its tests, and a one-line verdict: **is
within-context ranking evaluable on this build at all?**
