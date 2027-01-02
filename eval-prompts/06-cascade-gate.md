# Task 06 — Cascade and gate

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

## Precondition — check this before anything else

**Do not start unless both of the following hold:**

- Task 01 reports an oracle gap larger than the run-to-run noise floor, with at
  least some of it off-coverage.
- Task 02 reports at least one endpoint where a GNN arm is distinguishably better
  than a constant off-coverage.

If either is negative, the cascade reduces to the existing baseline (b) plus
complexity. **Report that and stop.** Do not build it anyway to see.

## Task

Implement **routing, not blending**, as the first form:

    rule mean, where coverage and rule_train_count are adequate
      → GNN, where they are not
        → abstain, otherwise

and evaluate it against the best single arm.

Routing first because it is interpretable, because its gate is a function of
observable quantities rather than a learned thing, and because a learned soft
gate fitted on this much data would be fitting the gate to noise. A blend is a
later step, justified only if routing closes a useful share of task 01's oracle
gap.

## The rule that makes or breaks this

**A routing threshold is a hyperparameter with exactly the same status as the
epoch count, and nothing in this repository is tuned on a test split.**

Fit every threshold on the inner validation slice, cut with
`split.label(train, chosen)` — **not** `fold_of_pairs`. Selecting by held-out
fold leaks compounds across the inner boundary and more than halved the apparent
inner error last time: MSE 0.4026 the wrong way against 1.0518 cut properly, on a
target standardised to variance 1. The first reads as 60% of variance explained,
the second as none, and no test row is involved in either, so nothing in the
output looks wrong. See §5(c) of the common context.

Cutting it properly costs the inner boundary's own crossing rows — on fold 0 of
the scaffold split, 22,117 inner training rows of the fold's 35,811. **That is
the price, and you must quote it.**

## Gate signals — all observable at prediction time

- `rule_radius`, `rule_train_count`, `rule_cutoff` from
  `leakage.rule_mean_features` — how specific an environment the back-off settled
  for, and how much evidence stood behind it.
- `features.unseen_share_of` — how far outside the training vocabulary a pair
  sits.
- Endpoint class: ADME against potency. The evidence already says the rule mean
  works on the first and neither arm works on the second (§3).

**Prefer a gate on two or three of these to a learned one.** Report what each
threshold was fitted to and on how many inner-validation rows.

## Two traps to design against

1. **Choosing the best arm per endpoint across 33 endpoints is multiple
   comparisons**, and only 17 clear the component floor. For the rest the route
   must be **inherited from a class of endpoints**, not fitted per endpoint. A
   per-endpoint route chosen on held-out data is precisely the overfitting the
   earlier work avoided, and it would look like a result.

2. **Report the abstention rate beside the error.** An arm that declines most
   rows and is good on the rest is a legitimate product and a *different claim*
   from one that answers everything. An error figure over an unstated subset is
   not a comparison. Report error and coverage together or neither.

## Do not

- Do not fit a threshold, weight or route on any held-out row.
- Do not report a cascade improvement smaller than the noise floor (§4).
- Do not quote the oracle from task 01 as an achievable figure. It selects on the
  test labels and is an upper bound only.

## Verdict to return

The cascade, its inner-validation fitting, its held-out comparison against the
best single arm with component-clustered intervals, its abstention rate, and an
honest statement of **how much of task 01's oracle gap it actually closed**.

If it closes very little of that gap, the conclusion is that the arms' errors are
not separable by any observable signal — which is a finding about this graph, not
a failure of the implementation, and should be reported as one.
