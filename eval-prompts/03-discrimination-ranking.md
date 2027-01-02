# Task 03 — Discrimination: are the arms better rankers than their MAE suggests?

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

Depends on task 00. Runs in parallel with 01, 02 and 05. Needs no database and no
retraining.

## Question

MAE is dominated by the conditional mean, and most matched-pair deltas are near
nought. So an arm that shrinks hard to the mean scores well on MAE and
discriminates nothing, while an arm with a badly calibrated scale can order
candidates correctly and still lose on MAE. **Ranking quality and mean error are
different functionals.**

The earlier experiment measured only the second. Re-score the existing
predictions as **rankers**. This is the check on whether the negative regression
verdict was simply the wrong measurement for the question being asked.

## Input

The unified predictions file from task 00, digest-verified.

## Fix the benefit direction first

Before computing a single enrichment figure, write down — explicitly, per
endpoint, in your report — which direction of delta counts as beneficial. Lower
is better for clearance and plasma-protein binding; higher for solubility and
permeability; LogD has a target range rather than a direction, so decide and
state how you treat it (a band, or excluded from benefit metrics). Predictions
are in the canonical direction described in §5(e) of the common context, which is
a string ordering of compound ids and carries no chemical meaning.

Get this wrong and half the endpoints score backwards while looking entirely
plausible. It is the most likely way this task produces a confident wrong answer.

## Method

Per endpoint, over held-out rows, for every arm:

1. **Spearman and Kendall** correlation of predicted against true delta.

2. **Sign accuracy** and balanced accuracy on `sign(delta)`, reported beside the
   endpoint's **base rate**. A skewed endpoint makes raw accuracy meaningless.

3. **Top-k enrichment**: among the arm's top k% by predicted benefit, the share
   whose true delta beats a threshold τ, against the endpoint's base rate. Report
   k at 1%, 5% and 10%. State τ **in the property's own units** and justify it
   per endpoint — the targets are scaled back to the property's scale, so a
   single global τ is meaningless across endpoints measured in nM, % and log
   units.

4. **The same metrics for `pred_fragment_pair_mean`, which is the baseline
   ranker.** The rule mean orders candidates by their training rule mean; it is a
   ranker, not just a point predictor, and it is the thing to beat.

   `pred_global_mean` is a **constant**: it has no order, so every tie-break is
   arbitrary and its rank metrics are undefined rather than zero. Do not report a
   win over it. Say which arms you could and could not rank against, and why.

5. **Condition on coverage.** Compute everything separately for
   `covered_fragment_pair_mean.notna()` and its complement, for the reason in §2
   of the common context: off-coverage is where a recommender operates, and
   on-coverage the lookup already answers.

Intervals on rank metrics resample **components**, like everything else. A
bootstrap over rows will make every one of these look significant — see §5(a).

## A caution on what this can and cannot show

A ranking advantage found here would justify reframing the training objective; it
would not by itself establish that a recommender works, because ranking held-out
*measured* pairs is an easier task than ranking *enumerated candidates*, most of
which have no measurement. Task 04 addresses the harder framing. Say which of the
two you measured — you are measuring the easier one.

## Do not

- Do not retrain or refit anything.
- Do not choose τ or k after seeing which value produces a finding. Fix them
  first and report all three values of k whatever they show.

## Verdict to return

**Is there an endpoint where an arm's ranking is distinguishably better than the
rule mean's, even though its MAE is not?** That, and only that, is evidence that
the regression verdict measured the wrong thing. If every arm that loses on MAE
also loses on rank, say so.
