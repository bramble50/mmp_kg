# Task 01 — Oracle ceiling and arm-disagreement census

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

Depends on task 00. Runs in parallel with 02, 03 and 05. Needs no database.

## Question

Is there any headroom for a combination model at all?

A blended or routed model can only beat its best single member where the members
**disagree** and where a gate **could tell** which is right. Measure that ceiling
before anyone builds a gate. This is the cheapest decisive test in the series and
should report first.

## Input

The unified predictions file from task 00. Verify its SHA-256 against the summary
before reading a row. If task 00 had to fall back to joining two files, read its
`ARTEFACTS.md` and check it asserted the shared baseline columns agree to the bit
— if it did not, stop and say so.

Abort and report rather than proceeding if the file's build, seed, folds or scale
do not match what `ARTEFACTS.md` records.

## Method

For every held-out row compute the absolute error of each arm against the true
delta: `pred_fragment_pair_mean`, `pred_gnn_assay`,
`pred_gnn_endpoint_with_assay`, `pred_gnn_endpoint`, `pred_descriptor_gbm`,
`pred_global_mean`.

Then, **per endpoint**:

1. **The oracle**: the per-row minimum absolute error over a stated arm set, and
   its gap to the best single arm on the same rows, with a component-clustered
   interval from `tools/compare_arms.py`.

2. **Two arm sets, reported separately.** The oracle over `{pred_fragment_pair_mean,
   best GNN arm}` is the combination actually proposed. The oracle over all arms
   including the GBM is a different and larger claim. Do not merge them into one
   headline.

3. **A disagreement census.** Per endpoint, the distribution of
   `|arm A − arm B|` for the pairs of arms that matter, and the share of rows
   where the two arms' errors straddle nought in opposite directions — that is,
   where routing could actually change the answer. **Arms that predict nearly the
   same thing cannot be routed between, however good the gate.** If the GNN arms
   and the rule mean agree closely on most rows, say so: it would cap the
   combination independently of any gate.

4. **Where the oracle's wins come from.** Split the oracle gap by whether the row
   was covered (`covered_fragment_pair_mean.notna()`). A ceiling that exists only
   on covered rows means something different from one that exists off-coverage —
   the second is the recommender's case, the first is not.

## State the bias plainly

**The oracle selects on the test labels**, so it is an upper bound and not an
estimate of anything achievable. Put that in the headline sentence, not a
footnote. A reader who takes the oracle for a forecast will over-invest by a
wide margin.

## Do not

- Do not resample rows. See §5(a) of the common context.
- Do not report an oracle gap smaller than the noise floor (§4) as headroom.
- Do not tune or fit anything. This task measures a ceiling; it builds no gate.

## Verdict to return

Per endpoint of at least 20 components: **is the oracle gap larger than the
run-to-run noise floor, and does any of it lie off-coverage?**

If the oracle barely beats the best single arm anywhere, the answer to the whole
combination question is no and task 06 must not start. Say that in those words if
it is what you find.
