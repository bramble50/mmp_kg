# Transformation-recommender evaluation — agent prompts

Prompts for evaluating whether `mmp_kg` can recommend beneficial transformations
for a novel molecule, and whether a combination of the matched-pair statistics
and the GNN is worth building.

Written 2 January 2027, against commit `b167fa2`.

## How to use these

Each numbered file is a standalone prompt for one agent. Give the agent:

1. `00-COMMON-CONTEXT.md` — facts, figures and rules every agent needs.
2. Its own numbered prompt file.

Nothing here depends on a particular agent product, on MCP tools, or on stored
memory. Every figure a prompt relies on is written out in the common context
file. If your agent has the `repo-intel` tool described in `AGENTS.md`, it
should use it; if not, Git search and direct reads are sufficient.

## The dependency that shapes everything

**No predictions files from the earlier experiments survive.** They were not
committed and the container they were produced in is gone. So `00-artefacts`
must run first and alone, and Agents 1–4 are blocked behind it. Only Agent 5
can start immediately.

This is a real cost: a fixture build over five ChEMBL documents plus a graph
load plus three GNN arms across five folds is hours, not minutes, and the
published figures may not reproduce exactly.

| # | Task | Depends on | Database |
|---|---|---|---|
| 00 | Artefact preparation | — | builds it |
| 01 | Oracle ceiling and disagreement census | 00 | no |
| 02 | **Coverage-conditioned re-score** | 00 | no |
| 03 | Discrimination and ranking re-score | 00 | no |
| 04 | Context census and ranking harness | 00 | yes (cached export) |
| 05 | Retrieval path | — | no (test fixture) |
| 06 | Cascade and gate | 01 and 02 both positive | no |

**Start 05 now. Start 00 now. Everything else waits.**

## The question each agent answers

- **01** — Is there headroom for a combination at all? A routed model can only
  beat its best member where the members disagree and a gate could tell which is
  right. Measures the ceiling a perfect gate would reach.
- **02** — On rows where the lookup had nothing to say, does the GNN beat a
  constant? This is the only cell where a graph model could add value over a
  lookup table, and it has never been measured. **If this is negative, a
  transformation recommender has no engine and 04 and 06 are moot.**
- **03** — Are the arms better rankers than their MAE suggests? MAE and ranking
  quality are different functionals; this is the check on whether the regression
  verdict was the wrong measurement.
- **04** — Is within-context ranking evaluable on this build at all, or are
  contexts mostly singletons?
- **05** — Given a novel molecule, what transformations could be applied and what
  does the graph already say about each? The half of a recommender that needs no
  machine learning, and which is currently missing.
- **06** — Does a cascade of lookup → GNN → abstain beat the best single arm?

## Expected outcome

The honest prior, from the evidence already in `docs/index.rst`, is that 02 comes
back negative and the recommender reduces to 05 plus the stored rule statistics.
That is a useful, shippable result. Agents are told not to manufacture a positive
finding, and a negative answer is to be reported plainly.
