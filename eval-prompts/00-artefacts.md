# Task 00 — Artefact preparation

**Read `00-COMMON-CONTEXT.md` first.** Everything in it applies.

Run this task alone. Tasks 01–04 cannot start until it finishes. Task 05 is
independent and can run at the same time.

## Why this exists

No predictions file or graph export from the earlier experiments survives. They
were never committed and the containers are gone. Every comparison in this
series reads artefacts that do not currently exist, so you must produce them.

## What to produce

1. A **graph build** and a **graph export cached to disk** (Parquet or pickle,
   whichever round-trips the frames faithfully), so tasks 01–04 need not re-run
   Cypher or keep Neo4j alive.
2. **One unified predictions file per split**, carrying every arm and the
   coverage mask — see below. This is the most important part of the task.
3. A summary JSON per run, written **after** the predictions it vouches for,
   recording each predictions file's SHA-256.
4. `ARTEFACTS.md` beside the outputs recording: which documents, which assay
   types, which scale, the seed, the fold count, the split names, the commit,
   each file's SHA-256, and the wall-clock cost of each stage.

## Produce one file, not two

`tools/run_ml_experiment.py` and `tools/run_ml_baselines.py` are separate tools
writing separate predictions files. The GNN arms are in one and the descriptor
GBM, `mmpdb predict` and `covered_fragment_pair_mean` are in the other. Joining
those two files is the single largest correctness hazard in this series: a
row-count check does not bind them, and two runs of the same shape differ only in
the numbers — a 301-row file of MAE 0.0332 once passed against a 301-row summary
of MAE 99.

Since everything must be re-run anyway, **remove the hazard at source**. Produce
one predictions frame per split carrying the key columns, the true delta, and
every arm from both tools including `covered_fragment_pair_mean`, by running both
sets of arms over **one export, one split definition, one seed and one fold
assignment**.

Prefer the smallest change that achieves it. Options, in order of preference:

- A new orchestrating script under `tools/` that imports both modules and runs
  their arms over a single export. Leaves both existing tools untouched, which
  is the right choice given other agents are working in parallel.
- Failing that, run both tools with identical `--seed`, `--folds`, split
  selection and scale over the same database, then join on
  `(from_id, to_id, property_name, document_key)` — **not** on the frame index —
  and verify both digests first. If you take this route, assert that the joined
  frame has no unmatched rows on either side and that the two files' shared
  baseline columns (`pred_global_mean`, `pred_fragment_pair_mean`) agree to the
  bit. They are computed identically and are deterministic, so any disagreement
  proves the runs are not joinable. Say in `ARTEFACTS.md` that you took this
  route.

Do not change what any existing arm computes. You are plumbing, not modelling.

## Build scope — a decision you must make and record

The published figures come from a five-document build of assay types A, P, B
and F:

```
create_graph --doc-id CHEMBL3301361 --doc-id CHEMBL3431459 \
    --doc-id CHEMBL5050861 --doc-id CHEMBL1151935 --doc-id CHEMBL4364343 \
    --assay-type A --assay-type P --assay-type B --assay-type F
```

Reproducing it lets tasks 01–04 sanity-check against the published figures in
§3 of the common context, which is worth a lot — a build whose coverage count
is nowhere near 4,922 of 16,827 is a signal that something is wrong, and
without a reference there is no such signal.

But it is expensive, and the export has a memory ceiling that scales with the
property column count. So:

- **Attempt the five-document build first.** Time each stage and report the cost.
- If the export or the load will not fit, **reduce the property columns** via
  `tools/load_tabular.py --endpoint` rather than dropping documents — the
  statistics frame scales with columns, and dropping documents changes the
  chemistry the splits see.
- If you must fall back to the single-document `CHEMBL3301361` build, say so
  prominently in `ARTEFACTS.md` and in your report, and state clearly that the
  published figures are **not** a valid reference for it. The downstream tasks
  then measure their own build with no external check, which is a real loss of
  assurance, not a detail.

Do not silently build something smaller than you attempted.

## Sequence

1. Check `java -version`; install OpenJDK 21 headless only if absent.
2. Fetch and start Neo4j 5.26.0 + GDS 2.13.2 per §7 of the common context. Heap
   2 GB. Export `MMPKG_REQUIRE_NEO4J=1`.
3. Build the ChEMBL fixture with `tools/build_test_fixture.py --page-size 1000
   --retries 14`, **run detached**. Poll the log. It writes the database only
   once every row has arrived, so a killed build restarts from nothing.
4. Load the graph. Verify counts from Neo4j by Cypher, not from the loader's
   report.
5. Export the graph and cache it to disk.
6. Run the arms and write the unified predictions file, then the summary.
7. Verify you can re-read the predictions file and that its digest matches.

Check Bolt is up before each stage that needs it, and restart with
`/opt/neo4j-community-5.26.0/bin/neo4j start` if not — the server gets reclaimed
between idle periods and nothing in the log will say so.

## Deliverable

The artefacts, `ARTEFACTS.md`, and a report giving the wall-clock cost of each
stage so the next run can be planned. Commit the code and `ARTEFACTS.md`; do not
commit multi-hundred-megabyte artefacts to git — say where they are instead, and
note that a cloud container is reclaimed after inactivity, so anything downstream
tasks need should be produced in a session that will still be alive, or stored
somewhere durable.

**State plainly in your report whether the published figures reproduced.** If
coverage on the scaffold split is not in the neighbourhood of 4,922 of 16,827
rows, explain why before anyone builds on the artefacts.
