#!/usr/bin/env python3
"""Rank ChEMBL documents as candidates for expanding an mmp_kg build.

The binding constraint on this graph is the number of matched pairs carrying a
measured property, not the schema. This tool ranks the documents of a ChEMBL
SQLite dump on the criteria that make ``CHEMBL3301361`` -- the AstraZeneca
DMPK/physicochemical deposition the current build uses -- worth building from,
and tests whether two assays measuring the same quantity may be pooled.

Aggregation is impossible through the ChEMBL REST API and
``tools/build_test_fixture.py`` materialises one document at a time, so the
ranking needs the full dump (``tools/fetch_chembl_dump.sh``). The *shape* of
every query here is exercised against ``tests/data/chembl_fixture.db``, which
holds one real document.

Three stages, run separately because their costs differ by orders of
magnitude:

``rank``
    One pass over ``docs``/``assays``/``activities``, grouped by document.
    Criteria 1, 2, 3, 5 and 6. Minutes on the full dump.

``compare``
    For each pair of assays sharing ``(standard_type, standard_units,
    assay_organism)``, the compounds measured in **both** and whether their
    values agree. This is the evidence option (c) -- pool only where
    comparability is demonstrated -- needs, and the overlap counts say whether
    that option is viable at all.

``pairs``
    Criterion 4, measured rather than assumed: fragment each document's
    compounds with mmpdb and count the matched pairs that actually form. A
    document that yields few pairs is worthless here however large it is.
    Minutes to hours per document, so it is run on a shortlist.

Usage::

    python tools/rank_candidate_documents.py rank \\
        --chembl-db /data/chembl/chembl_37.db -o ranking.csv

    python tools/rank_candidate_documents.py compare \\
        --chembl-db /data/chembl/chembl_37.db \\
        --document CHEMBL3301361 --document CHEMBL1234567 -o comparability.csv

    python tools/rank_candidate_documents.py pairs \\
        --chembl-db /data/chembl/chembl_37.db \\
        --document CHEMBL3301361 -o pair_yield.csv
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

# The censoring policy is the repository's, not this tool's: a candidate's
# censoring rate has to be counted the same way the build counts it, or the
# ranking compares two different numbers. See mmp_kg.utils.censoring.
try:
    from mmp_kg.utils.censoring import ABOVE, BELOW
    from mmp_kg.utils.mmpdb_utils import EXACT_RELATIONS, path_identity
except ImportError:  # pragma: no cover - the tool still runs uninstalled
    BELOW = frozenset({"<", "<=", "<<"})
    ABOVE = frozenset({">", ">=", ">>"})
    EXACT_RELATIONS = frozenset({"="})

    def path_identity(path):
        # Device and inode, exactly as mmp_kg.utils.mmpdb_utils does it. A
        # resolved path is not an identity: hard links to one file resolve to
        # different names, so a string comparison would accept a report path
        # that is the input database under another name and truncate it. The
        # fallback has to be as strict as the real thing, or the guard is
        # weaker precisely when the package is not installed.
        resolved = Path(path).expanduser().resolve()
        try:
            info = os.stat(resolved)
        except (OSError, ValueError):
            return ("path", resolved)
        return ("file", info.st_dev, info.st_ino)

#: Bounded relations, as the repository defines them. Note that ``~`` and
#: ``!=`` are *not* here -- they are inexact but not bounds, and counting them as
#: censoring blames censoring for data it did not cost. This is what the
#: *censoring rate* counts.
CENSORING_RELATIONS = tuple(sorted(BELOW | ABOVE))

#: What an *exact* measurement is, which is a narrower question than what a
#: bound is. ``split_censored_measurements`` keeps only ``=`` and a null or
#: empty relation; everything else, ``~`` and ``!=`` included, fails closed and
#: never reaches a property column. The comparability statistics have to use
#: this policy and not the censoring one: a correlation drawn through a ``~``
#: row describes numbers the build never indexed, and the whole purpose of
#: these statistics is to say whether the *build's* measurements agree.
EXACT_SQL_RELATIONS = tuple(sorted(EXACT_RELATIONS)) + ("",)

#: Every character :meth:`str.strip` removes, which is what the build's
#: ``.str.strip()`` removes before classifying a relation. SQLite's ``TRIM``
#: takes the characters to strip and defaults to the space alone, so the set
#: has to be handed to it; naming only the ASCII controls left a relation
#: padded with U+00A0 looking like neither an exact value nor a bound to the
#: SQL, while pandas read it as exact. One set, used by both paths, is the
#: only way the two cannot disagree. Derived rather than guessed -- see
#: ``test_the_whitespace_set_is_exactly_what_str_strip_strips``, which rebuilds
#: it from the Unicode tables so it cannot drift.
WHITESPACE = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009"
    "\u200a\u2028\u2029\u202f\u205f\u3000"
)


def _trimmed(column: str) -> str:
    """SQL that strips exactly the characters :meth:`str.strip` would.

    The set is embedded rather than bound, because the two call sites build
    their parameters positionally and a parameter here would have to be
    threaded through both in the right order. It contains no quote -- which
    the test asserts -- so the literal cannot be malformed by it.
    """
    return f"TRIM({column}, '{WHITESPACE}')"


def _strip(values: pd.Series) -> pd.Series:
    """Strip a relation column the way the SQL strips it."""
    return values.astype("string").str.strip(WHITESPACE)


#: Joins the fields of a column's identity into one key. Any separator is a
#: guess about what the fields cannot contain; this one only has to make the
#: grouping unambiguous within a single run, not to survive a round trip.
KEY_SEPARATOR = "|"

#: The document the current build uses, and the profile a candidate is
#: measured against.
REFERENCE_DOCUMENT = "CHEMBL3301361"

#: Assay types the build indexes by default. ``A`` is ADME and ``P``
#: physicochemical; ``B`` and ``F`` are potency and are a separate question,
#: because potency is target-specific and does not pool across documents.
DEFAULT_ASSAY_TYPES = ("A", "P")

#: Documents below this many measured compounds cannot carry enough matched
#: pairs to be worth loading, whatever else is true of them.
DEFAULT_MIN_COMPOUNDS = 300

#: Candidate identifier columns on ``docs``. The published ChEMBL 37 schema
#: documentation names this column ``chembl_id``; the fixture built from the
#: REST API names it ``document_chembl_id``, the REST API's own field name. The
#: tool reads whichever the database in front of it actually has rather than
#: assuming, so that it runs against both.
DOC_ID_COLUMNS = ("chembl_id", "document_chembl_id")

#: Likewise for ``assays``.
ASSAY_ID_COLUMNS = ("chembl_id", "assay_chembl_id")


class SchemaMismatch(RuntimeError):
    """The database does not hold a column this tool needs."""


class Schema:
    """What the database in front of us actually provides.

    A ChEMBL SQLite dump and the test fixture differ in two ways that matter
    here: the name of the document identifier column, and whether ``source``
    and ``assays.src_id`` exist at all. Both are discovered rather than
    assumed, so one query text serves both and a missing table degrades the
    report instead of failing it.
    """

    def __init__(self, con: sqlite3.Connection):
        self.con = con
        self.tables = {
            row[0] for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            )
        }
        for required in ("docs", "assays", "activities"):
            if required not in self.tables:
                raise SchemaMismatch(
                    f"No {required!r} table in this database. Point --chembl-db "
                    "at a ChEMBL SQLite dump or the test fixture."
                )
        self.doc_id = self._pick("docs", DOC_ID_COLUMNS)
        self.assay_id = self._pick("assays", ASSAY_ID_COLUMNS, required=False)
        self.has_src_id = "src_id" in self.columns("assays")
        self.has_source = "source" in self.tables
        self.has_doc_type = "doc_type" in self.columns("docs")

    def columns(self, table: str) -> set[str]:
        return {row[1] for row in self.con.execute(f"PRAGMA table_info({table})")}

    def _pick(self, table: str, candidates: tuple[str, ...], required: bool = True):
        present = self.columns(table)
        for name in candidates:
            if name in present:
                return name
        if required:
            raise SchemaMismatch(
                f"{table} has none of {candidates}; it holds {sorted(present)}."
            )
        return None

    def describe(self) -> str:
        parts = [f"docs identifier column: {self.doc_id}"]
        parts.append(
            "source/src_id: present" if (self.has_src_id and self.has_source)
            else "source/src_id: absent (depositor not reported)"
        )
        if not self.has_doc_type:
            parts.append("doc_type: absent")
        return "; ".join(parts)


def connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise SystemExit(f"No database at {path}.")
    # Read-only: a 30 GB reference dump should not be writable by a report.
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _relation_list(n: int) -> str:
    return ",".join("?" * n)


def rank_documents(
    schema: Schema,
    assay_types: tuple[str, ...],
    min_compounds: int,
    reference: tuple[str, ...],
) -> pd.DataFrame:
    """One row per candidate document, with the ranking criteria.

    Criterion 2 (``doc_type``), 3 (``property_types``) and 5 (censoring) are
    columns here; criterion 1 is ``compounds_per_assay``; criterion 6 is
    ``shared_compounds``, computed against ``reference``. Criterion 4 -- the
    measured matched-pair yield -- cannot be answered in SQL and is the
    ``pairs`` stage.

    ``compounds_per_assay`` is the mean number of distinct compounds an assay
    in the document measures -- the average of each assay's own
    ``COUNT(DISTINCT molregno)``, computed as distinct compound-assay pairs
    over assays. ``compounds_per_document_assay_ratio`` is the document's
    distinct compounds divided by its assays, which is smaller whenever assays
    share compounds and so measures how much the panel overlaps rather than how
    much each assay covers. ``compounds`` itself stays the document's distinct
    total and is what ``min_compounds`` filters on.
    """
    src_select = (
        "s.src_short_name AS src_short_name, s.src_description AS src_description"
        if (schema.has_src_id and schema.has_source)
        else "NULL AS src_short_name, NULL AS src_description"
    )
    src_join = (
        "LEFT JOIN source s ON s.src_id = a.src_id"
        if (schema.has_src_id and schema.has_source) else ""
    )
    doc_type = "d.doc_type" if schema.has_doc_type else "NULL AS doc_type"

    sql = f"""
        SELECT d.{schema.doc_id}                  AS document,
               {doc_type},
               {src_select},
               COUNT(DISTINCT a.assay_id)         AS assays,
               COUNT(DISTINCT act.molregno)       AS compounds,
               COUNT(*)                           AS activities,
               COUNT(DISTINCT act.molregno || '/' || a.assay_id)
                                                  AS assay_compound_pairs,
               COUNT(DISTINCT act.standard_type)  AS property_types,
               SUM(CASE WHEN {_trimmed('act.standard_relation')}
                             IN ({_relation_list(len(CENSORING_RELATIONS))})
                        THEN 1 ELSE 0 END)        AS censored
        FROM docs d
        JOIN assays a       ON a.doc_id = d.doc_id
        JOIN activities act ON act.assay_id = a.assay_id
        {src_join}
        WHERE a.assay_type IN ({_relation_list(len(assay_types))})
          AND act.standard_value IS NOT NULL
        GROUP BY d.doc_id
        HAVING compounds >= ?
        ORDER BY compounds DESC
    """
    params = [*CENSORING_RELATIONS, *assay_types, min_compounds]
    frame = pd.read_sql_query(sql, schema.con, params=params)

    # Criterion 1 is "compounds per assay", and there are two different
    # numbers with that name. The ratio of the document's distinct compounds to
    # its assay count is a *spread* measure: two assays that both measure the
    # same 100 compounds give 50, which reads as thin coverage when coverage is
    # in fact complete and the overlap is exactly what makes the panel useful.
    # The mean of each assay's own distinct-compound count gives 100 there, and
    # is what "how many compounds does a typical assay in this document
    # measure?" means. Both are reported, because they answer different
    # questions and the ratio also says how much the assays overlap.
    frame["compounds_per_assay"] = (
        frame["assay_compound_pairs"] / frame["assays"]
    ).round(1)
    frame["compounds_per_document_assay_ratio"] = (
        frame["compounds"] / frame["assays"]
    ).round(1)
    frame["censored_pct"] = (
        100.0 * frame["censored"] / frame["activities"]
    ).round(2)

    overlap = _reference_overlap(schema, assay_types, reference)
    frame["shared_compounds"] = frame["document"].map(overlap).fillna(0).astype(int)
    frame["shared_pct"] = (
        100.0 * frame["shared_compounds"] / frame["compounds"]
    ).round(2)

    columns = [
        "document", "doc_type", "src_short_name", "assays", "compounds",
        "compounds_per_assay", "compounds_per_document_assay_ratio",
        "activities", "property_types", "censored",
        "censored_pct", "shared_compounds", "shared_pct", "src_description",
    ]
    return frame[[c for c in columns if c in frame.columns]]


def _reference_overlap(
    schema: Schema, assay_types: tuple[str, ...], reference: tuple[str, ...]
) -> dict[str, int]:
    """Distinct compounds each document shares with the reference documents.

    Needed twice over: option (c) can only test two assays against each other
    on compounds measured in both, and joining two datasets at all needs them
    to meet somewhere.
    """
    if not reference:
        return {}
    sql = f"""
        WITH reference AS (
            SELECT DISTINCT act.molregno
            FROM docs d
            JOIN assays a       ON a.doc_id = d.doc_id
            JOIN activities act ON act.assay_id = a.assay_id
            WHERE d.{schema.doc_id} IN ({_relation_list(len(reference))})
              AND a.assay_type IN ({_relation_list(len(assay_types))})
              AND act.standard_value IS NOT NULL
        )
        SELECT d.{schema.doc_id} AS document,
               COUNT(DISTINCT act.molregno) AS shared_compounds
        FROM docs d
        JOIN assays a       ON a.doc_id = d.doc_id
        JOIN activities act ON act.assay_id = a.assay_id
        JOIN reference r    ON r.molregno = act.molregno
        WHERE a.assay_type IN ({_relation_list(len(assay_types))})
          AND act.standard_value IS NOT NULL
        GROUP BY d.doc_id
    """
    params = [*reference, *assay_types, *assay_types]
    frame = pd.read_sql_query(sql, schema.con, params=params)
    return dict(zip(frame["document"], frame["shared_compounds"], strict=True))


def measurement_frame(
    schema: Schema,
    assay_types: tuple[str, ...],
    documents: tuple[str, ...] | None,
    exact_only: bool = True,
) -> pd.DataFrame:
    """One row per measurement, for the comparability test.

    ``exact_only`` drops bounded values, matching what the build indexes: a
    ``<3`` and a ``3`` are not two measurements that can be compared, and
    letting the bound stand in for a number is the imputation this repository
    refuses to do.
    """
    where = [
        f"a.assay_type IN ({_relation_list(len(assay_types))})",
        "act.standard_value IS NOT NULL",
    ]
    params: list = list(assay_types)
    if documents:
        where.append(f"d.{schema.doc_id} IN ({_relation_list(len(documents))})")
        params.extend(documents)
    if exact_only:
        # Fails closed, as split_censored_measurements does: only '=' and a
        # null or empty relation are exact. Excluding the bounds alone kept
        # '~' and '!=' as though they were measurements.
        where.append(
            f"(act.standard_relation IS NULL OR "
            f"{_trimmed('act.standard_relation')} "
            f"IN ({_relation_list(len(EXACT_SQL_RELATIONS))}))"
        )
        params.extend(EXACT_SQL_RELATIONS)

    assay_label = (
        f"a.{schema.assay_id} AS assay_chembl_id" if schema.assay_id
        else "NULL AS assay_chembl_id"
    )
    sql = f"""
        SELECT d.{schema.doc_id}   AS document,
               a.assay_id          AS assay_id,
               {assay_label},
               a.assay_organism    AS assay_organism,
               a.description       AS description,
               act.molregno        AS molregno,
               act.standard_type   AS standard_type,
               act.standard_units  AS standard_units,
               act.standard_value  AS standard_value,
               act.standard_relation AS standard_relation
        FROM docs d
        JOIN assays a       ON a.doc_id = d.doc_id
        JOIN activities act ON act.assay_id = a.assay_id
        WHERE {' AND '.join(where)}
    """
    return pd.read_sql_query(sql, schema.con, params=params)


def comparability(frame: pd.DataFrame, min_overlap: int = 5) -> pd.DataFrame:
    """Whether two assays measuring the same quantity agree.

    Two assays are candidates for pooling when they share ``standard_type``,
    ``standard_units`` and ``assay_organism`` -- that being exactly what
    option (a) would merge, since dropping ``assay_id`` from the column key in
    ``mmp_kg.connectors.chembl_sql`` leaves those three. For each such pair we
    report the compounds measured in both and three statistics on them:
    correlation, the mean of the per-compound difference (bias), and its
    standard deviation (spread).

    A pair with no shared compounds gets a row too, with ``n_shared = 0`` and
    no statistics. Those rows are the point: if most candidate pairs do not
    overlap, option (c) cannot be applied to them and degenerates into option
    (b), keeping them separate for want of evidence rather than on evidence.
    """
    if frame.empty:
        return pd.DataFrame(columns=_COMPARABILITY_COLUMNS)

    key_columns = ["standard_type", "standard_units", "assay_organism"]
    # The unit of comparison is the *column the build would make*, which is
    # keyed on the assay and the endpoint together, not on the assay alone. An
    # assay carrying two standard_types makes two columns, and averaging them
    # into one would compare two different quantities under one label.
    column_columns = ["assay_id", *key_columns]
    # standard_units and assay_organism are routinely NULL -- logD has no units
    # and a physicochemical assay no organism -- so every grouping here has to
    # treat NULL as a value rather than drop the row.
    filled = frame.fillna({"standard_units": "", "assay_organism": ""})
    # A single string, not a tuple: a tuple in an index makes .loc ambiguous
    # with multi-axis indexing, which pandas resolves by raising.
    filled = filled.assign(
        column_id=filled[column_columns].astype(str).agg(KEY_SEPARATOR.join, axis=1)
    )

    # Enumerate the candidate columns from *every* measurement, before any
    # exactness filter. A column whose values are all censored still exists in
    # the build and is still a candidate for pooling; dropping it here would
    # quietly raise the share of candidate pairs that look testable.
    descriptors = (
        filled.groupby("column_id", dropna=False)[
            key_columns
            + ["assay_id", "document", "assay_chembl_id", "description"]
        ]
        .agg(lambda s: s.iloc[0])
    )

    # Statistics, though, come only from the measurements the build would
    # index. split_censored_measurements keeps '=' and a null or empty
    # relation; '~' and '!=' are inexact and fail closed, so a correlation
    # drawn through them would describe numbers the build never used.
    relation = filled.get("standard_relation")
    if relation is None:
        exact = filled
    else:
        # Stripped first, as the build strips: " = " is an exact measurement.
        stripped = _strip(relation)
        exact = filled[stripped.isna() | stripped.isin(EXACT_SQL_RELATIONS)]
    # One value per (column, compound): replicates are averaged, as the build
    # does, so a compound measured twice does not weigh twice here.
    per_compound = (
        exact.groupby(["column_id", "molregno"], dropna=False)["standard_value"]
        .mean()
    )

    rows = []
    for key, members in descriptors.groupby(key_columns, dropna=False):
        ids = sorted(members.index)
        if len(ids) < 2:
            continue
        for i, left in enumerate(ids):
            for right in ids[i + 1:]:
                rows.append(
                    _compare_one(
                        key, left, right, per_compound, descriptors, min_overlap
                    )
                )
    if not rows:
        return pd.DataFrame(columns=_COMPARABILITY_COLUMNS)
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["n_shared", "standard_type"], ascending=[False, True]
    ).reset_index(drop=True)


_COMPARABILITY_COLUMNS = [
    "standard_type", "standard_units", "assay_organism",
    "assay_a", "assay_b", "document_a", "document_b",
    "same_document", "n_a", "n_b", "n_shared",
    "pearson_r", "spearman_rho", "mean_difference", "sd_difference",
    "median_abs_difference", "verdict",
]


def _column_values(per_compound, column_id) -> pd.Series:
    """The exact values of one column, which may be none at all.

    A column every one of whose values is censored is a real column with no
    usable measurement. ``.loc`` on a missing key raises, so the empty case is
    answered here rather than by leaving the column out of the comparison.
    """
    try:
        return per_compound.loc[column_id]
    except KeyError:
        return pd.Series(dtype="float64")


def _compare_one(key, left, right, per_compound, descriptors, min_overlap) -> dict:
    standard_type, standard_units, assay_organism = key
    a = _column_values(per_compound, left)
    b = _column_values(per_compound, right)
    shared = a.index.intersection(b.index)
    row = {
        "standard_type": standard_type,
        "standard_units": standard_units or None,
        "assay_organism": assay_organism or None,
        "assay_a": (descriptors.loc[left, "assay_chembl_id"]
                    or descriptors.loc[left, "assay_id"]),
        "assay_b": (descriptors.loc[right, "assay_chembl_id"]
                    or descriptors.loc[right, "assay_id"]),
        "document_a": descriptors.loc[left, "document"],
        "document_b": descriptors.loc[right, "document"],
        "same_document": descriptors.loc[left, "document"]
                         == descriptors.loc[right, "document"],
        "n_a": len(a),
        "n_b": len(b),
        "n_shared": len(shared),
        "pearson_r": None,
        "spearman_rho": None,
        "mean_difference": None,
        "sd_difference": None,
        "median_abs_difference": None,
        "verdict": "no_overlap" if len(shared) == 0 else "too_few_shared",
    }
    if len(shared) < max(min_overlap, 2):
        return row
    left_values = a.loc[shared]
    right_values = b.loc[shared]
    difference = left_values - right_values
    row["pearson_r"] = round(float(left_values.corr(right_values)), 4)
    row["spearman_rho"] = round(
        float(left_values.corr(right_values, method="spearman")), 4
    )
    row["mean_difference"] = round(float(difference.mean()), 4)
    row["sd_difference"] = round(float(difference.std(ddof=1)), 4)
    row["median_abs_difference"] = round(float(difference.abs().median()), 4)
    row["verdict"] = "measured"
    return row


def pair_yield(
    schema: Schema,
    assay_types: tuple[str, ...],
    documents: tuple[str, ...],
    work_dir: Path | None = None,
) -> pd.DataFrame:
    """Matched pairs each document's compounds actually form.

    Criterion 4 cannot be inferred from compound count: 5,000 unrelated
    screening hits yield almost nothing, a congeneric series yields a great
    deal. The only honest way to know is to fragment and index, which is what
    this does -- without properties, so the number is the document's
    *structural* yield and does not depend on which assays survived censoring.
    """
    mmpdb = shutil.which("mmpdb") or str(Path(sys.executable).with_name("mmpdb"))
    if not Path(mmpdb).exists():
        raise SystemExit(
            "The 'mmpdb' command was not found. Install it with "
            "'pip install mmpdb' (3.1.6 or newer)."
        )
    rows = []
    for document in documents:
        smiles = _document_smiles(schema, assay_types, document)
        if smiles.empty:
            rows.append({"document": document, "compounds": 0, "fragmented": 0,
                         "pairs": 0, "rules": 0, "rule_environments": 0,
                         "pairs_per_compound": 0.0})
            continue
        with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
            tmp_path = Path(tmp)
            smi = tmp_path / "smiles.smi"
            smiles.to_csv(smi, header=False, index=False)
            fragdb = tmp_path / "fragments.fragdb"
            mmpdb_file = tmp_path / "mmp.mmpdb"
            subprocess.run(
                [mmpdb, "fragment", str(smi), "-o", str(fragdb),
                 "--delimiter", "comma"],
                check=True,
            )
            subprocess.run(
                [mmpdb, "index", str(fragdb), "-o", str(mmpdb_file)], check=True
            )
            rows.append(_count_pairs(mmpdb_file, document, len(smiles)))
    return pd.DataFrame(rows)


def _document_smiles(
    schema: Schema, assay_types: tuple[str, ...], document: str
) -> pd.DataFrame:
    sql = f"""
        SELECT DISTINCT cs.canonical_smiles, act.molregno
        FROM docs d
        JOIN assays a                ON a.doc_id = d.doc_id
        JOIN activities act          ON act.assay_id = a.assay_id
        JOIN compound_structures cs  ON cs.molregno = act.molregno
        WHERE d.{schema.doc_id} = ?
          AND a.assay_type IN ({_relation_list(len(assay_types))})
          AND act.standard_value IS NOT NULL
          AND cs.canonical_smiles IS NOT NULL
    """
    return pd.read_sql_query(sql, schema.con, params=[document, *assay_types])


def _count_pairs(mmpdb_file: Path, document: str, compounds: int) -> dict:
    con = sqlite3.connect(f"file:{mmpdb_file}?mode=ro", uri=True)
    try:
        def one(query: str) -> int:
            return int(con.execute(query).fetchone()[0])

        pairs = one("SELECT COUNT(*) FROM pair")
        fragmented = one("SELECT COUNT(*) FROM compound")
        return {
            "document": document,
            "compounds": compounds,
            "fragmented": fragmented,
            "pairs": pairs,
            "rules": one("SELECT COUNT(*) FROM rule"),
            "rule_environments": one("SELECT COUNT(*) FROM rule_environment"),
            "pairs_per_compound": round(pairs / compounds, 2) if compounds else 0.0,
        }
    finally:
        con.close()


def _guard_output(output: Path, protected: dict) -> None:
    """Refuse to write a report over one of this run's inputs.

    ``--output`` naming ``--chembl-db`` would truncate the ChEMBL database and
    replace it with CSV. Opening the database read-only does not protect the
    file from a separate write to the same name, and every stage passes its
    output path here after reading its data, so the damage would land on a
    database the run has already finished with -- silently, and with the CSV
    looking like a success.

    Identity is the filesystem's, not the string's, so a symlink, a hard link
    or a second spelling of the same file is caught too. This is the guard
    ``mmp_kg.utils.mmpdb_utils`` applies to the pipeline's own outputs; the
    tool has no business being laxer with the same database.
    """
    identity = path_identity(output)
    role = protected.get(identity)
    if role is not None:
        raise SystemExit(
            f"Refusing to write the report to {output}: that is {role} for "
            f"this run. Name a different --output."
        )


def _write(
    frame: pd.DataFrame,
    output: Path | None,
    label: str,
    protected: dict | None = None,
) -> None:
    if output is None:
        print(frame.to_string(index=False))
        return
    _guard_output(output, protected or {})
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"{label}: {len(frame)} rows -> {output}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # These three go on every subparser rather than on the root, so they may
    # be written after the subcommand -- which is where anyone would put them,
    # and where this tool's own usage examples and the documentation put them.
    # Declaring them on the root as well is the argparse trap: the subparser's
    # default then overwrites whatever the root parsed, so "-o x rank" would
    # silently write nothing.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--chembl-db", type=Path, required=True,
        help="Path to a ChEMBL SQLite dump, or tests/data/chembl_fixture.db.",
    )
    common.add_argument(
        "--assay-type", dest="assay_types", action="append", default=None,
        help=f"Assay type to include; repeatable. Default: "
             f"{' '.join(DEFAULT_ASSAY_TYPES)}.",
    )
    common.add_argument("-o", "--output", type=Path, default=None,
                        help="Write CSV here instead of printing a table.")
    sub = parser.add_subparsers(dest="stage", required=True)

    rank = sub.add_parser("rank", parents=[common],
                          help="Rank documents on criteria 1, 2, 3, 5, 6.")
    rank.add_argument("--min-compounds", type=int, default=DEFAULT_MIN_COMPOUNDS,
                      help=f"Drop documents below this many measured compounds "
                           f"(default: {DEFAULT_MIN_COMPOUNDS}).")
    rank.add_argument("--reference", action="append", default=None,
                      help=f"Document whose compounds count as already loaded, "
                           f"for the overlap column; repeatable. Default: "
                           f"{REFERENCE_DOCUMENT}.")
    rank.add_argument("--limit", type=int, default=None,
                      help="Keep only the top N rows.")

    compare = sub.add_parser(
        "compare", parents=[common],
        help="Per-assay-pair comparability table for option (c)."
    )
    compare.add_argument("--document", dest="documents", action="append",
                         default=None,
                         help="Restrict to these documents; repeatable. "
                              "Omit for the whole dump, which is expensive.")
    compare.add_argument("--min-overlap", type=int, default=5,
                         help="Shared compounds needed before statistics are "
                              "computed (default: 5).")

    pairs = sub.add_parser("pairs", parents=[common],
                           help="Measured matched-pair yield (criterion 4).")
    pairs.add_argument("--document", dest="documents", action="append",
                       required=True, help="Document to fragment; repeatable.")
    pairs.add_argument("--work-dir", type=Path, default=None,
                       help="Directory for mmpdb intermediates.")

    args = parser.parse_args(argv)
    assay_types = tuple(args.assay_types or DEFAULT_ASSAY_TYPES)

    # Before anything is read or fragmented: a report path that names the
    # input database would destroy it, and "pairs" can run for hours first.
    protected = {path_identity(args.chembl_db): "the ChEMBL database"}
    if args.output is not None:
        _guard_output(args.output, protected)

    con = connect(args.chembl_db)
    try:
        schema = Schema(con)
        print(f"Schema: {schema.describe()}", file=sys.stderr)

        if args.stage == "rank":
            reference = tuple(args.reference or (REFERENCE_DOCUMENT,))
            frame = rank_documents(
                schema, assay_types, args.min_compounds, reference
            )
            if args.limit:
                frame = frame.head(args.limit)
            _write(frame, args.output, "ranking", protected)
        elif args.stage == "compare":
            documents = tuple(args.documents) if args.documents else None
            frame = comparability(
                # Not exact_only: comparability() enumerates the candidate
                # columns from every measurement and applies the exactness
                # policy itself, so a wholly censored column still appears as
                # a candidate that cannot be tested.
                measurement_frame(
                    schema, assay_types, documents, exact_only=False
                ),
                min_overlap=args.min_overlap,
            )
            _write(frame, args.output, "comparability", protected)
        else:
            frame = pair_yield(
                schema, assay_types, tuple(args.documents), args.work_dir
            )
            _write(frame, args.output, "pair yield", protected)
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
