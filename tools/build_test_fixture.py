#!/usr/bin/env python3
"""Build a small, schema-faithful ChEMBL SQLite fixture from the ChEMBL REST API.

The real ChEMBL SQLite dump is ~5.4 GiB compressed / ~30 GB unpacked, which is
impractical for tests and CI. This script materialises the handful of tables and
columns that mmp_kg actually queries, populated with *real* ChEMBL rows for one
document, so the SQL in ``mmp_kg.connectors.chembl_sql`` is exercised for real.

Column names and types follow the ChEMBL 37 schema documentation:
https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/schema_documentation.txt

``--document`` is repeatable, so one fixture can hold several documents. That
is what makes a multi-document load measurable without the dump: a compound
measured in two of them is one ``compound_structures`` row under one molregno,
as it is in real ChEMBL, so the overlap the graph has to merge on is real
rather than manufactured.

Usage:
    python tools/build_test_fixture.py --document CHEMBL3301361 -o tests/data/chembl_fixture.db
    python tools/build_test_fixture.py --document CHEMBL3301361 \\
        --document CHEMBL3431459 -o tests/data/two_documents.db
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import NamedTuple

API = "https://www.ebi.ac.uk/chembl/api/data"

#: Rows per request. The API accepts up to 1000, but a page that large is
#: routinely truncated in transit -- ``IncompleteRead`` part-way through a
#: ~1.3 MB response is what has been failing CI -- so the default is small
#: enough to arrive intact and is retried if it does not.
DEFAULT_PAGE_SIZE = 200

#: Attempts per request. The EBI API returns bursts of HTTP 500 (an HTML error
#: page, not JSON) lasting tens of seconds, so the budget has to outlast one:
#: six attempts wait 2, 4, 8, 16 and 32 seconds, a little over a minute in all.
DEFAULT_RETRIES = 6

#: A plain client name, so the EBI can see what the traffic is. No contact
#: details: this runs in CI, and the repository is public.
USER_AGENT = "mmp_kg-fixture-builder"

#: Failures that are worth retrying: the connection died, the response was cut
#: short, or the server asked us to come back later.
_TRANSIENT = (
    urllib.error.URLError,          # includes socket errors and DNS failures
    http.client.IncompleteRead,     # the response body was cut short
    http.client.RemoteDisconnected,
    ConnectionError,
    TimeoutError,
    json.JSONDecodeError,           # a truncated body that still parsed as text
    UnicodeDecodeError,             # a body cut off inside a multibyte character
)

#: HTTP statuses worth retrying. Anything else -- a 404 for a document that
#: does not exist, say -- is a real answer and retrying it only wastes time.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

# Only the columns mmp_kg reads, plus primary/foreign keys needed to join them.
DDL = """
CREATE TABLE docs (
    doc_id             INTEGER PRIMARY KEY,
    document_chembl_id VARCHAR(20),
    journal            VARCHAR(50),
    year               INTEGER,
    title              VARCHAR(500),
    doc_type           VARCHAR(50)
);
CREATE TABLE compound_structures (
    molregno          INTEGER PRIMARY KEY,
    canonical_smiles  VARCHAR(4000),
    standard_inchi_key VARCHAR(27)
);
CREATE TABLE molecule_dictionary (
    molregno         INTEGER PRIMARY KEY,
    chembl_id        VARCHAR(20),
    pref_name        VARCHAR(255)
);
CREATE TABLE target_dictionary (
    tid              INTEGER PRIMARY KEY,
    chembl_id        VARCHAR(20),
    pref_name        VARCHAR(200),
    target_type      VARCHAR(30),
    organism         VARCHAR(150)
);
CREATE TABLE assays (
    assay_id           INTEGER PRIMARY KEY,
    assay_chembl_id    VARCHAR(20),
    doc_id             INTEGER REFERENCES docs(doc_id),
    description        VARCHAR(4000),
    assay_type         VARCHAR(1),
    assay_organism     VARCHAR(250),
    assay_strain       VARCHAR(200),
    assay_cell_type    VARCHAR(100),
    tid                INTEGER,
    tissue_id          INTEGER,
    variant_id         INTEGER
);
CREATE TABLE activities (
    activity_id       INTEGER PRIMARY KEY,
    assay_id          INTEGER REFERENCES assays(assay_id),
    doc_id            INTEGER REFERENCES docs(doc_id),
    molregno          INTEGER REFERENCES compound_structures(molregno),
    standard_relation VARCHAR(50),
    standard_value    REAL,
    standard_units    VARCHAR(100),
    standard_type     VARCHAR(250),
    standard_flag     INTEGER,
    pchembl_value     REAL
);
CREATE INDEX idx_act_assay ON activities(assay_id);
CREATE INDEX idx_act_molregno ON activities(molregno);
CREATE INDEX idx_assays_doc ON assays(doc_id);
"""


class DocumentRecord(NamedTuple):
    """One document's payload, with the integer key it takes in the fixture.

    The dump's ``doc_id`` is local to that dump, so the fixture assigns its
    own. Numbering them from ``--doc-id`` keeps a single-document build what it
    was before this took more than one.

    A ``NamedTuple`` rather than a dataclass because the tests load this file
    by path without registering it in ``sys.modules``, and ``dataclasses``
    cannot resolve a field's annotation under ``from __future__ import
    annotations`` when the defining module is not there to look it up in.
    """

    doc_id: int
    document: dict
    assays: list
    activities: list

    @property
    def chembl_id(self) -> str:
        return self.document["document_chembl_id"]


def fetch(path: str, retries: int = DEFAULT_RETRIES, **params) -> dict:
    """GET one page, retrying a transfer that fails in transit.

    The body is read in full before it is parsed, so that a response cut
    short raises here, where it can be retried, rather than surfacing as a
    half-built fixture.
    """
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as resp:
                body = resp.read()
            return json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_STATUSES or attempt == retries:
                raise
            reason = f"HTTP {exc.code}"
        except _TRANSIENT as exc:
            if attempt == retries:
                raise
            reason = f"{type(exc).__name__}: {exc}"
        pause = min(2 ** attempt, 60)
        print(
            f"    {path} offset={params.get('offset', 0)}: {reason}; "
            f"retrying in {pause}s ({attempt}/{retries - 1})",
            file=sys.stderr,
        )
        time.sleep(pause)
    raise AssertionError("unreachable")        # pragma: no cover


def fetch_all(
    path: str,
    key: str,
    page_size: int = DEFAULT_PAGE_SIZE,
    retries: int = DEFAULT_RETRIES,
    id_field: str | None = None,
    **params,
) -> list[dict]:
    """Page through a ChEMBL list endpoint, or fail saying what is missing.

    Three things this does not do. It does not stop early on a short page: the
    previous version returned whatever it had when a page came back empty,
    which silently produced a fixture smaller than the dataset and a test
    suite that passed against it. It does not trust offset paging to be free
    of overlap -- rows are de-duplicated on ``id_field`` where the endpoint
    has one -- so a row served twice cannot inflate the fixture. And it does
    not accept a dataset that changes under it: the total reported by the
    first page has to hold for every later one.
    """
    offset = 0
    out: list[dict] = []
    seen: set = set()
    total: int | None = None

    while True:
        page = fetch(path, retries=retries, limit=page_size, offset=offset, **params)
        rows = page[key]
        reported = page["page_meta"]["total_count"]
        if total is None:
            total = reported
        elif reported != total:
            # A ChEMBL release or a reindex part-way through the fetch. The
            # rows already collected and the rows still to come are from
            # different datasets, so start again rather than mix them.
            raise RuntimeError(
                f"{path} reported {total} rows to begin with and {reported} at "
                f"offset {offset}; the dataset changed while it was being "
                f"fetched. Run the build again."
            )

        for row in rows:
            # Only a present identifier can tell two rows apart. Rows without
            # one are all kept: de-duplicating them on a shared ``None`` would
            # throw away every row after the first.
            identity = row.get(id_field) if id_field is not None else None
            if identity is not None:
                if identity in seen:
                    continue
                seen.add(identity)
            out.append(row)

        offset += len(rows)
        print(f"  {path}: {len(out)}/{total}", file=sys.stderr)

        if offset >= total:
            break
        if not rows:
            # The endpoint has stopped returning rows before reaching the
            # count it reported. Retrying the page is pointless -- fetch()
            # has already done that -- so say what is missing and stop.
            raise RuntimeError(
                f"{path} returned no rows at offset {offset} but reported "
                f"{total} in total; the fixture would be incomplete "
                f"({len(out)} rows collected)."
            )

    if len(out) < total:
        raise RuntimeError(
            f"{path} yielded {len(out)} distinct rows but reported {total}; "
            f"refusing to write a partial fixture."
        )
    return out


def _target_pk(target_chembl_id) -> int | None:
    """The ``tid`` a target's CHEMBL id stands for, or ``None`` for no target.

    An assay need not name a target -- many ADME and physicochemical assays do
    not -- and ChEMBL leaves ``tid`` null for those, so ``None`` is the faithful
    value rather than a missing one.
    """
    if not target_chembl_id:
        return None
    return chembl_pk(target_chembl_id)


def chembl_pk(chembl_id: str) -> int:
    """Derive a stable integer key from a ChEMBL identifier.

    In real ChEMBL, molregno and assay_id are globally unique and stable, so a
    molecule carries the same key whichever document it appears in. Numbering
    each fixture's rows from 1 instead would give two fixtures the same keys
    for different molecules -- the very collision the graph is keyed to avoid,
    manufactured by the test data rather than present in ChEMBL.
    """
    digits = str(chembl_id).upper().removeprefix("CHEMBL")
    if not digits.isdigit():
        raise ValueError(f"Not a ChEMBL identifier: {chembl_id!r}")
    return int(digits)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--document", dest="documents", action="append", default=None,
                    help="ChEMBL document id to materialise; repeatable "
                         "(default: the AstraZeneca DMPK set)")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--doc-id", type=int, default=1,
                    help="Synthetic numeric doc_id for the first document; "
                         "later ones count up from it")
    ap.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE,
                    help=f"Rows per request (default: {DEFAULT_PAGE_SIZE}). The API allows "
                         f"up to 1000, but large pages are routinely truncated in transit.")
    ap.add_argument("--retries", type=int, default=DEFAULT_RETRIES,
                    help=f"Attempts per request before giving up (default: {DEFAULT_RETRIES})")
    args = ap.parse_args()

    if args.page_size < 1 or args.page_size > 1000:
        ap.error("--page-size must be between 1 and 1000")
    if args.retries < 1:
        ap.error("--retries must be at least 1")
    documents = args.documents or ["CHEMBL3301361"]
    if len(set(documents)) != len(documents):
        ap.error("--document was given the same id twice")

    paging = {"page_size": args.page_size, "retries": args.retries}
    records = []
    for offset, chembl_id in enumerate(documents):
        print(f"Fetching document {chembl_id} ...", file=sys.stderr)
        doc = fetch(f"document/{chembl_id}.json", retries=args.retries)
        assays = fetch_all("assay.json", "assays", id_field="assay_chembl_id",
                           document_chembl_id=chembl_id, **paging)
        acts = fetch_all("activity.json", "activities", id_field="activity_id",
                         document_chembl_id=chembl_id, **paging)
        records.append(DocumentRecord(args.doc_id + offset, doc, assays, acts))

    # The assays name their targets by CHEMBL id; ``target_dictionary`` is what
    # turns a dump-local ``tid`` back into that id, so the fixture needs it to
    # mirror the join the connector makes.
    target_ids = sorted({
        a["target_chembl_id"] for r in records for a in r.assays
        if a.get("target_chembl_id")
    })
    targets: list[dict] = []
    if target_ids:
        print(f"Fetching {len(target_ids)} target(s) ...", file=sys.stderr)
        targets = fetch_all(
            "target.json", "targets", id_field="target_chembl_id",
            target_chembl_id__in=",".join(target_ids), **paging,
        )

    # ChEMBL's REST API exposes CHEMBL ids, not the dump's internal integer keys.
    # Assign stable synthetic integers so the fixture mirrors the dump's shape.
    # Derived from the CHEMBL id, so a compound measured in two of the requested
    # documents takes one key in both, as it does in the dump.
    assay_pk = {cid: chembl_pk(cid) for cid in sorted(
        a["assay_chembl_id"] for r in records for a in r.assays)}
    mols = sorted({a["molecule_chembl_id"] for r in records for a in r.activities
                   if a.get("molecule_chembl_id")})
    mol_pk = {m: chembl_pk(m) for m in mols}

    # Build into a temporary file beside the destination and move it into place
    # at the end, so that a failure part-way through cannot leave a partial
    # database where the tests -- or a CI cache -- would take it for a good one.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        dir=args.output.parent, prefix=f".{args.output.name}.", suffix=".partial"
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        return _write_fixture(
            temp_path, args, records, assay_pk, mol_pk, targets
        )
    finally:
        for leftover in args.output.parent.glob(f"{temp_path.name}*"):
            leftover.unlink(missing_ok=True)


def _write_fixture(
    temp_path: Path,
    args: argparse.Namespace,
    records: list[DocumentRecord],
    assay_pk: dict[str, int],
    mol_pk: dict[str, int],
    targets: list[dict],
) -> int:
    """Write the fetched rows to ``temp_path`` and move it to ``args.output``."""
    con = sqlite3.connect(temp_path)
    try:
        assays_a, compounds, measurements = _populate(
            con, records, assay_pk, mol_pk, targets
        )
    finally:
        # Closing discards the rollback journal, which would otherwise be left
        # beside a half-written database if the build fails here.
        con.close()

    os.replace(temp_path, args.output)
    total_assays = sum(len(r.assays) for r in records)
    print(f"\nWrote {args.output}", file=sys.stderr)
    print(f"  docs={len(records)} assays={total_assays} (assay_type='A': {assays_a})"
          f" compounds={compounds} activities={measurements}", file=sys.stderr)
    if len(records) > 1:
        for record in records:
            print(f"    {record.chembl_id}: doc_id={record.doc_id} "
                  f"assays={len(record.assays)} "
                  f"activities={len(record.activities)}", file=sys.stderr)
    return 0


def _populate(
    con: sqlite3.Connection,
    records: list[DocumentRecord],
    assay_pk: dict[str, int],
    mol_pk: dict[str, int],
    targets: list[dict] | None = None,
) -> tuple[int, int, int]:
    """Fill an open connection, and report what went in."""
    con.executescript(DDL)

    # Structures first, and once for the whole build: a compound measured in
    # two of the requested documents is one row under one molregno, as it is in
    # the dump. That overlap is the thing a multi-document load has to merge
    # on, so the fixture must not duplicate it into two compounds.
    smiles = _structures(records)
    con.executemany(
        "INSERT INTO compound_structures (molregno, canonical_smiles) VALUES (?,?)",
        [(mol_pk[m], s) for m, s in smiles.items()],
    )
    con.executemany(
        "INSERT INTO molecule_dictionary (molregno, chembl_id) VALUES (?,?)",
        [(mol_pk[m], m) for m in smiles],
    )

    # Keyed by the same derivation as the assays' ``tid``, so the foreign key
    # lands on the row it names.
    con.executemany(
        "INSERT INTO target_dictionary (tid, chembl_id, pref_name, target_type,"
        " organism) VALUES (?,?,?,?,?)",
        [(chembl_pk(t["target_chembl_id"]), t["target_chembl_id"],
          t.get("pref_name"), t.get("target_type"), t.get("organism"))
         for t in (targets or []) if t.get("target_chembl_id")],
    )

    # Decided once, for the whole build, because activity_id is one key space.
    have_ids = _identifiers_available(records)

    measurements = 0
    for record in records:
        doc = record.document
        con.execute(
            "INSERT INTO docs (doc_id, document_chembl_id, journal, year, title, doc_type) VALUES (?,?,?,?,?,?)",
            (record.doc_id, doc["document_chembl_id"], doc.get("journal"),
             doc.get("year"), doc.get("title"), doc.get("doc_type")),
        )
        con.executemany(
            "INSERT INTO assays (assay_id, assay_chembl_id, doc_id, description, assay_type,"
            " assay_organism, assay_strain, assay_cell_type, tid, tissue_id, variant_id)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(assay_pk[a["assay_chembl_id"]], a["assay_chembl_id"], record.doc_id,
              a.get("description"), a.get("assay_type"), a.get("assay_organism"),
              a.get("assay_strain"), a.get("assay_cell_type"),
              _target_pk(a.get("target_chembl_id")), None, None)
             for a in record.assays],
        )
        rows = _activity_rows(record, smiles, assay_pk, mol_pk, have_ids)
        con.executemany(
            "INSERT INTO activities (activity_id, assay_id, doc_id, molregno, standard_relation,"
            " standard_value, standard_units, standard_type, standard_flag, pchembl_value)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)", rows,
        )
        measurements += len(rows)
    con.commit()

    n_a = con.execute("SELECT COUNT(*) FROM assays WHERE assay_type='A'").fetchone()[0]
    return n_a, len(smiles), measurements


def _structures(records: list[DocumentRecord]) -> dict[str, str]:
    """The canonical SMILES of every molecule in the build, keyed by CHEMBL id.

    ChEMBL holds one structure per molregno, so two documents reporting
    different SMILES for one molecule means the payload is not what it claims.
    Silently keeping the first would put a structure in the fixture that one of
    the documents does not agree with, and every matched pair derived from it
    would inherit that.
    """
    smiles: dict[str, str] = {}
    source: dict[str, str] = {}
    for record in records:
        for activity in record.activities:
            mid = activity.get("molecule_chembl_id")
            smi = activity.get("canonical_smiles")
            if not mid or not smi:
                continue
            if mid not in smiles:
                smiles[mid] = smi
                source[mid] = record.chembl_id
            elif smiles[mid] != smi:
                raise RuntimeError(
                    f"{mid} has one structure in {source[mid]} and another in "
                    f"{record.chembl_id}: {smiles[mid]!r} against {smi!r}. "
                    f"ChEMBL holds one structure per molregno, so this payload "
                    f"is not what this builder expects."
                )
    return smiles


def _identifiers_available(records: list[DocumentRecord]) -> bool:
    """Whether every activity in the *build* carries ChEMBL's own activity_id.

    The question has to be asked of the whole build, not of one document at a
    time. ``activity_id`` is the primary key of a single table, so a build that
    numbered one document's rows from 1 and took another's real identifiers
    would collide the moment a real identifier happened to be small: an
    unnumbered first document generating 1, and a second document carrying the
    real activity 1, failed the insert with a UNIQUE constraint. Numbering is
    therefore all or nothing across the build, for the same reason it is all or
    nothing within a document.
    """
    acts = [a for record in records for a in record.activities]
    with_ids = sum(a.get("activity_id") is not None for a in acts)
    if acts and 0 < with_ids < len(acts):
        raise RuntimeError(
            f"{with_ids} of {len(acts)} activities across this build carry an "
            f"activity_id. Numbering the rows would replace the real "
            f"identifiers on the rest, and keeping both would risk a "
            f"collision, so neither is safe; the payload is not what this "
            f"builder expects."
        )
    have_ids = bool(acts) and with_ids == len(acts)
    if acts and not have_ids:
        print("  note: no activity_id in the payload; numbering rows instead",
              file=sys.stderr)
    return have_ids


def _activity_rows(
    record: DocumentRecord,
    smiles: dict[str, str],
    assay_pk: dict[str, int],
    mol_pk: dict[str, int],
    have_ids: bool,
) -> list[tuple]:
    """One document's activity rows, keyed as the dump keys them.

    ``have_ids`` is decided for the whole build by
    :func:`_identifiers_available`, because the fallback numbering and a real
    identifier share one key space.
    """
    acts = record.activities
    own_assays = {a["assay_chembl_id"] for a in record.assays}
    rows = []
    for i, a in enumerate(acts, start=1):
        mid = a.get("molecule_chembl_id")
        assay = a["assay_chembl_id"]
        # The assay has to be one of *this document's*. assay_pk spans every
        # requested document, so an activity naming an assay that belongs to
        # another document passed this check and was inserted with
        # activities.doc_id and assays.doc_id disagreeing. The pipeline reads a
        # measurement's provenance from its assay's document, so the
        # measurement would change documents depending on which documents
        # happened to be fetched together -- silently, and only in a
        # multi-document build.
        if assay not in own_assays:
            raise RuntimeError(
                f"Activity {a.get('activity_id', '(unnumbered)')} in document "
                f"{record.document['document_chembl_id']} names assay {assay}, "
                f"which is not one of that document's assays. The measurement "
                f"would be stored against another document's assay, so its "
                f"provenance would depend on which documents were fetched "
                f"together; the payload is not what this builder expects."
            )
        if mid not in smiles:
            continue
        val = a.get("standard_value")
        rows.append((
            # Numbering is per document, so two documents in one build would
            # collide on it. Offsetting by the document's own key keeps the
            # fallback usable for more than one document at a time; the first
            # document's offset is nought, so a single-document build numbers
            # from 1 exactly as it did before this took more than one.
            int(a["activity_id"]) if have_ids
            else (record.doc_id - 1) * 10**9 + i,
            assay_pk[a["assay_chembl_id"]], record.doc_id, mol_pk[mid],
            a.get("standard_relation"), float(val) if val is not None else None,
            a.get("standard_units"), a.get("standard_type"),
            a.get("standard_flag"),
            float(a["pchembl_value"]) if a.get("pchembl_value") else None,
        ))
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
