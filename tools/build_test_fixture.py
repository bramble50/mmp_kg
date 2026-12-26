#!/usr/bin/env python3
"""Build a small, schema-faithful ChEMBL SQLite fixture from the ChEMBL REST API.

The real ChEMBL SQLite dump is ~5.4 GiB compressed / ~30 GB unpacked, which is
impractical for tests and CI. This script materialises the handful of tables and
columns that mmp_kg actually queries, populated with *real* ChEMBL rows for one
document, so the SQL in ``mmp_kg.connectors.chembl_sql`` is exercised for real.

Column names and types follow the ChEMBL 37 schema documentation:
https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/schema_documentation.txt

Usage:
    python tools/build_test_fixture.py --document CHEMBL3301361 -o tests/data/chembl_fixture.db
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
    ap.add_argument("--document", default="CHEMBL3301361",
                    help="ChEMBL document id to materialise (default: the AstraZeneca DMPK set)")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--doc-id", type=int, default=1,
                    help="Synthetic numeric doc_id to assign in the fixture")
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

    paging = {"page_size": args.page_size, "retries": args.retries}
    print(f"Fetching document {args.document} ...", file=sys.stderr)
    doc = fetch(f"document/{args.document}.json", retries=args.retries)
    assays = fetch_all("assay.json", "assays", id_field="assay_chembl_id",
                       document_chembl_id=args.document, **paging)
    acts = fetch_all("activity.json", "activities", id_field="activity_id",
                     document_chembl_id=args.document, **paging)

    # ChEMBL's REST API exposes CHEMBL ids, not the dump's internal integer keys.
    # Assign stable synthetic integers so the fixture mirrors the dump's shape.
    assay_pk = {cid: chembl_pk(cid) for cid in sorted(a["assay_chembl_id"] for a in assays)}
    mols = sorted({a["molecule_chembl_id"] for a in acts if a.get("molecule_chembl_id")})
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
        return _write_fixture(temp_path, args, doc, assays, acts, assay_pk, mol_pk)
    finally:
        for leftover in args.output.parent.glob(f"{temp_path.name}*"):
            leftover.unlink(missing_ok=True)


def _write_fixture(
    temp_path: Path,
    args: argparse.Namespace,
    doc: dict,
    assays: list[dict],
    acts: list[dict],
    assay_pk: dict[str, int],
    mol_pk: dict[str, int],
) -> int:
    """Write the fetched rows to ``temp_path`` and move it to ``args.output``."""
    con = sqlite3.connect(temp_path)
    try:
        assays_a, compounds, measurements = _populate(
            con, args, doc, assays, acts, assay_pk, mol_pk
        )
    finally:
        # Closing discards the rollback journal, which would otherwise be left
        # beside a half-written database if the build fails here.
        con.close()

    os.replace(temp_path, args.output)
    print(f"\nWrote {args.output}", file=sys.stderr)
    print(f"  docs={1} assays={len(assays)} (assay_type='A': {assays_a})"
          f" compounds={compounds} activities={measurements}", file=sys.stderr)
    return 0


def _populate(
    con: sqlite3.Connection,
    args: argparse.Namespace,
    doc: dict,
    assays: list[dict],
    acts: list[dict],
    assay_pk: dict[str, int],
    mol_pk: dict[str, int],
) -> tuple[int, int, int]:
    """Fill an open connection, and report what went in."""
    con.executescript(DDL)

    con.execute(
        "INSERT INTO docs (doc_id, document_chembl_id, journal, year, title, doc_type) VALUES (?,?,?,?,?,?)",
        (args.doc_id, doc["document_chembl_id"], doc.get("journal"), doc.get("year"),
         doc.get("title"), doc.get("doc_type")),
    )

    con.executemany(
        "INSERT INTO assays (assay_id, assay_chembl_id, doc_id, description, assay_type,"
        " assay_organism, assay_strain, assay_cell_type, tid, tissue_id, variant_id)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(assay_pk[a["assay_chembl_id"]], a["assay_chembl_id"], args.doc_id,
          a.get("description"), a.get("assay_type"), a.get("assay_organism"),
          a.get("assay_strain"), a.get("assay_cell_type"), None, None, None)
         for a in assays],
    )

    # Structures: the activity payload carries canonical_smiles for each molecule.
    smiles = {}
    for a in acts:
        mid = a.get("molecule_chembl_id")
        smi = a.get("canonical_smiles")
        if mid and smi and mid not in smiles:
            smiles[mid] = smi
    con.executemany(
        "INSERT INTO compound_structures (molregno, canonical_smiles) VALUES (?,?)",
        [(mol_pk[m], s) for m, s in smiles.items()],
    )
    con.executemany(
        "INSERT INTO molecule_dictionary (molregno, chembl_id) VALUES (?,?)",
        [(mol_pk[m], m) for m in smiles],
    )

    # Prefer ChEMBL's own activity_id, so that a row carries the same key
    # whatever order the API paged it in, and two fixtures cannot give the same
    # key to different measurements. Fall back to numbering only if the payload
    # has no activity_id at all -- never a mixture, which could collide.
    with_ids = sum(a.get("activity_id") is not None for a in acts)
    have_ids = with_ids == len(acts)
    if acts and 0 < with_ids < len(acts):
        raise RuntimeError(
            f"{with_ids} of {len(acts)} activities carry an activity_id. "
            f"Numbering the rows would replace the real identifiers on the "
            f"rest, and keeping both would risk a collision, so neither is "
            f"safe; the payload is not what this builder expects."
        )
    if not have_ids:
        print("  note: no activity_id in the payload; numbering rows instead",
              file=sys.stderr)
    rows = []
    for i, a in enumerate(acts, start=1):
        mid = a.get("molecule_chembl_id")
        if mid not in smiles or a["assay_chembl_id"] not in assay_pk:
            continue
        val = a.get("standard_value")
        rows.append((
            int(a["activity_id"]) if have_ids else i,
            assay_pk[a["assay_chembl_id"]], args.doc_id, mol_pk[mid],
            a.get("standard_relation"), float(val) if val is not None else None,
            a.get("standard_units"), a.get("standard_type"),
            a.get("standard_flag"),
            float(a["pchembl_value"]) if a.get("pchembl_value") else None,
        ))
    con.executemany(
        "INSERT INTO activities (activity_id, assay_id, doc_id, molregno, standard_relation,"
        " standard_value, standard_units, standard_type, standard_flag, pchembl_value)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)", rows,
    )
    con.commit()

    n_a = con.execute("SELECT COUNT(*) FROM assays WHERE assay_type='A'").fetchone()[0]
    return n_a, len(smiles), len(rows)


if __name__ == "__main__":
    raise SystemExit(main())
