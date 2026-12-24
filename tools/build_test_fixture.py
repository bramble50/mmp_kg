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
import json
import sqlite3
import sys
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.ebi.ac.uk/chembl/api/data"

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


def fetch(path: str, **params) -> dict:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        return json.load(resp)


def fetch_all(path: str, key: str, **params):
    """Page through a ChEMBL list endpoint."""
    offset, out = 0, []
    while True:
        page = fetch(path, limit=1000, offset=offset, **params)
        rows = page[key]
        out.extend(rows)
        total = page["page_meta"]["total_count"]
        offset += len(rows)
        print(f"  {path}: {len(out)}/{total}", file=sys.stderr)
        if not rows or offset >= total:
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
    args = ap.parse_args()

    print(f"Fetching document {args.document} ...", file=sys.stderr)
    doc = fetch(f"document/{args.document}.json")
    assays = fetch_all("assay.json", "assays", document_chembl_id=args.document)
    acts = fetch_all("activity.json", "activities", document_chembl_id=args.document)

    # ChEMBL's REST API exposes CHEMBL ids, not the dump's internal integer keys.
    # Assign stable synthetic integers so the fixture mirrors the dump's shape.
    assay_pk = {cid: chembl_pk(cid) for cid in sorted(a["assay_chembl_id"] for a in assays)}
    mols = sorted({a["molecule_chembl_id"] for a in acts if a.get("molecule_chembl_id")})
    mol_pk = {m: chembl_pk(m) for m in mols}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    con = sqlite3.connect(args.output)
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

    rows = []
    for i, a in enumerate(acts, start=1):   # activity_id is local to the fixture
        mid = a.get("molecule_chembl_id")
        if mid not in smiles or a["assay_chembl_id"] not in assay_pk:
            continue
        val = a.get("standard_value")
        rows.append((
            i, assay_pk[a["assay_chembl_id"]], args.doc_id, mol_pk[mid],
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
    print(f"\nWrote {args.output}", file=sys.stderr)
    print(f"  docs={1} assays={len(assays)} (assay_type='A': {n_a})"
          f" compounds={len(smiles)} activities={len(rows)}", file=sys.stderr)
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
