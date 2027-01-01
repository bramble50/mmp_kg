"""Shared fixtures.

``chembl_fixture.db`` is a small, schema-faithful slice of real ChEMBL data
built by ``tools/build_test_fixture.py``; it keeps the SQL honest without
needing the 30 GB dump.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mmp_kg.settings import Settings

DATA_DIR = Path(__file__).parent / "data"
CHEMBL_FIXTURE = DATA_DIR / "chembl_fixture.db"

# A handful of real structures sharing a scaffold, enough for mmpdb to find pairs.
# Prefer the ``sample_smiles`` fixture over importing these directly.
SAMPLE_SMILES = [
    ("c1ccccc1C(=O)Nc1ccccc1", "M1"),
    ("c1ccccc1C(=O)Nc1ccc(C)cc1", "M2"),
    ("c1ccccc1C(=O)Nc1ccc(F)cc1", "M3"),
    ("c1ccccc1C(=O)Nc1ccc(Cl)cc1", "M4"),
    ("c1ccccc1C(=O)Nc1ccc(OC)cc1", "M5"),
    ("c1ccccc1S(=O)(=O)Nc1ccc(C)cc1", "M6"),
    ("c1ccccc1S(=O)(=O)Nc1ccc(F)cc1", "M7"),
]

# A second, chemically distinct dataset with no identifiers in common. Built
# independently, mmpdb assigns it the same integer row ids as the set above,
# which is why the graph is keyed on stable values instead.
SECOND_SAMPLE_SMILES = [
    ("c1ccncc1C(=O)Nc1ccccc1", "N1"),
    ("c1ccncc1C(=O)Nc1ccc(C)cc1", "N2"),
    ("c1ccncc1C(=O)Nc1ccc(Br)cc1", "N3"),
    ("c1ccncc1C(=O)Nc1ccc(OCC)cc1", "N4"),
    ("c1ccncc1C(=O)Nc1ccc(C#N)cc1", "N5"),
    ("c1ccncc1S(=O)(=O)Nc1ccc(Br)cc1", "N6"),
    ("c1ccncc1S(=O)(=O)Nc1ccc(OCC)cc1", "N7"),
]


@pytest.fixture(scope="session")
def sample_smiles() -> list[tuple[str, str]]:
    """Real structures sharing a scaffold, enough for mmpdb to find pairs.

    Exposed as a fixture rather than imported from this module: importing
    ``tests.conftest`` only works when the repository root happens to be on
    sys.path, so it breaks a bare ``pytest`` invocation.
    """
    return list(SAMPLE_SMILES)


@pytest.fixture(scope="session")
def second_sample_smiles() -> list[tuple[str, str]]:
    """A disjoint second dataset, for checking cross-build identity."""
    return list(SECOND_SAMPLE_SMILES)


#: The two tables ``get_compound_nodes`` and ``get_compound_compound_edges``
#: read, as mmpdb declares them (mmpdblib/schema.sql). ``$COLLATE$`` is empty
#: for SQLite, so ``public_id`` compares under the default BINARY collation,
#: which is what the export query's ordering relies on.
_PAIR_SCHEMA = """
CREATE TABLE compound (
    id INTEGER PRIMARY KEY,
    public_id VARCHAR(255) NOT NULL UNIQUE,
    input_smiles VARCHAR(255) NOT NULL,
    clean_smiles VARCHAR(255) NOT NULL,
    clean_num_heavies INTEGER NOT NULL
);
CREATE TABLE pair (
    id INTEGER PRIMARY KEY,
    rule_environment_id INTEGER NOT NULL,
    compound1_id INTEGER NOT NULL REFERENCES compound (id),
    compound2_id INTEGER NOT NULL REFERENCES compound (id),
    constant_id INTEGER
);
-- ``smiles`` is nullable, as mmpdb declares it: "smiles VARCHAR(255)",
-- with no NOT NULL. Verified against a database built by mmpdb 3.1.6. This
-- fixture asserted NOT NULL until the scaffold work needed a row without a
-- SMILES, which mmpdb's own schema allows and the export has to refuse.
CREATE TABLE constant_smiles (id INTEGER PRIMARY KEY, smiles VARCHAR(255));
CREATE TABLE rule_smiles (
    id INTEGER PRIMARY KEY,
    smiles VARCHAR(255) NOT NULL,
    num_heavies INTEGER NOT NULL
);
CREATE TABLE rule (
    id INTEGER PRIMARY KEY,
    from_smiles_id INTEGER NOT NULL REFERENCES rule_smiles (id),
    to_smiles_id INTEGER NOT NULL REFERENCES rule_smiles (id)
);
CREATE TABLE environment_fingerprint (
    id INTEGER PRIMARY KEY,
    smarts VARCHAR(255) NOT NULL,
    pseudosmiles VARCHAR(255) NOT NULL,
    parent_smarts VARCHAR(255)
);
CREATE TABLE rule_environment (
    id INTEGER PRIMARY KEY,
    rule_id INTEGER NOT NULL REFERENCES rule (id),
    environment_fingerprint_id INTEGER NOT NULL
        REFERENCES environment_fingerprint (id),
    radius INTEGER NOT NULL,
    num_pairs INTEGER
);
"""


@pytest.fixture
def pair_mmpdb(tmp_path):
    """Build a minimal mmpdb holding only ``compound`` and ``pair``.

    mmpdb decides which compound of a pair is ``compound1_id`` from its
    canonicalisation of the *rule*, so a real build cannot be made to produce a
    chosen mix of one-direction and reciprocal pairs. Writing the two tables
    directly is the only way to pin that case.

    Call it with ``(public_ids, pairs)``, where ``pairs`` are
    ``(rule_environment_id, compound1_id, compound2_id, constant_id)`` tuples
    and a compound's id is its 1-based position in ``public_ids``.

    The rule-environment and constant tables MEASURED_PAIR reads are filled in
    for whatever ids the pairs name, one rule environment per distinct
    ``rule_environment_id`` and one constant per distinct ``constant_id``, so a
    test can pin a chosen mix of environments and constants without building a
    real mmpdb. ``radii`` maps a rule_environment_id to its radius, which
    otherwise follows the id.
    """
    import sqlite3

    def build(public_ids, pairs, name="pairs.mmpdb", radii=None):
        path = tmp_path / name
        pairs = list(pairs)
        radii = radii or {}
        with sqlite3.connect(path) as db:
            db.executescript(_PAIR_SCHEMA)
            db.executemany(
                "INSERT INTO compound VALUES (?, ?, ?, ?, ?)",
                [
                    (i, public_id, "C" * i, "C" * i, i)
                    for i, public_id in enumerate(public_ids, start=1)
                ],
            )
            db.executemany(
                "INSERT INTO pair (rule_environment_id, compound1_id, "
                "compound2_id, constant_id) VALUES (?, ?, ?, ?)",
                pairs,
            )
            constants = sorted({p[3] for p in pairs if p[3] is not None})
            db.executemany(
                "INSERT INTO constant_smiles VALUES (?, ?)",
                [(c, f"[*:1]constant{c}") for c in constants],
            )
            environments = sorted({p[0] for p in pairs})
            db.executemany(
                "INSERT INTO rule_smiles VALUES (?, ?, ?)",
                [(e, f"[*:1]from{e}", e) for e in environments]
                + [(e + 1000, f"[*:1]to{e}", e) for e in environments],
            )
            db.executemany(
                "INSERT INTO rule VALUES (?, ?, ?)",
                [(e, e, e + 1000) for e in environments],
            )
            db.executemany(
                "INSERT INTO environment_fingerprint VALUES (?, ?, ?, ?)",
                [(e, f"[#0;env{e}]", f"[*:1](~env{e})", None) for e in environments],
            )
            db.executemany(
                "INSERT INTO rule_environment VALUES (?, ?, ?, ?, ?)",
                [(e, e, e, radii.get(e, e), None) for e in environments],
            )
        return path

    return build


#: The compound table, for a fixture that holds the property tables alone.
#: :data:`_PROPERTY_SCHEMA` leaves it out so that it can also be layered onto a
#: database :data:`_PAIR_SCHEMA` has already built.
_COMPOUND_SCHEMA = """
CREATE TABLE compound (
    id INTEGER PRIMARY KEY,
    public_id VARCHAR(255) NOT NULL UNIQUE,
    input_smiles VARCHAR(255) NOT NULL,
    clean_smiles VARCHAR(255) NOT NULL,
    clean_num_heavies INTEGER NOT NULL
);
"""

#: The property tables ``get_property_nodes``, ``get_compound_property_edges``
#: and the delta export read, as mmpdb declares them (mmpdblib/schema.sql).
#: ``compound_property`` has no UNIQUE constraint on
#: (compound_id, property_name_id) in the schema; ``mmpdb index`` writes one row
#: per pair all the same, which is what the export relies on and what a test can
#: therefore break on purpose. ``value`` is NOT NULL, which is why a missing
#: delta can only mean a missing row.
_PROPERTY_SCHEMA = """
CREATE TABLE property_name (
    id INTEGER PRIMARY KEY,
    name VARCHAR(255) NOT NULL UNIQUE
);
CREATE TABLE compound_property (
    id INTEGER PRIMARY KEY,
    compound_id INTEGER NOT NULL REFERENCES compound (id),
    property_name_id INTEGER NOT NULL REFERENCES property_name (id),
    value REAL NOT NULL
);
"""

#: mmpdb's aggregate statistics, read by the delta-versus-statistic agreement
#: check. Layered on a database :data:`_PAIR_SCHEMA` built, which holds the
#: ``rule_environment`` table this references.
#: The whole statistics table, as mmpdb declares it (mmpdblib/schema.sql), not
#: only the two columns the agreement check reads: ``get_fragment_fragment_edges``
#: selects every one of them, so a fixture holding a subset cannot be exported.
#: The extra columns are nullable and every insert names its columns, so a test
#: still writes only ``count`` and ``avg`` unless it wants more.
_STATISTICS_SCHEMA = """
CREATE TABLE rule_environment_statistics (
    id INTEGER PRIMARY KEY,
    rule_environment_id INTEGER NOT NULL REFERENCES rule_environment (id),
    property_name_id INTEGER NOT NULL REFERENCES property_name (id),
    count INTEGER NOT NULL,
    avg FLOAT,
    std FLOAT,
    kurtosis FLOAT,
    skewness FLOAT,
    min FLOAT,
    q1 FLOAT,
    median FLOAT,
    q3 FLOAT,
    max FLOAT,
    paired_t FLOAT,
    p_value FLOAT
);
"""


@pytest.fixture
def property_mmpdb(tmp_path):
    """Build a minimal mmpdb holding only the property tables.

    Call it with ``(public_ids, property_names, values)``, where ``values`` are
    ``(compound_id, property_name_id, value)`` tuples and both ids are 1-based
    positions in the two lists. A real build cannot be made to hold a property
    name that no compound has a value for -- ``mmpdb index`` decides that from
    which compounds survive fragmentation -- so writing the tables directly is
    the only way to pin it.
    """
    import sqlite3

    def build(public_ids, property_names, values, name="properties.mmpdb"):
        path = tmp_path / name
        with sqlite3.connect(path) as db:
            db.executescript(_COMPOUND_SCHEMA + _PROPERTY_SCHEMA)
            db.executemany(
                "INSERT INTO compound VALUES (?, ?, ?, ?, ?)",
                [
                    (i, public_id, "C" * i, "C" * i, i)
                    for i, public_id in enumerate(public_ids, start=1)
                ],
            )
            db.executemany(
                "INSERT INTO property_name VALUES (?, ?)",
                list(enumerate(property_names, start=1)),
            )
            db.executemany(
                "INSERT INTO compound_property (compound_id, property_name_id, "
                "value) VALUES (?, ?, ?)",
                list(values),
            )
        return path

    return build


@pytest.fixture
def delta_mmpdb(pair_mmpdb, tmp_path):
    """Build a minimal mmpdb holding pairs *and* the property values.

    Call it with ``(public_ids, pairs, property_names, values)``, where
    ``values`` are ``(compound_id, property_name_id, value)`` tuples and both
    ids are 1-based positions in the two lists; ``statistics`` adds
    ``(rule_environment_id, property_name_id, count, avg)`` rows for the
    agreement check, or a dict per row naming whichever columns a test wants to
    set -- which is how the significance and distribution statistics are given
    a value, those being NULL unless named. Written directly rather than built
    by ``mmpdb index``,
    because the point of these tests is to pin a chosen pair of values and the
    sign of the difference between them, which a real build cannot be asked for.
    """
    import sqlite3

    def build(public_ids, pairs, property_names, values, statistics=(),
              name="deltas.mmpdb"):
        path = pair_mmpdb(public_ids, pairs, name=name)
        with sqlite3.connect(path) as db:
            db.executescript(_PROPERTY_SCHEMA + _STATISTICS_SCHEMA)
            db.executemany(
                "INSERT INTO property_name VALUES (?, ?)",
                list(enumerate(property_names, start=1)),
            )
            db.executemany(
                "INSERT INTO compound_property (compound_id, property_name_id, "
                "value) VALUES (?, ?, ?)",
                list(values),
            )
            db.executemany(
                "INSERT INTO rule_environment_statistics (rule_environment_id, "
                "property_name_id, count, avg) VALUES (?, ?, ?, ?)",
                [row for row in statistics if not isinstance(row, dict)],
            )
            for row in (row for row in statistics if isinstance(row, dict)):
                columns = ", ".join(row)
                db.execute(
                    f"INSERT INTO rule_environment_statistics ({columns}) "
                    f"VALUES ({', '.join('?' * len(row))})",
                    list(row.values()),
                )
        return path

    return build


@pytest.fixture(scope="session")
def chembl_db() -> Path:
    if not CHEMBL_FIXTURE.exists():
        pytest.skip(
            f"{CHEMBL_FIXTURE} is missing; build it with "
            "'python tools/build_test_fixture.py -o tests/data/chembl_fixture.db'"
        )
    return CHEMBL_FIXTURE


@pytest.fixture
def settings(tmp_path, chembl_db) -> Settings:
    return Settings(
        chembl_sqlite_db=chembl_db,
        temp_dir=tmp_path / "work",
        cpu_cores=2,
    )
