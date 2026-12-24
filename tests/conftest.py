# -*- coding: utf-8 -*-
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
