# -*- coding: utf-8 -*-
"""Drive the mmpdb command line tools and export graph elements.

mmpdb 3.0 replaced the old whitespace-delimited ``.fragment`` file with a
SQLite-backed ``.fragdb``; this module targets the 3.x pipeline:

    mmpdb fragment smiles.smi -o fragments.fragdb --delimiter comma
    mmpdb index fragments.fragdb --properties properties.tsv -o mmp.mmpdb
"""

from __future__ import annotations

import importlib.util
import logging
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

from mmp_kg.connectors import get_dbase
from mmp_kg.settings import Settings, get_settings
from mmp_kg.utils.other_utils import run_and_log_process

_logger = logging.getLogger(__name__)

SMILES_FILENAME = "smiles.smi"
PROPERTIES_FILENAME = "properties.tsv"
FRAGDB_FILENAME = "fragments.fragdb"
MMPDB_FILENAME = "mmp.mmpdb"

# Graph elements exported from the mmpdb database, in load order.
# ``query`` names a template in mmp_kg.connectors.mmpdb_sql.QUERIES.
NODE_EDGE_SPEC: tuple[dict, ...] = (
    {"kind": "nodes", "label": "Compound", "query": "get_compound_nodes", "key": "compound_id"},
    {"kind": "nodes", "label": "Fragment", "query": "get_fragment_nodes", "key": "fragment_id"},
    {"kind": "nodes", "label": "Environment", "query": "get_environment_nodes", "key": "environment_id"},
    {"kind": "edges", "type": "IS_MMP_OF", "query": "get_compound_compound_edges",
     "start": "Compound", "end": "Compound"},
    {"kind": "edges", "type": "IS_FRAGMENT_OF", "query": "get_compound_fragment_edges",
     "start": "Compound", "end": "Fragment"},
    {"kind": "edges", "type": "IS_IN_ENVIRONMENT", "query": "get_fragment_environment_edges",
     "start": "Fragment", "end": "Environment"},
    {"kind": "edges", "type": "MMP_RULE_ENVIRONMENT", "query": "get_fragment_fragment_edges",
     "start": "Fragment", "end": "Fragment"},
)


def _require_mmpdb() -> list[str]:
    """Locate the mmpdb command.

    Prefers a console script on PATH, then one alongside the running
    interpreter (so an activated-or-not virtualenv works), and finally falls
    back to ``python -m mmpdblib``.
    """
    exe = shutil.which("mmpdb")
    if exe:
        return [exe]

    candidate = Path(sys.executable).with_name("mmpdb")
    if candidate.exists():
        return [str(candidate)]

    if importlib.util.find_spec("mmpdblib") is not None:
        return [sys.executable, "-m", "mmpdblib"]

    raise RuntimeError(
        "The 'mmpdb' command was not found. Install it with "
        "'pip install mmpdb' (3.1.6 or newer)."
    )


def sanitise_property_name(name: str) -> str:
    """Make an assay label safe to use as a property column and graph value."""
    cleaned = re.sub(r"\s+", "_", str(name).strip())
    return re.sub(r"[^A-Za-z0-9_.+-]", "", cleaned)


def write_smiles_file(assay_data: pd.DataFrame, settings: Settings | None = None) -> Path:
    """Write the deduplicated SMILES file mmpdb fragments from."""
    settings = settings or get_settings()
    out = settings.ensure_temp_dir() / SMILES_FILENAME
    smiles = (
        assay_data[["canonical_smiles", "molregno"]]
        .dropna()
        .drop_duplicates(subset=["molregno"])
    )
    # mmpdb reads "<smiles><delimiter><id>"; no header.
    smiles.to_csv(out, header=False, index=False)
    _logger.info("Wrote %d structures to %s", len(smiles), out)
    return out


def write_properties_file(assay_data: pd.DataFrame, settings: Settings | None = None) -> Path:
    """Pivot one column per assay into an mmpdb properties file.

    Missing measurements are written as ``*``, which mmpdb reads as "no value".
    """
    settings = settings or get_settings()
    out = settings.ensure_temp_dir() / PROPERTIES_FILENAME

    frame = assay_data.copy()
    frame["assay_concat"] = frame["assay_concat"].map(sanitise_property_name)
    frame["standard_value"] = pd.to_numeric(frame["standard_value"], errors="coerce")

    pivot = frame.pivot_table(
        index="molregno",
        columns="assay_concat",
        values="standard_value",
        aggfunc="mean",          # several measurements of one compound -> mean
    )
    pivot = pivot.reset_index().rename(columns={"molregno": "ID"})
    # Format as text so NaN can become mmpdb's '*' sentinel.
    body = pivot.astype(object).where(pivot.notna(), "*")
    body.to_csv(out, sep="\t", index=False)
    _logger.info(
        "Wrote properties for %d compounds across %d assays to %s",
        len(pivot), len(pivot.columns) - 1, out,
    )
    return out


def run_smiles_fragment(
    assay_data: pd.DataFrame,
    settings: Settings | None = None,
    fragdb_file: Path | None = None,
) -> Path:
    """Run ``mmpdb fragment`` and return the path to the fragdb."""
    settings = settings or get_settings()
    smiles_file = write_smiles_file(assay_data, settings)
    fragdb_file = fragdb_file or settings.ensure_temp_dir() / FRAGDB_FILENAME
    if fragdb_file.exists():
        fragdb_file.unlink()

    command = [
        *_require_mmpdb(), "fragment", str(smiles_file),
        "-o", str(fragdb_file),
        "--delimiter", "comma",
        "-j", str(settings.cpu_cores),
    ]
    rc = run_and_log_process(command)
    if rc != 0:
        raise RuntimeError(f"'mmpdb fragment' failed with exit code {rc}")
    return fragdb_file


def run_mmpdb_index(
    assay_data: pd.DataFrame,
    settings: Settings | None = None,
    fragdb_file: Path | None = None,
    mmpdb_file: Path | None = None,
) -> Path:
    """Run ``mmpdb index`` over the fragdb and return the mmpdb path."""
    settings = settings or get_settings()
    temp_dir = settings.ensure_temp_dir()
    fragdb_file = fragdb_file or temp_dir / FRAGDB_FILENAME
    mmpdb_file = mmpdb_file or temp_dir / MMPDB_FILENAME
    if not Path(fragdb_file).exists():
        raise FileNotFoundError(
            f"No fragment database at {fragdb_file}; run run_smiles_fragment first."
        )
    if Path(mmpdb_file).exists():
        Path(mmpdb_file).unlink()

    properties_file = write_properties_file(assay_data, settings)
    command = [
        *_require_mmpdb(), "index", str(fragdb_file),
        "--properties", str(properties_file),
        "-o", str(mmpdb_file),
        "--title", "mmp_kg",
    ]
    rc = run_and_log_process(command)
    if rc != 0:
        raise RuntimeError(f"'mmpdb index' failed with exit code {rc}")
    return Path(mmpdb_file)


def export_graph_elements(
    mmpdb_file: Path,
    settings: Settings | None = None,
    spec: tuple[dict, ...] = NODE_EDGE_SPEC,
    write_csv: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run every export query against the mmpdb database.

    Returns a mapping of query name -> DataFrame. CSVs are written only when
    ``write_csv`` is set; the Neo4j loader consumes the DataFrames directly.
    """
    settings = settings or get_settings()
    mmpdb = get_dbase("mmpdb", db_path=mmpdb_file)
    frames: dict[str, pd.DataFrame] = {}

    for item in spec:
        query = item["query"]
        _logger.info("Exporting %s ...", query)
        df = mmpdb.make_query(query)
        frames[query] = df
        if write_csv:
            target = settings.ensure_temp_dir() / f"{query}.csv"
            df.to_csv(target, index=False)
            _logger.info("  wrote %s (%d rows)", target, len(df))
    return frames
