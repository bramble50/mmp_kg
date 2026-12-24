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
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Sequence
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
# ``key`` is the globally stable identity for the element; see
# mmp_kg.connectors.mmpdb_sql for why mmpdb's integer row ids are not used.
NODE_EDGE_SPEC: tuple[dict, ...] = (
    {"kind": "nodes", "label": "Compound", "query": "get_compound_nodes", "key": "public_id"},
    {"kind": "nodes", "label": "Fragment", "query": "get_fragment_nodes", "key": "smiles"},
    {"kind": "nodes", "label": "Environment", "query": "get_environment_nodes", "key": "smarts"},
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


#: ChEMBL ``standard_relation`` values that mark a measurement as censored,
#: i.e. a detection-limit threshold rather than an exact value.
CENSORED_RELATIONS = frozenset({"<", ">", "<=", ">=", "<<", ">>"})


def drop_censored_measurements(
    frame: pd.DataFrame, settings: Settings | None = None
) -> pd.DataFrame:
    """Remove censored measurements before they enter exact-value statistics.

    ChEMBL records detection-limit results as a threshold in
    ``standard_value`` with the direction in ``standard_relation``, so a result
    reported as ">11" is stored as 11. Averaging such a row, or feeding it to
    mmpdb, silently asserts an exact value that was never measured, and the
    error propagates into every rule statistic derived from it.

    Rows whose relation is missing are kept by default: in ChEMBL a null
    relation usually means an exact value, and in the AstraZeneca DMPK set it
    accounts for the great majority of measurements. Set
    ``MMPKG_REQUIRE_EXACT_RELATION`` to keep only rows explicitly marked "=".
    """
    settings = settings or get_settings()
    if "standard_relation" not in frame.columns:
        return frame

    relation = frame["standard_relation"].astype("string").str.strip()
    censored = relation.isin(CENSORED_RELATIONS)
    unknown = relation.isna() | (relation == "")

    drop = censored | (unknown if settings.require_exact_relation else False)
    if drop.any():
        by_relation = (
            relation[censored].value_counts().to_dict() if censored.any() else {}
        )
        _logger.warning(
            "Excluding %d of %d measurements as censored (%s)%s",
            int(drop.sum()), len(frame),
            ", ".join(f"{k}: {v}" for k, v in sorted(by_relation.items())) or "none",
            "; unknown relations also excluded" if settings.require_exact_relation else "",
        )
    return frame.loc[~drop]


def write_properties_file(assay_data: pd.DataFrame, settings: Settings | None = None) -> Path:
    """Pivot one column per assay into an mmpdb properties file.

    Missing measurements are written as ``*``, which mmpdb reads as "no value".
    Censored measurements are excluded; see :func:`drop_censored_measurements`.
    """
    settings = settings or get_settings()
    out = settings.ensure_temp_dir() / PROPERTIES_FILENAME

    frame = drop_censored_measurements(assay_data.copy(), settings)
    frame = frame.copy()
    frame["assay_concat"] = frame["assay_concat"].map(sanitise_property_name)
    frame["standard_value"] = pd.to_numeric(frame["standard_value"], errors="coerce")

    if frame.empty:
        raise ValueError(
            "No exact measurements remain after excluding censored values; "
            "nothing to index."
        )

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


def _resolve(path: Path | str) -> Path:
    """Absolute, symlink-free path, for comparing two paths for identity."""
    return Path(path).expanduser().resolve()


def guard_output_path(output: Path, settings: Settings | None = None,
                      extra: tuple[Path, ...] = (),
                      allow: tuple[Path, ...] = ()) -> Path:
    """Refuse an output path that would overwrite one of our inputs.

    ``mmpdb index -o`` replaces whatever is at the destination. Pointing it at
    the ChEMBL dump destroys it: the ChEMBL tables are simply replaced by
    mmpdb's. Symlinks and ``..`` are resolved first so an aliased path is still
    caught.

    ``allow`` names paths this particular step is entitled to write, so the
    fragment step can write the fragdb that the index step must not clobber.
    """
    settings = settings or get_settings()
    target = _resolve(output)
    permitted = {_resolve(a) for a in allow}
    protected = {
        _resolve(settings.chembl_sqlite_db): "the ChEMBL database",
        _resolve(settings.temp_dir / SMILES_FILENAME): "the SMILES file",
        _resolve(settings.temp_dir / PROPERTIES_FILENAME): "the properties file",
        _resolve(settings.temp_dir / FRAGDB_FILENAME): "the fragment database",
        **{_resolve(e): "an input file" for e in extra},
    }
    for path in permitted:
        protected.pop(path, None)
    if target in protected:
        raise ValueError(
            f"Refusing to write the mmpdb database to {output}: that path is "
            f"{protected[target]}. Choose a different --mmpdb-file."
        )
    return target


def build_title(doc_ids: Sequence[int | str] | None = None,
                assay_types: Sequence[str] | None = None) -> str:
    """Encode provenance into the mmpdb dataset title.

    mmpdb stores the title inside the database, so provenance travels with the
    file and cannot be separated from it, unlike a sidecar record.
    """
    parts = ["mmp_kg"]
    if doc_ids:
        parts.append("docs=" + ",".join(str(d) for d in doc_ids))
    if assay_types:
        parts.append("assay_types=" + ",".join(sorted(assay_types)))
    return " ".join(parts)[:255]


def parse_title(title: str) -> dict[str, list[str]]:
    """Read back what :func:`build_title` wrote."""
    out: dict[str, list[str]] = {}
    for token in str(title or "").split():
        if "=" in token:
            key, _, value = token.partition("=")
            out[key] = [v for v in value.split(",") if v]
    return out


def read_provenance(mmpdb_file: Path) -> dict[str, list[str]]:
    """Provenance recorded in an existing mmpdb database's title."""
    from mmp_kg.connectors import get_dbase

    info = get_dbase("mmpdb", db_path=mmpdb_file).make_query("get_dataset")
    if info.empty:
        return {}
    return parse_title(info.iloc[0]["title"])


def run_smiles_fragment(
    assay_data: pd.DataFrame,
    settings: Settings | None = None,
    fragdb_file: Path | None = None,
) -> Path:
    """Run ``mmpdb fragment`` and return the path to the fragdb."""
    settings = settings or get_settings()
    smiles_file = write_smiles_file(assay_data, settings)
    fragdb_file = Path(fragdb_file or settings.ensure_temp_dir() / FRAGDB_FILENAME)
    guard_output_path(fragdb_file, settings, allow=(fragdb_file,))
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
    doc_ids: Sequence[int | str] | None = None,
) -> Path:
    """Run ``mmpdb index`` over the fragdb and return the mmpdb path.

    The database is built into a temporary file beside the destination and
    moved into place only once indexing has succeeded, so a failed rebuild
    cannot destroy a previously valid output.
    """
    settings = settings or get_settings()
    temp_dir = settings.ensure_temp_dir()
    fragdb_file = Path(fragdb_file or temp_dir / FRAGDB_FILENAME)
    destination = guard_output_path(
        Path(mmpdb_file or temp_dir / MMPDB_FILENAME), settings, extra=(fragdb_file,)
    )
    if not fragdb_file.exists():
        raise FileNotFoundError(
            f"No fragment database at {fragdb_file}; run run_smiles_fragment first."
        )

    properties_file = write_properties_file(assay_data, settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mmpkg-") as staging:
        staged = Path(staging) / destination.name
        command = [
            *_require_mmpdb(), "index", str(fragdb_file),
            "--properties", str(properties_file),
            "-o", str(staged),
            "--title", build_title(doc_ids, settings.assay_types),
        ]
        rc = run_and_log_process(command)
        if rc != 0:
            raise RuntimeError(
                f"'mmpdb index' failed with exit code {rc}; "
                f"{destination} is unchanged."
            )
        if not staged.exists():
            raise RuntimeError(f"'mmpdb index' reported success but wrote no {staged}.")
        # os.replace is atomic within a filesystem, so the destination is
        # either the old database or the complete new one, never a partial.
        os.replace(staged, destination)
    return destination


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
