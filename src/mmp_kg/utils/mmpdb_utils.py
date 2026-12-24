# -*- coding: utf-8 -*-
"""Drive the mmpdb command line tools and export graph elements.

mmpdb 3.0 replaced the old whitespace-delimited ``.fragment`` file with a
SQLite-backed ``.fragdb``; this module targets the 3.x pipeline:

    mmpdb fragment smiles.smi -o fragments.fragdb --delimiter comma
    mmpdb index fragments.fragdb --properties properties.tsv -o mmp.mmpdb
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
    out = guard_output_path(settings.ensure_temp_dir() / SMILES_FILENAME, settings)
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

#: Relations that denote an exact measurement. Anything else -- ``~``
#: (approximately), ``!=``, or any value ChEMBL adds later -- is not exact and
#: is excluded, so an unrecognised relation fails closed rather than being
#: averaged in as though it were a measurement.
EXACT_RELATIONS = frozenset({"="})


def drop_censored_measurements(
    frame: pd.DataFrame, settings: Settings | None = None
) -> pd.DataFrame:
    """Remove measurements that are not exact values.

    ChEMBL records detection-limit results as a threshold in
    ``standard_value`` with the direction in ``standard_relation``, so a result
    reported as ">11" is stored as 11. Averaging such a row, or feeding it to
    mmpdb, silently asserts an exact value that was never measured, and the
    error propagates into every rule statistic derived from it.

    Two policies:

    * **Default.** Censored relations (:data:`CENSORED_RELATIONS`) are
      excluded. Rows with no relation are kept, because in ChEMBL a null
      relation normally means an exact value and accounts for the great
      majority of measurements. Any other relation, such as ``~`` or ``!=``,
      is also excluded: it is not an exact value either.
    * **Strict** (``MMPKG_REQUIRE_EXACT_RELATION``). Only rows whose relation
      is exactly ``=`` are kept, as documented. Nothing is inferred.

    Strict mode needs the relation to be present to mean anything, so a frame
    with no ``standard_relation`` column is rejected rather than silently
    passed through.
    """
    settings = settings or get_settings()
    strict = settings.require_exact_relation

    if "standard_relation" not in frame.columns:
        if strict:
            raise ValueError(
                "MMPKG_REQUIRE_EXACT_RELATION is set but the data has no "
                "standard_relation column, so exact values cannot be "
                "identified. Unset it, or supply the column."
            )
        return frame

    relation = frame["standard_relation"].astype("string").str.strip()
    if strict:
        keep = relation.eq("=").fillna(False)
    else:
        keep = relation.isin(EXACT_RELATIONS) | relation.isna() | relation.eq("")

    dropped = int((~keep).sum())
    if dropped:
        counts = relation[~keep].fillna("(none)").replace("", "(none)").value_counts()
        _logger.warning(
            "Excluding %d of %d measurements as not exact values (%s)%s",
            dropped, len(frame),
            ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())),
            "; strict mode keeps only '='" if strict else "",
        )
    return frame.loc[keep]


def write_properties_file(assay_data: pd.DataFrame, settings: Settings | None = None) -> Path:
    """Pivot one column per assay into an mmpdb properties file.

    Missing measurements are written as ``*``, which mmpdb reads as "no value".
    Censored measurements are excluded; see :func:`drop_censored_measurements`.
    """
    settings = settings or get_settings()
    out = guard_output_path(settings.ensure_temp_dir() / PROPERTIES_FILENAME, settings)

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
    """Absolute, symlink-free path, for comparing two paths for identity.

    Symlinks are followed because writing through a symlink writes to its
    target: a working file that is a symlink to the ChEMBL database would
    truncate the database itself.
    """
    return Path(path).expanduser().resolve()


def input_paths(settings: Settings | None = None) -> dict[Path, str]:
    """Paths the pipeline reads and must never write to, whatever its role.

    Protection of an input is unconditional. An earlier version let the
    fragment step waive it for its own target, which meant that pointing the
    ChEMBL path at the fragdb path waived protection of the source and then
    unlinked it.
    """
    settings = settings or get_settings()
    return {_resolve(settings.chembl_sqlite_db): "the ChEMBL database"}


def planned_output_paths(
    settings: Settings | None = None,
    mmpdb_file: Path | None = None,
    write_csv: bool = False,
    spec: tuple[dict, ...] = (),
) -> dict[str, Path]:
    """Every path the pipeline will write, by role, before anything is written."""
    settings = settings or get_settings()
    temp_dir = settings.temp_dir
    planned = {
        "the SMILES file": temp_dir / SMILES_FILENAME,
        "the properties file": temp_dir / PROPERTIES_FILENAME,
        "the fragment database": temp_dir / FRAGDB_FILENAME,
        "the mmpdb database": Path(mmpdb_file) if mmpdb_file else temp_dir / MMPDB_FILENAME,
    }
    if write_csv:
        for item in spec or NODE_EDGE_SPEC:
            planned[f"the {item['query']} CSV"] = temp_dir / f"{item['query']}.csv"
    return planned


def validate_paths(
    settings: Settings | None = None,
    mmpdb_file: Path | None = None,
    write_csv: bool = False,
    spec: tuple[dict, ...] = (),
) -> dict[str, Path]:
    """Check every planned output against the inputs and each other.

    Called before the first write, so a conflict stops the run while the
    source files are still intact.
    """
    settings = settings or get_settings()
    inputs = input_paths(settings)
    planned = planned_output_paths(settings, mmpdb_file, write_csv, spec)

    problems: list[str] = []
    for role, path in planned.items():
        resolved = _resolve(path)
        if resolved in inputs:
            problems.append(
                f"{role} ({path}) is {inputs[resolved]}"
            )

    by_resolved: dict[Path, list[str]] = {}
    for role, path in planned.items():
        by_resolved.setdefault(_resolve(path), []).append(role)
    for resolved, roles in by_resolved.items():
        if len(roles) > 1:
            problems.append(
                f"{' and '.join(sorted(roles))} are the same file ({resolved})"
            )

    if problems:
        raise ValueError(
            "Refusing to run: the configured paths would overwrite each other "
            "or an input. " + "; ".join(problems)
            + ". Choose a different --temp-dir or --mmpdb-file."
        )
    return {role: _resolve(path) for role, path in planned.items()}


def guard_output_path(output: Path, settings: Settings | None = None,
                      extra: tuple[Path, ...] = ()) -> Path:
    """Refuse to write ``output`` if it is one of the pipeline's inputs.

    A per-write backstop; :func:`validate_paths` is the up-front check that
    also catches two outputs colliding with each other.
    """
    settings = settings or get_settings()
    target = _resolve(output)
    protected = dict(input_paths(settings))
    protected.update({_resolve(e): "an input file" for e in extra})
    if target in protected:
        raise ValueError(
            f"Refusing to write to {output}: that path is {protected[target]}. "
            f"Choose a different path."
        )
    return target


#: Bumped when the meaning of a recorded field changes, so that a database
#: built by an older version is treated as unverifiable rather than compared
#: against fields that meant something different.
PROVENANCE_VERSION = 2


def provenance_record(
    document_ids: Sequence[str],
    settings: Settings | None = None,
) -> dict:
    """The inputs that determine a build's contents.

    ``document_ids`` are canonical CHEMBL document ids, not a dump's local
    integer keys: the local keys are reused between dumps, so two different
    documents can both be ``doc_id=1``.
    """
    settings = settings or get_settings()
    return {
        "version": PROVENANCE_VERSION,
        "documents": sorted(str(d) for d in document_ids),
        "assay_types": sorted(settings.assay_types),
        "require_exact_relation": bool(settings.require_exact_relation),
    }


def provenance_digest(record: dict) -> str:
    """A short, fixed-length digest of a provenance record.

    Fixed length matters: mmpdb's title column is capped, and a title that
    listed the fields in full could be truncated, which previously dropped the
    assay types and made that part of the check pass vacuously.
    """
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def build_title(
    document_ids: Sequence[str] | None = None,
    settings: Settings | None = None,
) -> str:
    """Encode provenance into the mmpdb dataset title.

    mmpdb stores the title inside the database, so provenance travels with the
    file. The digest comes first so that it survives truncation; the readable
    fields that follow are for humans and may be cut.
    """
    record = provenance_record(document_ids or [], settings)
    parts = [f"mmp_kg v{PROVENANCE_VERSION}", f"digest={provenance_digest(record)}"]
    if record["documents"]:
        parts.append("docs=" + ",".join(record["documents"]))
    parts.append("assay_types=" + ",".join(record["assay_types"]))
    if record["require_exact_relation"]:
        parts.append("exact_only=1")
    return " ".join(parts)[:255]


def parse_title(title: str) -> dict[str, str]:
    """Read back what :func:`build_title` wrote."""
    out: dict[str, str] = {}
    for token in str(title or "").split():
        if "=" in token:
            key, _, value = token.partition("=")
            out[key] = value
    return out


def read_provenance(mmpdb_file: Path) -> dict[str, str]:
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
    guard_output_path(fragdb_file, settings)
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
    document_ids: Sequence[str] | None = None,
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
            "--title", build_title(document_ids, settings),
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
            target = guard_output_path(
                settings.ensure_temp_dir() / f"{query}.csv", settings
            )
            df.to_csv(target, index=False)
            _logger.info("  wrote %s (%d rows)", target, len(df))
    return frames
