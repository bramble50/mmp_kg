# -*- coding: utf-8 -*-
"""Command line entry point: ChEMBL -> mmpdb -> Neo4j.

    create_graph --doc-id CHEMBL3301361

Loads one graph, accumulating across however many documents are given; re-runs
are idempotent because everything is MERGEd.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import pandas as pd

from mmp_kg import __version__
from mmp_kg.connectors import get_dbase
from mmp_kg.settings import Settings, get_settings, set_settings
from mmp_kg.utils import mmpdb_utils, neo4j_loader

_logger = logging.getLogger(__name__)


def fetch_assay_data(doc_ids: list[int | str], settings: Settings) -> pd.DataFrame:
    """Pull every measured compound for the given ChEMBL document(s)."""
    chembl = get_dbase("chembl", db_path=settings.chembl_sqlite_db)
    resolved = chembl.resolve_doc_ids(doc_ids)
    _logger.info("Resolved document ids: %s", resolved)

    assays = chembl.make_query(
        "assays_for_docid", doc_ids=resolved, assay_types=list(settings.assay_types)
    )
    if assays.empty:
        raise click.ClickException(
            f"No assays of type {list(settings.assay_types)} for document(s) {resolved}."
        )
    _logger.info("Found %d assays", len(assays))

    assay_data = chembl.make_query(
        "assay_compounds_for_assay_ids", assay_ids=assays["assay_id"].tolist()
    )
    if assay_data.empty:
        raise click.ClickException("Assays found but no activity data attached to them.")
    _logger.info(
        "Found %d activities for %d compounds",
        len(assay_data), assay_data["molregno"].nunique(),
    )
    return assay_data


def build_graph(
    doc_ids: list[int | str],
    settings: Settings,
    mmpdb_file: Path | None = None,
    skip_mmpdb: bool = False,
    write_csv: bool = False,
    load: bool = True,
) -> dict:
    """Run the pipeline end to end and return a summary."""
    temp_dir = settings.ensure_temp_dir()
    assay_data = fetch_assay_data(doc_ids, settings)

    if skip_mmpdb:
        mmpdb_path = Path(mmpdb_file or temp_dir / mmpdb_utils.MMPDB_FILENAME)
        if not mmpdb_path.exists():
            raise click.ClickException(
                f"--skip-mmpdb was given but no mmpdb database exists at {mmpdb_path}."
            )
        _logger.info("Reusing existing mmpdb database at %s", mmpdb_path)
    else:
        _logger.info("Fragmenting structures ...")
        fragdb = mmpdb_utils.run_smiles_fragment(assay_data, settings)
        _logger.info("Indexing matched molecular pairs ...")
        mmpdb_path = mmpdb_utils.run_mmpdb_index(
            assay_data, settings, fragdb_file=fragdb, mmpdb_file=mmpdb_file
        )

    _logger.info("Exporting graph elements from %s", mmpdb_path)
    frames = mmpdb_utils.export_graph_elements(
        mmpdb_path, settings, write_csv=write_csv
    )
    summary = {
        "documents": list(doc_ids),
        "mmpdb_file": str(mmpdb_path),
        "exported": {name: len(df) for name, df in frames.items()},
    }

    if load:
        _logger.info("Loading into Neo4j at %s", settings.neo4j_uri)
        driver = neo4j_loader.connect(settings)
        try:
            summary["loaded"] = neo4j_loader.load_frames(frames, settings, driver=driver)
            summary["graph"] = neo4j_loader.graph_summary(driver, settings)
        finally:
            driver.close()
    return summary


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="mmp_kg")
@click.option(
    "--doc-id", "doc_ids", multiple=True, required=True,
    help="ChEMBL document id, numeric or CHEMBL-prefixed. Repeatable.",
)
@click.option(
    "--mmpdb-file", type=click.Path(path_type=Path),
    help="Where to write (or, with --skip-mmpdb, read) the mmpdb database.",
)
@click.option(
    "--skip-mmpdb", is_flag=True,
    help="Reuse an existing mmpdb database instead of rebuilding it.",
)
@click.option(
    "--chembl-db", type=click.Path(path_type=Path),
    help="Path to the ChEMBL SQLite dump (overrides MMPKG_CHEMBL_SQLITE_DB).",
)
@click.option(
    "--temp-dir", type=click.Path(path_type=Path),
    help="Directory for intermediate files (overrides MMPKG_TEMP_DIR).",
)
@click.option(
    "--assay-type", "assay_types", multiple=True,
    help="ChEMBL assay_type codes to include; default A (ADME) and P (physchem).",
)
@click.option("--write-csv", is_flag=True, help="Also write the exported elements as CSVs.")
@click.option("--no-load", is_flag=True, help="Build and export, but do not write to Neo4j.")
@click.option("-v", "--verbose", count=True, help="-v for INFO, -vv for DEBUG.")
def cli(doc_ids, mmpdb_file, skip_mmpdb, chembl_db, temp_dir, assay_types,
        write_csv, no_load, verbose):
    """Create a matched molecular pair knowledge graph from ChEMBL documents."""
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbose, logging.DEBUG)
    logging.basicConfig(
        level=level, stream=sys.stdout,
        format="[%(asctime)s] %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    overrides = {}
    if chembl_db:
        overrides["chembl_sqlite_db"] = chembl_db
    if temp_dir:
        overrides["temp_dir"] = temp_dir
    if assay_types:
        overrides["assay_types"] = tuple(assay_types)
    settings = Settings(**overrides) if overrides else get_settings()
    set_settings(settings)

    summary = build_graph(
        list(doc_ids), settings,
        mmpdb_file=mmpdb_file, skip_mmpdb=skip_mmpdb,
        write_csv=write_csv, load=not no_load,
    )

    click.echo("")
    click.echo(f"mmpdb database: {summary['mmpdb_file']}")
    click.echo("Exported:")
    for name, n in summary["exported"].items():
        click.echo(f"  {name:<34} {n:>9,}")
    if "graph" in summary:
        click.echo(f"Graph now contains ({settings.neo4j_database} @ {settings.neo4j_uri}):")
        for name, n in summary["graph"].items():
            click.echo(f"  {name:<34} {n:>9,}")
    else:
        click.echo("Neo4j load skipped (--no-load).")


if __name__ == "__main__":
    cli()
