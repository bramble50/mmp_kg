#!/usr/bin/env python
"""Build an mmp_kg graph from a wide per-compound CSV instead of from ChEMBL.

    tools/load_tabular.py --csv expansion_data_raw.csv --dataset expansionrx \
        --document-id EXPANSIONRX1 --mmpdb-file /path/out.mmpdb

The pipeline, the export and the Neo4j load are the same ones
``create_graph`` uses -- only the fetch differs, so a graph built this way is
separable by document alongside a ChEMBL build in the same database.

``--dataset`` names a built-in endpoint spec. Add one by extending
``mmp_kg.connectors.tabular_csv``: the spec is what states the units and
organism a CSV header does not, and those cannot be guessed.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mmp_kg.connectors import tabular_csv
from mmp_kg.create_graph import run_pipeline
from mmp_kg.settings import get_settings, set_settings

DATASETS = {
    "expansionrx": tabular_csv.EXPANSIONRX_ENDPOINTS,
}


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--csv", "csv_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dataset", type=click.Choice(sorted(DATASETS)), default="expansionrx",
              show_default=True, help="Which built-in endpoint spec to apply.")
@click.option("--document-id", default=None,
              help="Document id the measurements are attributed to. "
                   "Defaults to the dataset name upper-cased.")
@click.option("--endpoint", "wanted", multiple=True,
              help="Restrict to these CSV columns; repeatable. Default: all of them. "
                   "The rule-statistics export holds one row per rule environment "
                   "per property column, so the column count, not the compound "
                   "count, is what decides whether a build fits in memory.")
@click.option("--smiles-column", default="SMILES", show_default=True)
@click.option("--id-column", default="Molecule Name", show_default=True,
              help="Column identifying the compound; '' to key on row position.")
@click.option("--mmpdb-file", type=click.Path(path_type=Path))
@click.option("--temp-dir", type=click.Path(path_type=Path))
@click.option("--skip-mmpdb", is_flag=True, help="Reuse an existing mmpdb database.")
@click.option("--force-reuse", is_flag=True)
@click.option("--write-csv", is_flag=True)
@click.option("--no-load", is_flag=True, help="Build and export, but do not write to Neo4j.")
@click.option("-v", "--verbose", count=True)
def cli(csv_path, dataset, document_id, wanted, smiles_column, id_column, mmpdb_file,
        temp_dir, skip_mmpdb, force_reuse, write_csv, no_load, verbose):
    """Load a wide per-compound CSV into the matched molecular pair graph."""
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbose, logging.DEBUG)
    logging.basicConfig(
        level=level, stream=sys.stdout,
        format="[%(asctime)s] %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    settings = get_settings()
    if temp_dir:
        settings = settings.model_copy(update={"temp_dir": temp_dir})
        set_settings(settings)

    document_id = document_id or dataset.upper()
    specs = list(DATASETS[dataset])
    if wanted:
        known = {s.column for s in specs}
        unknown = sorted(set(wanted) - known)
        if unknown:
            raise click.ClickException(
                f"--endpoint {unknown} not in the {dataset} spec; it has "
                f"{sorted(known)}."
            )
        specs = [s for s in specs if s.column in set(wanted)]

    assay_data = tabular_csv.read_wide_csv(
        csv_path,
        specs,
        document_id=document_id,
        smiles_column=smiles_column,
        id_column=id_column or None,
    )

    summary = run_pipeline(
        [document_id], assay_data, settings,
        mmpdb_file=mmpdb_file, skip_mmpdb=skip_mmpdb,
        write_csv=write_csv, load=not no_load, force_reuse=force_reuse,
    )
    click.echo(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    cli()
