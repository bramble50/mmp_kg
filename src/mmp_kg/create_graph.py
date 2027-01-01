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
from mmp_kg.utils import (
    censoring,
    endpoints,
    mmpdb_utils,
    neo4j_loader,
    provenance,
)

_logger = logging.getLogger(__name__)


def fetch_assay_data(doc_ids: list[int | str], settings: Settings) -> pd.DataFrame:
    """Pull every measured compound for the given ChEMBL document(s).

    The returned frame carries ``document_chembl_id`` per measurement, so the
    document a compound was measured in survives into the graph. The dump's own
    integer ``doc_id`` is local to that dump and is therefore mapped to the
    canonical CHEMBL id here rather than carried on.
    """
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

    if "doc_id" in assay_data.columns:
        present = sorted(set(assay_data["doc_id"].dropna().astype(int)))
        canonical = dict(
            zip(present, chembl.canonical_document_ids(present), strict=True)
        )
        assay_data["document_chembl_id"] = (
            assay_data["doc_id"].map(canonical).astype("string")
        )
    return assay_data


def check_reuse_provenance(
    mmpdb_path: Path,
    document_ids: list[str],
    settings: Settings,
    assay_data=None,
    force: bool = False,
) -> bool:
    """Refuse to reuse an mmpdb database built from different inputs.

    Compares a digest of everything that determines the build's contents --
    canonical CHEMBL document ids, assay types and the exact-relation setting
    -- rather than comparing fields individually. A single digest cannot be
    weakened by a truncated title, and it cannot quietly skip a field that is
    absent.

    Returns whether the database was verified as this request's. With ``force``
    a mismatch is a warning rather than an error, so the caller has to know:
    the documents being asked for are then *not* the documents the database
    holds, and attributing its contents to them would be false.
    """
    recorded = mmpdb_utils.read_provenance(mmpdb_path)
    expected_record = mmpdb_utils.provenance_record(
        document_ids, settings, assay_data
    )
    expected = mmpdb_utils.provenance_digest(expected_record)

    if recorded.get("digest") == expected:
        return True

    recorded_version = recorded.get("version")
    if "digest" not in recorded:
        detail = (
            "it records no provenance digest, so it cannot be verified "
            "(built by an older version of mmp_kg, or not by mmp_kg at all)"
        )
    elif recorded_version != str(mmpdb_utils.PROVENANCE_VERSION):
        # Say so plainly: the inputs can match field for field while the
        # properties this version would build from them differ, and hunting a
        # change in the source data that is not there wastes the user's time.
        detail = (
            f"it was built by mmp_kg provenance version "
            f"{recorded_version or '(absent)'}, not "
            f"{mmpdb_utils.PROVENANCE_VERSION}, which builds different "
            f"properties from the same inputs"
        )
    else:
        # Report the differing fields where the title still carries them; the
        # digest is what decides, the readable fields only explain.
        wanted = {
            "docs": ",".join(expected_record["documents"]),
            "assay_types": ",".join(expected_record["assay_types"]),
            "exact_only": "1" if expected_record["require_exact_relation"] else None,
        }
        if recorded.get("docs") == ",".join(expected_record["documents"]):
            # Same documents, so the difference is in the data or the settings.
            wanted.pop("docs", None)
        differences = [
            f"{key} is {recorded.get(key, '(absent)')}, not {value or '(unset)'}"
            for key, value in wanted.items()
            if recorded.get(key) != value and not (value is None and key not in recorded)
        ]
        if differences:
            detail = "it was built with different inputs (" + "; ".join(differences) + ")"
        else:
            # Everything the title records matches, so what changed is the data
            # itself: the same documents and assays, revised in place.
            detail = (
                "the documents and settings match, but the measurements in the "
                "source have changed since it was built"
            )

    message = (
        f"The mmpdb database at {mmpdb_path} does not match this request: "
        f"{detail}. Rebuild it without --skip-mmpdb, or pass --force-reuse to "
        f"export it anyway."
    )
    if force:
        _logger.warning("%s", message)
        return False
    raise click.ClickException(message)


def build_graph(
    doc_ids: list[int | str],
    settings: Settings,
    mmpdb_file: Path | None = None,
    skip_mmpdb: bool = False,
    write_csv: bool = False,
    load: bool = True,
    force_reuse: bool = False,
) -> dict:
    """Run the pipeline end to end from ChEMBL and return a summary."""
    # Validate every path we will write before writing anything, so a
    # misconfiguration stops the run while the inputs are still intact --
    # here as well as inside run_pipeline, so that a bad path stops the run
    # before the ChEMBL read rather than after it.
    mmpdb_utils.validate_paths(settings, mmpdb_file, write_csv)

    chembl = get_dbase("chembl", db_path=settings.chembl_sqlite_db)
    resolved = chembl.resolve_doc_ids(doc_ids)
    documents = chembl.canonical_document_ids(resolved)
    assay_data = fetch_assay_data(doc_ids, settings)

    return run_pipeline(
        documents, assay_data, settings, mmpdb_file=mmpdb_file,
        skip_mmpdb=skip_mmpdb, write_csv=write_csv, load=load,
        force_reuse=force_reuse,
    )


def run_pipeline(
    documents: list[str],
    assay_data: pd.DataFrame,
    settings: Settings,
    mmpdb_file: Path | None = None,
    skip_mmpdb: bool = False,
    write_csv: bool = False,
    load: bool = True,
    force_reuse: bool = False,
) -> dict:
    """Fragment, index, export and load an already-fetched assay frame.

    Split out of :func:`build_graph` so that a source other than ChEMBL can
    feed the same pipeline. Everything downstream of the fetch reads the frame
    and nothing else, so a source only has to produce the columns
    :mod:`mmp_kg.connectors.tabular_csv` documents -- it does not have to be a
    SQL database, and it does not have to go through
    :class:`~mmp_kg.connectors.base_con.ChemDb`.

    ``documents`` are the canonical document ids the frame is attributed to;
    for a non-ChEMBL source they are whatever that source calls its datasets,
    and they reach the graph the same way, so a build stays separable by
    document.
    """
    # The validated mapping is used for the paths themselves, so a build and a
    # later --skip-mmpdb reuse agree on what "~/out.mmpdb" means.
    validated = mmpdb_utils.validate_paths(settings, mmpdb_file, write_csv)
    mmpdb_file = validated["the mmpdb database"]

    temp_dir = settings.ensure_temp_dir()

    provenance_verified = True
    if skip_mmpdb:
        mmpdb_path = Path(mmpdb_file or temp_dir / mmpdb_utils.MMPDB_FILENAME)
        if not mmpdb_path.exists():
            raise click.ClickException(
                f"--skip-mmpdb was given but no mmpdb database exists at {mmpdb_path}."
            )
        provenance_verified = check_reuse_provenance(
            mmpdb_path, documents, settings, assay_data, force=force_reuse
        )
        _logger.info("Reusing existing mmpdb database at %s", mmpdb_path)
    else:
        _logger.info("Fragmenting structures ...")
        fragdb = mmpdb_utils.run_smiles_fragment(assay_data, settings)
        _logger.info("Indexing matched molecular pairs ...")
        mmpdb_path = mmpdb_utils.run_mmpdb_index(
            assay_data, settings, fragdb_file=fragdb, mmpdb_file=mmpdb_file,
            document_ids=documents,
        )

    _logger.info("Exporting graph elements from %s", mmpdb_path)
    # The documents passed in reach the export and, through it, Neo4j.
    # Before this they stopped at the mmpdb title, so the graph could not be
    # split by document again once more than one had been loaded.
    #
    # Unless the database could not be verified as this request's: --force-reuse
    # exports it anyway, and the documents asked for are then not the documents
    # it holds. Labelling its compounds, fragments and statistics with them
    # would assert a provenance the data does not have -- and would do it
    # silently, which is worse than exporting nothing at all. The export goes
    # out unattributed instead.
    #
    # The censored measurements go the same way and for the same reason. The
    # record is derived from this run's assay data -- as the provenance is,
    # rather than threaded out of the indexing step, because the export needs
    # it whether or not this run built the database and a --skip-mmpdb run
    # writes no properties file at all -- and the report it produces counts
    # those measurements against the *database's* pairs. Where the database is
    # not this request's, that join relates two different datasets, so no
    # report is written rather than a wrong one.
    #
    # The endpoint decomposition is gated the same way and for the same
    # reason. What each property column measures is read from this run's assay
    # data, and the pooling evidence is measured from it; where the database is
    # not this request's, the evidence would describe a dataset the graph does
    # not hold, which is worse than carrying no endpoint fields at all.
    build_documents = None
    censored = None
    build_endpoints = None
    endpoint_evidence = None
    if provenance_verified:
        build_documents = provenance.BuildDocuments.from_assay_data(
            documents, assay_data
        )
        censored = censoring.CensoredMeasurements.from_assay_data(
            assay_data, settings
        )
        build_endpoints = endpoints.BuildEndpoints.from_assay_data(assay_data)
        endpoint_evidence = endpoints.evidence_for(censored, build_endpoints)
    else:
        _logger.warning(
            "Exporting %s without document provenance or a censoring report: "
            "it could not be verified as the database for document(s) %s, so "
            "attributing it to them would be false and counting this request's "
            "censored measurements against its pairs would describe neither "
            "dataset. Rebuild without --skip-mmpdb for an attributed graph.",
            mmpdb_path, ", ".join(documents) or "(none)",
        )
    frames = mmpdb_utils.export_graph_elements(
        mmpdb_path, settings, write_csv=write_csv, documents=build_documents,
        censored=censored, build_endpoints=build_endpoints,
        endpoint_evidence=endpoint_evidence,
    )
    summary = {
        "documents": documents if provenance_verified else [],
        "document_key": build_documents.key if build_documents else None,
        "provenance_verified": provenance_verified,
        "requested_documents": documents,
        "mmpdb_file": str(mmpdb_path),
        "exported": {name: len(df) for name, df in frames.items()},
        "endpoints": (
            {
                "columns": len(build_endpoints.columns),
                "endpoints": len(build_endpoints.by_endpoint()),
                "shared_endpoints": len(build_endpoints.shared_endpoints()),
                "candidate_pairs": (
                    0 if endpoint_evidence is None else len(endpoint_evidence)
                ),
            }
            if build_endpoints is not None else None
        ),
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
@click.option(
    "--property-scale", "property_scales", multiple=True,
    type=click.Choice(["raw", "log", "z"]),
    help=(
        "Scales to write for each assay; repeatable. Default: all three. "
        "'raw' is the ChEMBL value, 'log' the scale the quantity belongs on, "
        "'z' that scale standardised for comparison between properties."
    ),
)
@click.option(
    "--force-reuse", is_flag=True,
    help="With --skip-mmpdb, reuse the file even if its provenance does not match.",
)
@click.option("--write-csv", is_flag=True, help="Also write the exported elements as CSVs.")
@click.option("--no-load", is_flag=True, help="Build and export, but do not write to Neo4j.")
@click.option("-v", "--verbose", count=True, help="-v for INFO, -vv for DEBUG.")
def cli(doc_ids, mmpdb_file, skip_mmpdb, chembl_db, temp_dir, assay_types,
        property_scales, force_reuse, write_csv, no_load, verbose):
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
    if property_scales:
        overrides["property_scales"] = tuple(dict.fromkeys(property_scales))
    settings = Settings(**overrides) if overrides else get_settings()
    set_settings(settings)

    try:
        summary = build_graph(
            list(doc_ids), settings,
            mmpdb_file=mmpdb_file, skip_mmpdb=skip_mmpdb,
            write_csv=write_csv, load=not no_load, force_reuse=force_reuse,
        )
    except (ValueError, FileNotFoundError) as exc:
        # Report bad input as a CLI error rather than a traceback.
        raise click.ClickException(str(exc)) from exc

    click.echo("")
    click.echo(f"mmpdb database: {summary['mmpdb_file']}")
    if summary["provenance_verified"]:
        click.echo(f"Documents:      {', '.join(summary['documents']) or '(none)'}")
    else:
        click.echo(
            "Documents:      none attached -- the reused mmpdb database could "
            f"not be verified as the one for {', '.join(summary['requested_documents'])}"
        )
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
