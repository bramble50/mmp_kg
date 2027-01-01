"""Read a wide per-compound CSV into the frame the pipeline consumes.

Public ADMET datasets are almost always distributed as one row per compound
with one column per endpoint -- OpenADMET's ExpansionRx release, the Biogen
set on Polaris, and most Therapeutics Data Commons exports all have this
shape. ChEMBL's own tables are the other way round, one row per measurement,
so :mod:`mmp_kg.connectors.chembl_sql` produces the long frame directly and
this module has to melt a wide one into it.

What the rest of mmp_kg needs from a source is that frame and nothing else
(see :func:`mmp_kg.create_graph.run_pipeline`), so this is a plain reader
rather than a :class:`~mmp_kg.connectors.base_con.ChemDb`: there is no SQL to
template and no connection to hold.

Three things a CSV does not carry and a caller must supply, because guessing
any of them would put a wrong value in the graph:

* **What each column measured.** A header like ``HLM CLint`` names an assay in
  a project's own shorthand. The endpoint key mmp_kg pools on is
  ``(standard_type, standard_units, assay_organism)``, so each column needs all
  three stated. ``HLM`` and ``MLM`` differ only in the organism, and an
  endpoint key that dropped it would pool human and mouse clearance into one
  property.
* **The units.** Not every column states them, and
  :mod:`mmp_kg.utils.property_scaling` picks a transform by the quantity, so a
  solubility in uM and one in nM must not share a key.
* **The document id.** The graph separates datasets by document (see the
  design note in ``docs/``), and a CSV has no document. The caller names one.

Censoring survives: a value written ``<0.1`` or ``>1000`` keeps its direction
in ``standard_relation``, which is what
:func:`mmp_kg.utils.mmpdb_utils.split_censored_measurements` reads. A dataset
published with the modifiers stripped cannot have them recovered, so prefer
the publisher's raw file over an "ML-ready" one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_logger = logging.getLogger(__name__)

#: A value with an optional inequality in front, e.g. ``<0.1``. The direction
#: is kept separately rather than thrown away, because a threshold recorded as
#: an exact value asserts a measurement that was never made.
_VALUE = re.compile(r"^\s*(<=|>=|<|>|~)?\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$")


@dataclass(frozen=True)
class EndpointSpec:
    """What one CSV column measured.

    ``organism`` is the species the assay was run in, or ``None`` for a
    cell-free physicochemical measurement such as logD, where there is no
    organism to name and inventing one would make two identical assays look
    like two endpoints.
    """

    column: str
    standard_type: str
    standard_units: str | None = None
    organism: str | None = None
    assay_type: str = "A"
    description: str | None = None


def read_wide_csv(
    path: Path | str,
    specs: list[EndpointSpec],
    document_id: str,
    smiles_column: str = "SMILES",
    id_column: str | None = None,
    first_assay_id: int = 9000,
    first_molregno: int = 800_000,
) -> pd.DataFrame:
    """Melt a wide per-compound CSV into the long assay frame.

    One synthetic assay is minted per column in ``specs``. That is the honest
    representation of a dataset generated on one platform per endpoint, and it
    carries a consequence worth stating: a single-assay-per-endpoint source
    cannot answer a question that needs two assays measuring one endpoint, so
    it cannot settle the per-assay-task against endpoint-pooled comparison on
    its own.

    ``molregno`` and ``assay_id`` are synthetic integers. They are local to
    this build exactly as a ChEMBL dump's own integer keys are local to that
    dump, which is why the canonical identifier carried into the graph is
    ``document_chembl_id`` and the structure itself, never these.

    Rows whose SMILES is empty are dropped. Cells that are empty, or that do
    not parse as a number with an optional inequality, are dropped with a
    count logged rather than coerced, so a stray ``ND`` or ``n/a`` cannot
    become a value.
    """
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)

    if smiles_column not in frame.columns:
        raise ValueError(
            f"{path} has no {smiles_column!r} column; it carries "
            f"{sorted(frame.columns)}."
        )
    missing = [s.column for s in specs if s.column not in frame.columns]
    if missing:
        raise ValueError(
            f"{path} has no column(s) {missing}; it carries {sorted(frame.columns)}."
        )

    assay_ids = {
        spec.column: first_assay_id + i
        for i, spec in enumerate(sorted(specs, key=lambda s: s.column))
    }

    records: list[dict] = []
    unparsed: dict[str, int] = {}
    no_smiles = 0
    molregno_of: dict[str, int] = {}

    # to_dict("records") rather than itertuples: itertuples renames any column
    # that is not a valid Python identifier to a positional ``_1``, and these
    # datasets are full of them ("Caco-2 Permeability Papp A>B"), so the
    # lookups below would silently miss every such column.
    for position, row_map in enumerate(frame.to_dict("records")):
        smiles = (row_map.get(smiles_column) or "").strip()
        if not smiles:
            no_smiles += 1
            continue
        # Key the compound on its identifier where the file gives one, so a
        # compound measured on two rows is one compound; fall back to the row
        # position, which at least keeps them distinct.
        key = (row_map.get(id_column) or "").strip() if id_column else ""
        key = key or f"#{position}"
        molregno = molregno_of.setdefault(key, first_molregno + len(molregno_of))

        for spec in specs:
            raw = (row_map.get(spec.column) or "").strip()
            if not raw:
                continue
            match = _VALUE.match(raw)
            if not match:
                unparsed[spec.column] = unparsed.get(spec.column, 0) + 1
                continue
            relation, value = match.group(1) or "=", float(match.group(2))
            assay_id = assay_ids[spec.column]
            records.append({
                "molregno": molregno,
                "canonical_smiles": smiles,
                "standard_relation": relation,
                "standard_value": value,
                "standard_units": spec.standard_units,
                "standard_type": spec.standard_type,
                "assay_id": assay_id,
                "doc_id": 1,
                "document_chembl_id": document_id,
                "description": spec.description or f"{document_id} {spec.column}",
                "assay_organism": spec.organism,
                "assay_strain": None,
                "assay_cell_type": None,
                "assay_type": spec.assay_type,
                "tid": None,
                "target_chembl_id": None,
                # Built the same way chembl_sql's ``assay_concat`` is, so that
                # the property column names, and the endpoint decomposition
                # read off them, are identical in shape between the sources.
                "assay_concat": (
                    f"{assay_id} {spec.standard_type} "
                    f"{spec.standard_units or 'none'} {spec.organism or 'none'}"
                ),
            })

    if no_smiles:
        _logger.warning("Dropped %d row(s) of %s with no SMILES", no_smiles, path)
    for column, count in sorted(unparsed.items()):
        _logger.warning(
            "Dropped %d unparseable value(s) in column %r of %s", count, column, path
        )
    if not records:
        raise ValueError(f"{path} yielded no measurements for the given specs.")

    out = pd.DataFrame(records)
    _logger.info(
        "Read %d measurements for %d compounds across %d assay column(s) from %s",
        len(out), out["molregno"].nunique(), out["assay_concat"].nunique(), path,
    )
    return out


#: The OpenADMET-ExpansionRx release (Zenodo 10.5281/zenodo.21504733, CC-BY-4.0).
#:
#: Nine endpoints were in the blind challenge; RLM clearance was not, and is
#: present only in the raw file. Units follow the publisher's README. The
#: three binding columns are percent *unbound*, not percent bound, so a value
#: read as "protein binding" without that qualification is inverted.
EXPANSIONRX_ENDPOINTS: tuple[EndpointSpec, ...] = (
    EndpointSpec("LogD", "LogD7.4", None, None, "P"),
    EndpointSpec("KSOL", "Solubility", "uM", None, "P"),
    EndpointSpec("HLM CLint", "CLint", "mL.min-1.kg-1", "Homo sapiens"),
    EndpointSpec("RLM CLint", "CLint", "mL.min-1.kg-1", "Rattus norvegicus"),
    EndpointSpec("MLM CLint", "CLint", "mL.min-1.kg-1", "Mus musculus"),
    EndpointSpec("Caco-2 Permeability Papp A>B", "Papp", "10^-6 cm/s", None),
    EndpointSpec("Caco-2 Permeability Efflux", "EffluxRatio", None, None),
    EndpointSpec("MPPB", "PPB-unbound", "%", "Mus musculus"),
    EndpointSpec("MBPB", "BrainPB-unbound", "%", "Mus musculus"),
    EndpointSpec("MGMB", "MusclePB-unbound", "%", "Mus musculus"),
)
