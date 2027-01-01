"""Reading a wide per-compound CSV into the frame the pipeline consumes.

The risks worth pinning are the quiet ones. A header that is not a valid
Python identifier is the normal case in these datasets, not the exception, and
an iteration that mangles it would drop whole endpoints while reporting a
plausible row count. A censored value must keep its direction, because the
downstream tells a threshold from a measurement by ``standard_relation`` and
nothing else. And a cell that is not a number must be dropped rather than
coerced, or a dataset's own "not determined" marker becomes a measurement.
"""

from __future__ import annotations

import pytest

from mmp_kg.connectors import tabular_csv
from mmp_kg.connectors.tabular_csv import EndpointSpec, read_wide_csv

SPECS = [
    EndpointSpec("LogD", "LogD7.4", None, None, "P"),
    EndpointSpec("HLM CLint", "CLint", "mL.min-1.kg-1", "Homo sapiens"),
    EndpointSpec("Caco-2 Permeability Papp A>B", "Papp", "10^-6 cm/s", None),
]


def write_csv(tmp_path, rows, header=None):
    header = header or "Molecule Name,SMILES,LogD,HLM CLint,Caco-2 Permeability Papp A>B"
    path = tmp_path / "wide.csv"
    path.write_text(header + "\n" + "\n".join(rows) + "\n")
    return path


def test_reads_a_column_whose_name_is_not_an_identifier(tmp_path):
    """The Caco-2 column must survive.

    ``itertuples`` renames it to a positional field, which is why the reader
    does not use it: the column would silently contribute nothing while the
    other two read correctly, so the frame would look right at a glance.
    """
    path = write_csv(tmp_path, ["E-1,CCO,1.5,56.4,4.16"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")

    types = set(frame["standard_type"])
    assert types == {"LogD7.4", "CLint", "Papp"}
    papp = frame[frame["standard_type"] == "Papp"].iloc[0]
    assert papp["standard_value"] == pytest.approx(4.16)
    assert papp["standard_units"] == "10^-6 cm/s"


def test_censored_values_keep_their_direction(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,>4.0,<3.1,4.16"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")

    by_type = frame.set_index("standard_type")
    assert by_type.loc["LogD7.4", "standard_relation"] == ">"
    assert by_type.loc["LogD7.4", "standard_value"] == pytest.approx(4.0)
    assert by_type.loc["CLint", "standard_relation"] == "<"
    assert by_type.loc["CLint", "standard_value"] == pytest.approx(3.1)
    # The uncensored one is not marked censored by association.
    assert by_type.loc["Papp", "standard_relation"] == "="


def test_unparseable_cells_are_dropped_not_coerced(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,ND,56.4,n/a"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")

    assert set(frame["standard_type"]) == {"CLint"}
    assert len(frame) == 1


def test_empty_cells_contribute_nothing(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,,56.4,"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")
    assert len(frame) == 1
    assert frame.iloc[0]["standard_type"] == "CLint"


def test_a_compound_on_two_rows_is_one_compound(tmp_path):
    """Keyed on the identifier, not the row, so molregno does not split."""
    path = write_csv(tmp_path, ["E-1,CCO,1.5,,", "E-1,CCO,,56.4,"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")
    assert frame["molregno"].nunique() == 1
    assert len(frame) == 2


def test_without_an_id_column_rows_stay_distinct(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,1.5,,", "E-2,CCC,2.5,,"])
    frame = read_wide_csv(path, SPECS, "D1", id_column=None)
    assert frame["molregno"].nunique() == 2


def test_rows_without_smiles_are_dropped(tmp_path):
    path = write_csv(tmp_path, ["E-1,,1.5,,", "E-2,CCC,2.5,,"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")
    assert len(frame) == 1
    assert frame.iloc[0]["canonical_smiles"] == "CCC"


def test_assay_concat_matches_the_chembl_shape(tmp_path):
    """The property column name must be built the way chembl_sql builds it.

    ``write_properties_file`` turns ``assay_concat`` into the header, and
    ``BuildEndpoints.from_assay_data`` reads the endpoint off the same value,
    so the two sources have to agree in shape or the decomposition misses.
    """
    path = write_csv(tmp_path, ["E-1,CCO,1.5,56.4,4.16"])
    frame = read_wide_csv(path, SPECS, "D1", id_column="Molecule Name",
                          first_assay_id=9000)

    concat = set(frame["assay_concat"])
    # Columns are numbered in sorted order of the column name, so the
    # identifier is stable between runs rather than depending on the order the
    # spec list happens to be written in. Here that is
    # "Caco-2 Permeability Papp A>B" < "HLM CLint" < "LogD".
    assert concat == {
        "9000 Papp 10^-6 cm/s none",
        "9001 CLint mL.min-1.kg-1 Homo sapiens",
        "9002 LogD7.4 none none",
    }


def test_an_absent_column_is_an_error_not_a_silent_skip(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,1.5,56.4,4.16"],
                     header="Molecule Name,SMILES,LogD")
    with pytest.raises(ValueError, match="has no column"):
        read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")


def test_an_absent_smiles_column_is_an_error(tmp_path):
    path = write_csv(tmp_path, ["E-1,1.5"], header="Molecule Name,LogD")
    with pytest.raises(ValueError, match="has no 'SMILES' column"):
        read_wide_csv(path, [SPECS[0]], "D1", id_column="Molecule Name")


def test_a_file_with_no_measurements_is_an_error(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,,,"])
    with pytest.raises(ValueError, match="no measurements"):
        read_wide_csv(path, SPECS, "D1", id_column="Molecule Name")


def test_the_document_id_reaches_every_row(tmp_path):
    path = write_csv(tmp_path, ["E-1,CCO,1.5,56.4,4.16"])
    frame = read_wide_csv(path, SPECS, "EXPANSIONRX1", id_column="Molecule Name")
    assert set(frame["document_chembl_id"]) == {"EXPANSIONRX1"}


def test_expansionrx_spec_covers_the_published_endpoints():
    """Ten columns: the nine of the challenge plus RLM, which the raw file adds.

    The binding endpoints are percent *unbound*, and the names say so: a
    column read as "protein binding" without that is inverted.
    """
    specs = tabular_csv.EXPANSIONRX_ENDPOINTS
    assert len(specs) == 10
    organisms = {s.column: s.organism for s in specs}
    assert organisms["HLM CLint"] == "Homo sapiens"
    assert organisms["MLM CLint"] == "Mus musculus"
    assert organisms["RLM CLint"] == "Rattus norvegicus"
    # logD is cell-free, so naming an organism would make one assay look like
    # two endpoints when pooled against another source's logD.
    assert organisms["LogD"] is None
    assert all("unbound" in s.standard_type for s in specs
               if s.column in {"MPPB", "MBPB", "MGMB"})


def test_human_and_mouse_clearance_are_different_endpoints(tmp_path):
    """The organism is what separates them; without it they would pool."""
    header = "Molecule Name,SMILES,HLM CLint,MLM CLint"
    specs = [
        EndpointSpec("HLM CLint", "CLint", "mL.min-1.kg-1", "Homo sapiens"),
        EndpointSpec("MLM CLint", "CLint", "mL.min-1.kg-1", "Mus musculus"),
    ]
    path = write_csv(tmp_path, ["E-1,CCO,56.4,182.3"], header=header)
    frame = read_wide_csv(path, specs, "D1", id_column="Molecule Name")
    assert frame["assay_concat"].nunique() == 2
    assert frame["assay_id"].nunique() == 2
