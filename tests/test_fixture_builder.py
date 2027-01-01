"""The ChEMBL fixture builder: paging, retries and a complete database or none.

The builder is what CI runs before the test matrix, so a silent failure here
produces a smaller dataset and a suite that passes against it. These tests run
entirely offline: ``fetch`` is replaced, and no test touches the network.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import sqlite3
import urllib.error
from pathlib import Path

import pytest

BUILDER = Path(__file__).resolve().parents[1] / "tools" / "build_test_fixture.py"


@pytest.fixture(scope="module")
def builder():
    """Load the builder script, which is a tool rather than a package module."""
    spec = importlib.util.spec_from_file_location("build_test_fixture", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_sleeping(builder, monkeypatch):
    """Retry backoff must not make the suite wait."""
    monkeypatch.setattr(builder.time, "sleep", lambda _seconds: None)


def _page(rows: list[dict], total: int) -> dict:
    return {"activities": rows, "page_meta": {"total_count": total}}


# --------------------------------------------------------------------- paging
def test_pages_are_assembled_in_order(builder, monkeypatch):
    pages = [
        _page([{"activity_id": 1}, {"activity_id": 2}], 5),
        _page([{"activity_id": 3}, {"activity_id": 4}], 5),
        _page([{"activity_id": 5}], 5),
    ]
    calls = []

    def fake_fetch(path, retries=5, **params):
        calls.append(params["offset"])
        return pages[len(calls) - 1]

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    rows = builder.fetch_all("activity.json", "activities", page_size=2)
    assert [row["activity_id"] for row in rows] == [1, 2, 3, 4, 5]
    assert calls == [0, 2, 4]


def test_the_requested_page_size_is_used(builder, monkeypatch):
    seen = {}

    def fake_fetch(path, retries=5, **params):
        seen.update(params)
        return _page([{"activity_id": 1}], 1)

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    builder.fetch_all("activity.json", "activities", page_size=25)
    assert seen["limit"] == 25


def test_a_short_page_fails_rather_than_truncating_the_fixture(builder, monkeypatch):
    """The previous version returned what it had, producing a partial fixture."""
    pages = [_page([{"activity_id": 1}], 500), _page([], 500)]
    calls = []

    def fake_fetch(path, retries=5, **params):
        calls.append(params["offset"])
        return pages[len(calls) - 1]

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    with pytest.raises(RuntimeError, match="would be incomplete"):
        builder.fetch_all("activity.json", "activities", page_size=1)


def test_rows_served_twice_do_not_inflate_the_count(builder, monkeypatch):
    """Offset paging can overlap; a repeated row means another was skipped."""
    pages = [
        _page([{"activity_id": 1}, {"activity_id": 2}], 4),
        _page([{"activity_id": 2}, {"activity_id": 3}], 4),
    ]
    calls = []

    def fake_fetch(path, retries=5, **params):
        calls.append(params["offset"])
        return pages[len(calls) - 1]

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    with pytest.raises(RuntimeError, match="distinct rows but reported"):
        builder.fetch_all("activity.json", "activities", page_size=2,
                          id_field="activity_id")


# -------------------------------------------------------------------- retries
@pytest.mark.parametrize("error", [
    urllib.error.URLError("connection reset"),
    http.client.IncompleteRead(b"253887 bytes", 1300800),
    TimeoutError("timed out"),
    json.JSONDecodeError("Expecting value", "", 0),
    urllib.error.HTTPError("u", 503, "Service Unavailable", {}, None),
])
def test_a_transient_failure_is_retried(builder, monkeypatch, error):
    """IncompleteRead on a large page is the failure that has been breaking CI."""
    attempts = {"n": 0}
    payload = json.dumps({"page_meta": {"total_count": 0}}).encode()

    class Response:
        def read(self):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise error
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(builder.urllib.request, "urlopen", lambda *a, **k: Response())
    assert builder.fetch("activity.json") == {"page_meta": {"total_count": 0}}
    assert attempts["n"] == 2


def test_a_real_answer_is_not_retried(builder, monkeypatch):
    """A 404 for a document that does not exist is an answer, not a glitch."""
    attempts = {"n": 0}

    def urlopen(*_args, **_kwargs):
        attempts["n"] += 1
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    monkeypatch.setattr(builder.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError):
        builder.fetch("document/CHEMBL0.json")
    assert attempts["n"] == 1


def test_a_persistent_failure_gives_up_and_says_so(builder, monkeypatch):
    attempts = {"n": 0}

    def urlopen(*_args, **_kwargs):
        attempts["n"] += 1
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(builder.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.URLError):
        builder.fetch("activity.json", retries=3)
    assert attempts["n"] == 3


# ------------------------------------------------------------------ identities
def test_chembl_identifiers_become_stable_keys(builder):
    assert builder.chembl_pk("CHEMBL3301370") == 3301370
    assert builder.chembl_pk("chembl25") == 25
    with pytest.raises(ValueError, match="Not a ChEMBL identifier"):
        builder.chembl_pk("CHEMBL-oops")


# ----------------------------------------------------------- the built database
def _fake_api(monkeypatch, builder, *, activities: list[dict]) -> None:
    doc = {"document_chembl_id": "CHEMBL999", "journal": "J", "year": 2020,
           "title": "T", "doc_type": "PUBLICATION"}
    assays = [{"assay_chembl_id": "CHEMBL111", "description": "d", "assay_type": "A",
               "assay_organism": None, "assay_strain": None, "assay_cell_type": None}]

    def fake_fetch(path, retries=5, **params):
        if path.startswith("document/"):
            return doc
        if path == "assay.json":
            return {"assays": assays, "page_meta": {"total_count": len(assays)}}
        return {"activities": activities,
                "page_meta": {"total_count": len(activities)}}

    monkeypatch.setattr(builder, "fetch", fake_fetch)


def _activity(activity_id: int, molecule: str, value: float) -> dict:
    return {"activity_id": activity_id, "molecule_chembl_id": molecule,
            "canonical_smiles": "CCO", "assay_chembl_id": "CHEMBL111",
            "standard_relation": "=", "standard_value": value,
            "standard_units": "nM", "standard_type": "Solubility",
            "standard_flag": 1, "pchembl_value": None}


def test_the_fixture_keeps_chembl_activity_ids(builder, monkeypatch, tmp_path):
    """A measurement carries the same key as in ChEMBL, whatever order it paged in."""
    _fake_api(monkeypatch, builder, activities=[
        _activity(14758721, "CHEMBL1", 10.0), _activity(14758722, "CHEMBL2", 20.0),
    ])
    output = tmp_path / "fixture.db"
    monkeypatch.setattr(
        "sys.argv", ["build_test_fixture.py", "-o", str(output), "--document", "CHEMBL999"]
    )
    assert builder.main() == 0

    con = sqlite3.connect(output)
    assert sorted(r[0] for r in con.execute("SELECT activity_id FROM activities")) == [
        14758721, 14758722
    ]
    assert con.execute("SELECT COUNT(*) FROM compound_structures").fetchone()[0] == 2
    con.close()


def test_a_failed_build_leaves_no_database_behind(builder, monkeypatch, tmp_path):
    """A partial file here would be cached by CI and trusted by the tests."""
    _fake_api(monkeypatch, builder, activities=[_activity(1, "CHEMBL1", 10.0)])
    output = tmp_path / "fixture.db"
    monkeypatch.setattr(
        "sys.argv", ["build_test_fixture.py", "-o", str(output), "--document", "CHEMBL999"]
    )

    def explode(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(builder.sqlite3, "connect", explode)
    with pytest.raises(sqlite3.OperationalError):
        builder.main()

    assert not output.exists()
    assert not list(tmp_path.glob("*.partial*")), "a partial database was left behind"


def test_a_build_that_fails_part_way_through_leaves_no_database_behind(
    builder, monkeypatch, tmp_path
):
    """The document and assay rows are already written when this one fails."""
    bad = _activity(1, "CHEMBL1", 10.0) | {"standard_value": "not a number"}
    _fake_api(monkeypatch, builder, activities=[bad])
    output = tmp_path / "fixture.db"
    monkeypatch.setattr(
        "sys.argv", ["build_test_fixture.py", "-o", str(output), "--document", "CHEMBL999"]
    )
    with pytest.raises(ValueError):
        builder.main()

    assert not output.exists()
    assert not list(tmp_path.glob("*.partial*")), "a partial database was left behind"


def test_an_existing_fixture_is_only_replaced_once_the_new_one_is_complete(
    builder, monkeypatch, tmp_path
):
    output = tmp_path / "fixture.db"
    output.write_bytes(b"previous fixture")
    _fake_api(monkeypatch, builder, activities=[_activity(1, "CHEMBL1", 10.0)])
    monkeypatch.setattr(
        "sys.argv", ["build_test_fixture.py", "-o", str(output), "--document", "CHEMBL999"]
    )

    def explode(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(builder.sqlite3, "connect", explode)
    with pytest.raises(sqlite3.OperationalError):
        builder.main()
    assert output.read_bytes() == b"previous fixture"


def test_page_size_and_retries_are_validated(builder, monkeypatch, tmp_path):
    for bad in (["--page-size", "0"], ["--page-size", "5000"], ["--retries", "0"]):
        monkeypatch.setattr(
            "sys.argv",
            ["build_test_fixture.py", "-o", str(tmp_path / "f.db")] + bad,
        )
        with pytest.raises(SystemExit):
            builder.main()


# ------------------------------------------------- review follow-ups (PR #4)
def test_rows_without_an_identifier_are_all_kept(builder, monkeypatch):
    """De-duplicating on a shared ``None`` would keep only the first row."""
    def fake_fetch(path, retries=6, **params):
        return _page([{"molecule_chembl_id": "CHEMBL1"},
                      {"molecule_chembl_id": "CHEMBL2"},
                      {"molecule_chembl_id": "CHEMBL3"}], 3)

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    rows = builder.fetch_all("activity.json", "activities", page_size=3,
                             id_field="activity_id")
    assert [row["molecule_chembl_id"] for row in rows] == [
        "CHEMBL1", "CHEMBL2", "CHEMBL3"
    ]


def test_a_payload_with_no_identifiers_is_numbered_instead(
    builder, monkeypatch, tmp_path
):
    """The fallback in _populate has to stay reachable."""
    activities = [
        _activity(1, "CHEMBL1", 10.0) | {"activity_id": None},
        _activity(2, "CHEMBL2", 20.0) | {"activity_id": None},
    ]
    _fake_api(monkeypatch, builder, activities=activities)
    output = tmp_path / "fixture.db"
    monkeypatch.setattr(
        "sys.argv", ["build_test_fixture.py", "-o", str(output), "--document", "CHEMBL999"]
    )
    assert builder.main() == 0

    con = sqlite3.connect(output)
    assert sorted(r[0] for r in con.execute("SELECT activity_id FROM activities")) == [1, 2]
    con.close()


def test_a_payload_where_only_some_rows_have_identifiers_is_refused(
    builder, monkeypatch, tmp_path
):
    """Numbering would overwrite the real ids; keeping both could collide."""
    activities = [
        _activity(14758721, "CHEMBL1", 10.0),
        _activity(2, "CHEMBL2", 20.0) | {"activity_id": None},
    ]
    _fake_api(monkeypatch, builder, activities=activities)
    output = tmp_path / "fixture.db"
    monkeypatch.setattr(
        "sys.argv", ["build_test_fixture.py", "-o", str(output), "--document", "CHEMBL999"]
    )
    with pytest.raises(RuntimeError, match="carry an activity_id"):
        builder.main()
    assert not output.exists()


def test_a_total_that_changes_between_pages_is_refused(builder, monkeypatch):
    """A release part-way through would otherwise mix two datasets."""
    pages = [
        _page([{"activity_id": 1}, {"activity_id": 2}], 4),
        _page([{"activity_id": 3}], 3),
    ]
    calls = []

    def fake_fetch(path, retries=6, **params):
        calls.append(params["offset"])
        return pages[len(calls) - 1]

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    with pytest.raises(RuntimeError, match="the dataset changed while it was being"):
        builder.fetch_all("activity.json", "activities", page_size=2,
                          id_field="activity_id")


def test_a_body_cut_inside_a_character_is_retried(builder, monkeypatch):
    """read() can return bytes ending half-way through a multibyte character."""
    # ensure_ascii=False so the micro sign stays a real two-byte character,
    # as it is in the API's own responses.
    payload = json.dumps({"page_meta": {"total_count": 0},
                          "activities": [{"assay_description": "Caco-2 Papp µm/s"}]},
                         ensure_ascii=False)
    whole = payload.encode("utf-8")
    truncated = whole[:whole.index("µ".encode()) + 1]      # splits the 'µ'
    bodies = [truncated, whole]

    class Response:
        def read(self):
            return bodies.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(builder.urllib.request, "urlopen", lambda *a, **k: Response())
    assert builder.fetch("activity.json")["activities"][0]["assay_description"] == (
        "Caco-2 Papp µm/s"
    )
    assert not bodies, "the truncated body should have been retried"


def test_an_empty_result_is_not_an_incomplete_one(builder, monkeypatch):
    """A document with no activities is a complete answer of zero rows."""
    monkeypatch.setattr(
        builder, "fetch",
        lambda path, retries=6, **params: _page([], 0),
    )
    assert builder.fetch_all("activity.json", "activities", page_size=200) == []


def test_an_empty_page_with_rows_outstanding_still_fails(builder, monkeypatch):
    """The guard that matters must survive the empty-result fix."""
    pages = [_page([{"activity_id": 1}], 500), _page([], 500)]
    calls = []

    def fake_fetch(path, retries=6, **params):
        calls.append(params["offset"])
        return pages[len(calls) - 1]

    monkeypatch.setattr(builder, "fetch", fake_fetch)
    with pytest.raises(RuntimeError, match="would be incomplete"):
        builder.fetch_all("activity.json", "activities", page_size=1)


# ------------------------------------------------------- several documents
def _multi_api(monkeypatch, builder, documents: dict[str, dict]) -> None:
    """Serve several documents, each with its own assays and activities.

    ``documents`` maps a CHEMBL document id to ``{"assays": [...],
    "activities": [...]}``.
    """

    def fake_fetch(path, retries=5, **params):
        if path.startswith("document/"):
            chembl_id = path.removeprefix("document/").removesuffix(".json")
            return {"document_chembl_id": chembl_id, "journal": None,
                    "year": None, "title": chembl_id, "doc_type": "DATASET"}
        if path == "target.json":
            wanted = params["target_chembl_id__in"].split(",")
            rows = [{"target_chembl_id": t, "pref_name": f"target {t}",
                     "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens"}
                    for t in wanted]
            return {"targets": rows, "page_meta": {"total_count": len(rows)}}
        chembl_id = params["document_chembl_id"]
        if path == "assay.json":
            rows = documents[chembl_id]["assays"]
            return {"assays": rows, "page_meta": {"total_count": len(rows)}}
        rows = documents[chembl_id]["activities"]
        return {"activities": rows, "page_meta": {"total_count": len(rows)}}

    monkeypatch.setattr(builder, "fetch", fake_fetch)


def _assay(chembl_id: str, assay_type: str = "A", target=None) -> dict:
    return {"assay_chembl_id": chembl_id, "description": "d",
            "assay_type": assay_type, "assay_organism": "Homo sapiens",
            "assay_strain": None, "assay_cell_type": None,
            "target_chembl_id": target}


def _measurement(activity_id, assay, molecule, value, smiles="CCO") -> dict:
    return {"activity_id": activity_id, "molecule_chembl_id": molecule,
            "canonical_smiles": smiles, "assay_chembl_id": assay,
            "standard_relation": "=", "standard_value": value,
            "standard_units": "mL.min-1.g-1", "standard_type": "CL",
            "standard_flag": 1, "pchembl_value": None}


def _run(builder, monkeypatch, output, *documents) -> int:
    argv = ["build_test_fixture.py", "-o", str(output)]
    for document in documents:
        argv += ["--document", document]
    monkeypatch.setattr("sys.argv", argv)
    return builder.main()


def test_several_documents_land_in_one_fixture(builder, monkeypatch, tmp_path):
    """A multi-document load cannot be measured without a multi-document fixture."""
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201"), _assay("CHEMBL202", "P")],
                     "activities": [_measurement(2, "CHEMBL201", "CHEMBL2", 2.0),
                                    _measurement(3, "CHEMBL202", "CHEMBL3", 3.0)]},
    })
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20") == 0

    con = sqlite3.connect(output)
    assert sorted(con.execute("SELECT doc_id, document_chembl_id FROM docs")) == [
        (1, "CHEMBL10"), (2, "CHEMBL20"),
    ]
    # Each assay stays attached to the document it came from: an assay belongs
    # to exactly one document, which is what makes a property column per assay
    # a property column per document.
    assert sorted(con.execute(
        "SELECT a.assay_chembl_id, d.document_chembl_id FROM assays a"
        " JOIN docs d ON d.doc_id = a.doc_id")) == [
        ("CHEMBL101", "CHEMBL10"), ("CHEMBL201", "CHEMBL20"),
        ("CHEMBL202", "CHEMBL20"),
    ]
    assert sorted(con.execute(
        "SELECT act.activity_id, d.document_chembl_id FROM activities act"
        " JOIN docs d ON d.doc_id = act.doc_id")) == [
        (1, "CHEMBL10"), (2, "CHEMBL20"), (3, "CHEMBL20"),
    ]
    con.close()


def test_a_compound_in_two_documents_is_one_row(builder, monkeypatch, tmp_path):
    """The overlap is the thing the graph has to merge on.

    Giving one molecule two molregnos would manufacture the collision the graph
    is keyed to avoid, and the load test would never exercise the merge.
    """
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [_measurement(1, "CHEMBL101", "CHEMBL7", 1.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [_measurement(2, "CHEMBL201", "CHEMBL7", 9.0)]},
    })
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20") == 0

    con = sqlite3.connect(output)
    assert con.execute("SELECT COUNT(*) FROM compound_structures").fetchone()[0] == 1
    assert con.execute("SELECT molregno FROM compound_structures").fetchone()[0] == 7
    # Both measurements point at that one compound, from their own documents.
    assert sorted(con.execute(
        "SELECT molregno, doc_id FROM activities")) == [(7, 1), (7, 2)]
    con.close()


def test_two_documents_disagreeing_on_a_structure_are_refused(
    builder, monkeypatch, tmp_path
):
    """ChEMBL holds one structure per molregno.

    Keeping the first silently would put a structure in the fixture that one of
    the documents does not agree with, and every matched pair derived from it
    would inherit that.
    """
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [_measurement(1, "CHEMBL101", "CHEMBL7", 1.0,
                                                 smiles="CCO")]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [_measurement(2, "CHEMBL201", "CHEMBL7", 9.0,
                                                 smiles="CCC")]},
    })
    output = tmp_path / "fixture.db"
    with pytest.raises(RuntimeError, match="one structure in CHEMBL10"):
        _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20")
    assert not output.exists()


def test_numbered_activity_ids_do_not_collide_between_documents(
    builder, monkeypatch, tmp_path
):
    """The fallback numbering restarts per document, so it has to be offset."""
    def unnumbered(assay, molecule, value):
        row = _measurement(1, assay, molecule, value)
        del row["activity_id"]
        return row

    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [unnumbered("CHEMBL101", "CHEMBL1", 1.0),
                                    unnumbered("CHEMBL101", "CHEMBL2", 2.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [unnumbered("CHEMBL201", "CHEMBL3", 3.0),
                                    unnumbered("CHEMBL201", "CHEMBL4", 4.0)]},
    })
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20") == 0

    con = sqlite3.connect(output)
    ids = [r[0] for r in con.execute("SELECT activity_id FROM activities")]
    assert len(set(ids)) == 4
    # The first document still numbers from 1, as a single-document build does.
    assert sorted(ids)[:2] == [1, 2]
    con.close()


def test_the_same_document_twice_is_refused(builder, monkeypatch, tmp_path):
    """Two doc_ids for one document would double every measurement in it."""
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0)]},
    })
    output = tmp_path / "fixture.db"
    with pytest.raises(SystemExit):
        _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL10")
    assert not output.exists()


def test_a_document_without_identifiers_beside_one_with_them_is_refused(
    builder, monkeypatch, tmp_path
):
    """Numbering is all or nothing across the build, not per document.

    ``activity_id`` is one table's primary key. An unnumbered first document
    generating 1, beside a second document carrying the real activity 1, failed
    ``_populate`` with ``IntegrityError: UNIQUE constraint failed``. The
    availability of identifiers is therefore decided for the whole build, with
    the same refusal a mixture within one document already got.
    """
    def unnumbered(assay, molecule, value):
        row = _measurement(1, assay, molecule, value)
        del row["activity_id"]
        return row

    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [unnumbered("CHEMBL101", "CHEMBL1", 1.0),
                                    unnumbered("CHEMBL101", "CHEMBL2", 2.0)]},
        # Real identifiers, and 1 is among them -- which is what the fallback
        # numbering of the first document would have generated.
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [_measurement(1, "CHEMBL201", "CHEMBL3", 3.0),
                                    _measurement(2, "CHEMBL201", "CHEMBL4", 4.0)]},
    })
    output = tmp_path / "fixture.db"
    with pytest.raises(RuntimeError, match="across this build carry an activity_id"):
        _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20")


def test_the_order_of_the_documents_does_not_change_the_refusal(
    builder, monkeypatch, tmp_path
):
    """The numbered document second is the same build, and the same refusal.

    Asking the question per document made the answer depend on which document
    was asked first; asking it of the build cannot.
    """
    def unnumbered(assay, molecule, value):
        row = _measurement(1, assay, molecule, value)
        del row["activity_id"]
        return row

    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [unnumbered("CHEMBL201", "CHEMBL3", 3.0)]},
    })
    output = tmp_path / "fixture.db"
    with pytest.raises(RuntimeError, match="across this build carry an activity_id"):
        _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20")


def test_an_activity_naming_another_document_s_assay_is_refused(
    builder, monkeypatch, tmp_path
):
    """A measurement must be stored against its own document's assay.

    ``assay_pk`` spans every requested document, so an activity in document 1
    naming an assay that belongs only to document 2 was inserted with
    ``activities.doc_id`` 1 against ``assays.doc_id`` 2. The pipeline reads
    provenance from the assay's document, so the measurement changed documents
    depending on which documents were fetched together.
    """
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     # This activity names CHEMBL201, which is CHEMBL20's.
                     "activities": [_measurement(1, "CHEMBL201", "CHEMBL1", 1.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [_measurement(2, "CHEMBL201", "CHEMBL2", 2.0)]},
    })
    output = tmp_path / "fixture.db"
    with pytest.raises(RuntimeError, match="not one of that document's assays"):
        _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20")


def test_a_refused_payload_leaves_an_existing_fixture_untouched(
    builder, monkeypatch, tmp_path
):
    """The failure must not cost the fixture that was already there.

    The builder writes to a temporary file and moves it into place, so a
    refusal partway through has to leave the previous output exactly as it
    was rather than half-replacing it.
    """
    output = tmp_path / "fixture.db"
    output.write_bytes(b"an earlier fixture")

    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101")],
                     "activities": [_measurement(1, "CHEMBL201", "CHEMBL1", 1.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201")],
                     "activities": [_measurement(2, "CHEMBL201", "CHEMBL2", 2.0)]},
    })
    with pytest.raises(RuntimeError, match="not one of that document's assays"):
        _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20")

    assert output.read_bytes() == b"an earlier fixture"
    # And no temporary file is left beside it.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fixture.db"]


# ------------------------------------------------------------------- targets
#
# Until the target was carried, the builder wrote the ``tid`` column as NULL on
# every row: the column was there and schema-faithful, so nothing failed, and
# no test could exercise a real target because none of the data had one.


def test_assays_carry_the_target_their_payload_names(
    builder, monkeypatch, tmp_path
):
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {
            "assays": [_assay("CHEMBL101", target="CHEMBL203"),
                       _assay("CHEMBL102", target="CHEMBL204")],
            "activities": [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0),
                           _measurement(2, "CHEMBL102", "CHEMBL2", 2.0)],
        },
    })
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10") == 0

    con = sqlite3.connect(output)
    rows = dict(con.execute(
        "SELECT a.assay_chembl_id, td.chembl_id FROM assays a"
        " LEFT JOIN target_dictionary td ON td.tid = a.tid"
    ))
    assert rows == {"CHEMBL101": "CHEMBL203", "CHEMBL102": "CHEMBL204"}
    con.close()


def test_an_assay_naming_no_target_gets_a_null_tid(
    builder, monkeypatch, tmp_path
):
    """Null is the faithful value here, and the only one that resolves.

    ChEMBL leaves ``tid`` null for an assay with no target, so a placeholder
    integer would claim a target row that does not exist.
    """
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {
            "assays": [_assay("CHEMBL101", target="CHEMBL203"),
                       _assay("CHEMBL102")],
            "activities": [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0),
                           _measurement(2, "CHEMBL102", "CHEMBL2", 2.0)],
        },
    })
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10") == 0

    con = sqlite3.connect(output)
    tids = dict(con.execute("SELECT assay_chembl_id, tid FROM assays"))
    assert tids["CHEMBL102"] is None
    assert tids["CHEMBL101"] == 203
    # The row the non-null tid names is actually there to be joined to.
    assert con.execute(
        "SELECT COUNT(*) FROM target_dictionary WHERE tid = 203"
    ).fetchone()[0] == 1
    con.close()


def test_a_target_measured_in_two_documents_is_one_row(
    builder, monkeypatch, tmp_path
):
    """The same key derivation as the assays and molecules, so it merges."""
    _multi_api(monkeypatch, builder, {
        "CHEMBL10": {"assays": [_assay("CHEMBL101", target="CHEMBL203")],
                     "activities": [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0)]},
        "CHEMBL20": {"assays": [_assay("CHEMBL201", target="CHEMBL203")],
                     "activities": [_measurement(2, "CHEMBL201", "CHEMBL2", 2.0)]},
    })
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10", "CHEMBL20") == 0

    con = sqlite3.connect(output)
    assert con.execute("SELECT COUNT(*) FROM target_dictionary").fetchone()[0] == 1
    assert con.execute(
        "SELECT COUNT(DISTINCT tid) FROM assays WHERE tid IS NOT NULL"
    ).fetchone()[0] == 1
    con.close()


def test_no_target_endpoint_is_called_when_nothing_names_a_target(
    builder, monkeypatch, tmp_path
):
    """An all-ADME build should not make a request for an empty id list."""
    asked = []

    def recording_fetch(path, retries=5, **params):
        asked.append(path)
        if path.startswith("document/"):
            return {"document_chembl_id": "CHEMBL10", "journal": None,
                    "year": None, "title": "t", "doc_type": "DATASET"}
        if path == "assay.json":
            rows = [_assay("CHEMBL101")]
            return {"assays": rows, "page_meta": {"total_count": len(rows)}}
        rows = [_measurement(1, "CHEMBL101", "CHEMBL1", 1.0)]
        return {"activities": rows, "page_meta": {"total_count": len(rows)}}

    monkeypatch.setattr(builder, "fetch", recording_fetch)
    output = tmp_path / "fixture.db"
    assert _run(builder, monkeypatch, output, "CHEMBL10") == 0
    assert "target.json" not in asked

    con = sqlite3.connect(output)
    assert con.execute("SELECT COUNT(*) FROM target_dictionary").fetchone()[0] == 0
    con.close()
