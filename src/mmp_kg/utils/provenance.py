"""Which ChEMBL document(s) each graph element came from.

The pipeline resolves a run's ChEMBL document ids in
:func:`mmp_kg.create_graph.build_graph` and, before this module existed,
recorded them only in the mmpdb dataset title. Nothing reached Neo4j, so a
graph that had accumulated several documents could not be split by document
again -- and because two documents measuring the same compound can calibrate
or design their assays differently, blending them silently is a real loss.

What provenance each element can honestly carry
===============================================

mmpdb knows nothing about ChEMBL documents, so provenance is reattached after
the export, from the assay data the run was built from. How precisely depends
on the element:

``Compound``
    Exact. A compound's documents are the documents of the assays it was
    measured in, which the ChEMBL query returns per row.

``Fragment``
    Derived from the compounds it is a fragment of, through the exported
    ``IS_FRAGMENT_OF`` edges. A fragment that appears only in compounds from
    one document of a two-document build is attributed to that document alone,
    not to both.

``Environment``
    Derived the same way, through ``IS_IN_ENVIRONMENT`` from the fragments in
    it.

``Constant``
    None of its own, deliberately. A scaffold is shared by every compound that
    holds it, so attributing the node to documents would make it the union of
    them all; ``HAS_CONSTANT`` carries the documents of the compound at its
    start, and a scaffold's documents are read through the compounds attached
    to it. Deriving it the way a ``Fragment``'s is derived is possible and is
    left for the document-provenance work rather than taken here.
``Property``
    None. A ``Property`` node is the name of a column of the properties file,
    not a measured element: it has no provenance of its own, and the
    measurements hanging off it carry theirs. See ``HAS_PROPERTY`` below.

``HAS_PROPERTY``
    Both, and they mean different things. ``documents`` is the compound's --
    the documents the compound was measured in -- and ``document_key`` is the
    build's whole set, because the value is a function of the build; see
    :data:`DOCUMENT_KEYED_QUERIES`.

``PROPERTY_DELTA``
    Both, and they mean different things. ``documents`` is the union of the two
    compounds', the delta being computed from a value of each, and
    ``document_key`` is the build's whole set, because the values are a function
    of the build; see :data:`DOCUMENT_KEYED_QUERIES`.

``MMP_RULE_ENVIRONMENT``
    The build's whole document set, not a single document. A rule statistic is
    computed by ``mmpdb index`` over every pair in the build that has a value
    for the property, so a statistic from a build over two documents is a joint
    statistic and attributing it to either document alone would be false. This
    is why :data:`DOCUMENT_KEY` exists and why it is part of the relationship's
    merge key: see :func:`document_key`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

_logger = logging.getLogger(__name__)

#: Property naming the ChEMBL document ids an element came from. A list,
#: because a compound, fragment or environment is routinely shared between
#: documents and a scalar would be overwritten by whichever document loaded
#: last.
DOCUMENTS = "documents"

#: Property naming the *build's* document set as one scalar, for the elements
#: whose identity depends on it. Indexable and directly comparable, which a
#: list property is not.
DOCUMENT_KEY = "document_key"

#: Separator between document ids in :func:`document_key`. Not a character
#: ChEMBL identifiers contain, so the key cannot be ambiguous.
KEY_SEPARATOR = "+"

#: :data:`DOCUMENT_KEY` for a rule statistic whose documents are not known --
#: an export made without provenance.
#:
#: It is a value rather than an absent property because a relationship's
#: identity has to distinguish it. Merged on ``rule_key`` alone, an
#: unattributed row matches *every* attributed copy of that rule at once, and
#: a single ``SET`` then replaces each one's statistics while leaving its
#: document label in place -- the worst outcome available, because the labels
#: go on claiming a provenance the numbers no longer have.
#:
#: No ChEMBL document id can collide with it: they are all ``CHEMBL`` followed
#: by digits.
UNATTRIBUTED = "(unattributed)"

#: Export queries whose relationship identity includes the build's document
#: set, so each takes :data:`DOCUMENT_KEY` as part of its merge key and, where
#: an export carries no provenance at all, :data:`UNATTRIBUTED` in its place.
#:
#: Two so far, for the same reason. A rule statistic is computed over every pair
#: in the build. A measurement is the value ``mmpdb index`` was given, which is
#: the mean of that compound's measurements across the build's documents, and
#: on the ``log`` and ``z`` scales is transformed and standardised over the
#: whole build as well -- so two builds covering different documents give the
#: same compound and property different values, and one value is not a
#: correction of the other. A pair delta is the difference between two such
#: values, so it depends on the build in exactly the same way.
#:
#: Declared here rather than inferred from a column in the loader: neither a
#: measurement nor a delta carries a ``rule_key``, which is what the loader used
#: to recognise.
DOCUMENT_KEYED_QUERIES: frozenset[str] = frozenset({
    "get_fragment_fragment_edges",
    "get_compound_property_edges",
    "get_compound_property_delta_edges",
    "get_compound_property_delta_bounds",
})

#: The same set as relationship types, which is what the loader keys its
#: ``UNATTRIBUTED`` fallback on.
#:
#: The query names above identify this pipeline's own exports, and
#: :func:`attach` works on those. The loader must also hold for a frame supplied
#: through ``load_frames(spec=...)`` under a name of the caller's choosing: an
#: alias naming the same relationship type is the same relationship in the
#: graph, and an unattributed row of it would otherwise merge into every
#: attributed copy and replace its values. The type is the part the graph
#: enforces, so the type is what the fallback tests.
DOCUMENT_KEYED_TYPES: frozenset[str] = frozenset({
    "MMP_RULE_ENVIRONMENT",
    "HAS_PROPERTY",
    "PROPERTY_DELTA",
    "PROPERTY_DELTA_BOUND",
})

#: Node label and key property for the document node.
DOCUMENT_LABEL = "Document"
DOCUMENT_KEY_PROPERTY = "chembl_id"

#: How each exported relationship's documents are worked out. The pair names
#: the maps the two endpoint ids are looked up in; where the second is ``None``
#: the start element alone decides.
#:
#: Only a relationship between two *measured* elements takes the union. A
#: derived element -- a fragment, an environment -- carries the documents of
#: every element it was derived from, not just the one at the other end of this
#: edge, so unioning it in would claim the edge came from documents that this
#: compound was never measured in. One compound from document A and one from B
#: sharing a fragment would then give both their ``IS_FRAGMENT_OF`` edges
#: ``[A, B]``, and filtering relationships by document would return another
#: document's evidence.
#: The export frames writing ``MMP_RULE_ENVIRONMENT``: the statistics mmpdb
#: computed, and the relationships
#: :mod:`mmp_kg.utils.censored_edges` adds for the properties it computed none
#: for. Both are attributed to the build's whole document set, and both are
#: keyed on it, so they are listed together rather than the second being
#: discovered by its columns.
RULE_FRAMES: tuple[str, ...] = (
    "get_fragment_fragment_edges",
    "get_censored_rule_environment_edges",
)

_EDGE_SOURCES: dict[str, tuple[str, str | None]] = {
    # Both endpoints are measured compounds: the pair involves data from the
    # documents of either, so the union is what it came from.
    "get_compound_compound_edges": ("compounds", "compounds"),
    # MEASURED_PAIR, likewise between two measured compounds. It carries
    # ``documents`` but takes no ``document_key``: a pair row is a fact about
    # two structures and a transformation, the same fact whichever document
    # measured it, so a second document's load accumulates onto the same
    # relationship rather than adding a parallel one. That is how IS_MMP_OF
    # behaves; the rule *statistics* differ because a statistic is computed over
    # a document set and so is a different value per set.
    "get_compound_measured_pair_edges": ("compounds", "compounds"),
    # Compound -> Property: the compound decides. The Property node is a label
    # for a column of the properties file, not a measured element, so there is
    # nothing at the other end to union in.
    "get_compound_property_edges": ("compounds", None),
    # PROPERTY_DELTA, between two measured compounds: the delta is computed
    # from a value of each, so it came from the documents of either.
    "get_compound_property_delta_edges": ("compounds", "compounds"),
    "get_compound_property_delta_bounds": ("compounds", "compounds"),
    # Compound -> Fragment: the compound decides.
    "get_compound_fragment_edges": ("compounds", None),
    # Compound -> Constant: the compound decides, for the same reason. The
    # scaffold at the other end is shared by every compound that holds it --
    # 104 compounds for the most shared one in this build -- so unioning its
    # documents in would give this compound's edge the documents of compounds it
    # has nothing to do with, and filtering relationships by document would
    # return another document's evidence.
    "get_compound_constant_edges": ("compounds", None),
    # Fragment -> Environment: the fragment decides.
    "get_fragment_environment_edges": ("fragments", None),
    # ``get_environment_parent_edges`` is deliberately absent. An environment's
    # parent is a fact about mmpdb's containment hierarchy -- which environment
    # encloses which -- and holds whatever document the build covered, so no
    # document produced it and attributing it to one would be an invention.
    # Document-scoped analysis reaches the hierarchy through the Environment
    # nodes at its ends, which do carry provenance.
}


def document_key(document_ids: Sequence[str]) -> str:
    """One scalar naming a build's document set.

    A rule statistic is computed over every pair in the build, so its identity
    includes *which documents the build covered*, not merely that it covered
    some. Sorted so that the same set always yields the same key whatever order
    the documents were given in.
    """
    return KEY_SEPARATOR.join(sorted({str(d) for d in document_ids}))


def _as_list(values: Iterable[str]) -> list[str]:
    """Sorted, de-duplicated document ids, for a list property."""
    return sorted({str(v) for v in values})


@dataclass(frozen=True)
class BuildDocuments:
    """The ChEMBL documents one pipeline run was built from.

    ``ids`` is the run's whole document set; ``by_compound`` maps a compound's
    ``public_id`` -- mmpdb's name for the ChEMBL ``molregno`` written into the
    SMILES file -- to the documents that compound was measured in.
    """

    ids: tuple[str, ...]
    by_compound: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_assay_data(
        cls,
        document_ids: Sequence[str],
        assay_data: pd.DataFrame | None = None,
    ) -> BuildDocuments:
        """Build the map from the frame
        :func:`mmp_kg.create_graph.fetch_assay_data` returned.

        Falls back to attributing every compound to the whole document set when
        the frame does not carry ``document_chembl_id`` -- a caller that built
        the frame itself, as the tests do -- rather than dropping provenance.
        """
        ids = tuple(_as_list(document_ids))
        by_compound: dict[str, tuple[str, ...]] = {}
        if (
            assay_data is not None
            and not assay_data.empty
            and "document_chembl_id" in assay_data.columns
            and "molregno" in assay_data.columns
        ):
            pairs = assay_data[["molregno", "document_chembl_id"]].dropna()
            grouped = pairs.groupby(pairs["molregno"].astype(str))[
                "document_chembl_id"
            ].apply(lambda values: tuple(_as_list(values)))
            by_compound = dict(grouped)
        return cls(ids=ids, by_compound=by_compound)

    @property
    def key(self) -> str:
        """The build's document set as one scalar. See :func:`document_key`."""
        return document_key(self.ids)

    def for_compound(self, public_id: str) -> tuple[str, ...]:
        """Documents a compound was measured in, or the build's set if unknown.

        An unknown compound means the assay data did not name its document;
        attributing it to the build's set is the weakest true statement
        available, and is exact whenever the build covers one document.
        """
        return self.by_compound.get(str(public_id), self.ids)


def _union(frame: pd.DataFrame, column: str, lookup) -> list[list[str]]:
    """Document lists for each row of ``frame``, looked up on ``column``."""
    return [sorted(set(lookup(value))) for value in frame[column]]


def compound_documents(
    frames: Mapping[str, pd.DataFrame], documents: BuildDocuments
) -> dict[str, tuple[str, ...]]:
    """Documents per compound ``public_id`` actually present in the export."""
    frame = frames.get("get_compound_nodes")
    if frame is None or frame.empty or "public_id" not in frame.columns:
        return {}
    return {
        str(pid): documents.for_compound(pid) for pid in frame["public_id"]
    }


def fragment_documents(
    frames: Mapping[str, pd.DataFrame], per_compound: Mapping[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    """Documents per fragment, from the compounds it is a fragment of."""
    frame = frames.get("get_compound_fragment_edges")
    if frame is None or frame.empty:
        return {}
    out: dict[str, set[str]] = {}
    for compound, fragment in zip(frame["start_id"], frame["end_id"], strict=False):
        out.setdefault(str(fragment), set()).update(
            per_compound.get(str(compound), ())
        )
    return {k: tuple(sorted(v)) for k, v in out.items()}


def environment_documents(
    frames: Mapping[str, pd.DataFrame], per_fragment: Mapping[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    """Documents per environment, from the fragments found in it."""
    frame = frames.get("get_fragment_environment_edges")
    if frame is None or frame.empty:
        return {}
    out: dict[str, set[str]] = {}
    for fragment, environment in zip(frame["start_id"], frame["end_id"], strict=False):
        out.setdefault(str(environment), set()).update(
            per_fragment.get(str(fragment), ())
        )
    return {k: tuple(sorted(v)) for k, v in out.items()}


def annotate_rules(rules: pd.DataFrame, documents: BuildDocuments) -> None:
    """Attribute a batch of rules to the complete build."""
    if documents.ids and not rules.empty:
        rules[DOCUMENTS] = [list(documents.ids)] * len(rules)
        rules[DOCUMENT_KEY] = documents.key


def attach(
    frames: dict[str, pd.DataFrame], documents: BuildDocuments
) -> dict[str, pd.DataFrame]:
    """Add document provenance to an export, in place, and return it.

    Adds the ``Document`` nodes and the relationships that attach the three
    element types to them, a :data:`DOCUMENTS` list to every relationship, and
    :data:`DOCUMENT_KEY` to the rule statistics, whose identity depends on the
    build's document set.
    """
    if not documents.ids:
        _logger.warning(
            "No ChEMBL document ids for this build; the graph will carry no "
            "document provenance."
        )
        return frames

    per_compound = compound_documents(frames, documents)
    per_fragment = fragment_documents(frames, per_compound)
    per_environment = environment_documents(frames, per_fragment)

    frames["get_document_nodes"] = pd.DataFrame(
        {DOCUMENT_KEY_PROPERTY: list(documents.ids)}
    )
    frames["get_compound_document_edges"] = _provenance_edges(per_compound)
    frames["get_fragment_document_edges"] = _provenance_edges(per_fragment)
    frames["get_environment_document_edges"] = _provenance_edges(per_environment)

    lookups = {
        "compounds": lambda v: per_compound.get(str(v), documents.ids),
        "fragments": lambda v: per_fragment.get(str(v), documents.ids),
        "environments": lambda v: per_environment.get(str(v), documents.ids),
    }
    for name, (start_source, end_source) in _EDGE_SOURCES.items():
        frame = frames.get(name)
        if frame is None or frame.empty:
            continue
        documents_for = [
            set(docs) for docs in _union(frame, "start_id", lookups[start_source])
        ]
        if end_source is not None:
            ends = _union(frame, "end_id", lookups[end_source])
            documents_for = [
                start | set(end)
                for start, end in zip(documents_for, ends, strict=True)
            ]
        frame[DOCUMENTS] = [sorted(docs) for docs in documents_for]

    # Rule statistics belong to the build's document set as a whole; see this
    # module's docstring. The censored rule relationships are the same
    # relationship for the same transformation and property, so they take the
    # same attribution: which pairs censoring blocked is a fact about this
    # build's measurements, not about either document alone.
    for name in RULE_FRAMES:
        rules = frames.get(name)
        if rules is not None:
            annotate_rules(rules, documents)

    # A measurement's *identity* is the build's document set too, for the
    # reason given on DOCUMENT_KEYED_QUERIES, so it takes the same key. Its
    # ``documents`` list is not overwritten: that was set above from the
    # compound, and it says which documents the compound was measured in, which
    # can be a subset of the build. The two answer different questions -- where
    # the measurement came from, and which build's numbers these are.
    measurements = frames.get("get_compound_property_edges")
    if measurements is not None and not measurements.empty:
        measurements[DOCUMENT_KEY] = documents.key

    # A delta's *identity* is the build's document set too, for the reason
    # DOCUMENT_KEYED_QUERIES gives. Its ``documents`` list is left as the union
    # of the two compounds', set above: that says which documents the two values
    # came from, where the key says which build's numbers they are.
    for query in ("get_compound_property_delta_edges", "get_compound_property_delta_bounds"):
        deltas = frames.get(query)
        if deltas is not None and not deltas.empty:
            deltas[DOCUMENT_KEY] = documents.key

    _logger.info(
        "Attached provenance for %d document(s) (%s): %d compounds, "
        "%d fragments, %d environments",
        len(documents.ids), documents.key,
        len(per_compound), len(per_fragment), len(per_environment),
    )
    return frames


#: The export queries :func:`attach` adds, each with the columns it gives them.
#: A CSV export that attributes nothing writes these empty rather than leaving
#: them out, so an earlier attributed export in the same directory cannot leave
#: its provenance behind for a reader to pick up.
DOCUMENT_FRAME_COLUMNS: dict[str, tuple[str, ...]] = {
    "get_document_nodes": (DOCUMENT_KEY_PROPERTY,),
    "get_compound_document_edges": ("start_id", "end_id"),
    "get_fragment_document_edges": ("start_id", "end_id"),
    "get_environment_document_edges": ("start_id", "end_id"),
}


def empty_document_frames() -> dict[str, pd.DataFrame]:
    """The provenance frames of an export that attributed nothing.

    Each is empty but carries its columns, so writing them produces
    header-only CSVs that say "this export attributed nothing" instead of
    saying nothing at all.
    """
    return {
        name: pd.DataFrame(columns=list(columns))
        for name, columns in DOCUMENT_FRAME_COLUMNS.items()
    }


def _provenance_edges(
    per_element: Mapping[str, tuple[str, ...]]
) -> pd.DataFrame:
    """One row per (element, document) pair, as the loader's edge frame."""
    rows = [
        {"start_id": element, "end_id": document}
        for element, docs in sorted(per_element.items())
        for document in docs
    ]
    return pd.DataFrame(rows, columns=["start_id", "end_id"])
