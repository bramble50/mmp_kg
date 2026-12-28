"""What the censored measurements cost, counted rather than inferred.

``mmp_kg.utils.mmpdb_utils.drop_censored_measurements`` removes measurements
ChEMBL reports as a detection-limit threshold -- ``<3.0``, ``>150.0`` -- before
the properties file is written, and is right to: ``<3.0`` is not 3.0, and
feeding it to mmpdb as though it were would put an invented precision into
every statistic derived from it.

The loss that follows is not ordinary missing data, and this module exists
because nothing recorded it
=============================================================================

A matched pair needs a value for *both* of its compounds, so a pair with one
censored member contributes nothing. Which pairs those are is not a random
sample. An assay has a window -- ChEMBL assay 3301370, human liver microsome
clearance, reads from 3 to 150 -- and a transformation that pushes a compound
out of the window is exactly a transformation that worked. Low clearance is the
good outcome, so the pairs that disappear are disproportionately the ones where
the change had the largest effect, in either direction. What survives is the
subset where it had the least.

Three consequences, which the documentation states and this module's figures
let a reader size:

* effect sizes are compressed towards zero, both tails of the window being
  truncated;
* variance is understated, the extremes having gone;
* significance is inverted -- "insufficient evidence" is reported exactly where
  the evidence was strongest.

Before this module the only signal was one aggregate log line covering all 15
assays at once, and censoring is not spread evenly across them: on the
CHEMBL3301361 build it is 6.3% of measurements overall and 32.5% of assay
3301370's.

Nothing here imputes anything
=============================

No censored value is substituted, halved or estimated. The rows are *counted*,
by property and by direction, and the pairs they cost are counted with them.
Using the censored information itself would need a Tobit or survival model over
the per-pair deltas ``PROPERTY_DELTA`` carries; that is machine-learning work,
planned separately, and deliberately not started here.

Two readings of "the pair censoring cost us"
============================================

A pair can be unusable for a property for two different reasons at once, so the
report gives both counts rather than choosing:

``blocked_by_censoring``
    Every member without a value had one, and it was censored. Censoring alone
    is why this pair contributes nothing: had the assay read the value, the
    pair would be usable.

``blocked_with_a_censored_member``
    At least one member's only result was censored, but the other member may
    never have been measured for the property at all. The pair would be
    unusable whatever the assay reported, so this is the wider count and it
    overstates what censoring cost.

On the CHEMBL3301361 build, for ``3301370_CL_mL.min-1.g-1_Homo_sapiens``, those
are 920 and 1,775 distinct unordered pairs against 693 usable.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from mmp_kg.settings import Settings, get_settings
from mmp_kg.utils import property_scaling

_logger = logging.getLogger(__name__)

#: Column of the retained record naming the compound, under mmpdb's name for
#: it. A compound's ``public_id`` in mmpdb is the ChEMBL ``molregno`` that
#: ``write_smiles_file`` wrote into the SMILES file, as a string, which is how
#: ``mmp_kg.utils.provenance`` keys compounds too.
COMPOUND = "public_id"

#: Column naming the property the measurement was for, as the *base* property
#: -- the sanitised assay label, before the scale suffix. Censoring is a
#: property of the measurement, so it applies identically to every scale
#: written from it.
BASE_PROPERTY = "base_property"

#: Column holding the ChEMBL ``standard_relation`` that made the row censored.
RELATION = "relation"

#: Relations grouped as "below the assay's floor" and "above its ceiling", for
#: reporting the loss by direction. A direction is what an analyst needs --
#: a floor truncates the good tail of a clearance assay and a ceiling the bad
#: one.
BELOW = frozenset({"<", "<=", "<<"})
ABOVE = frozenset({">", ">=", ">>"})


def direction_of(relation: str | None) -> str:
    """``"below"``, ``"above"`` or ``"other"`` for one relation."""
    text = "" if relation is None else str(relation).strip()
    if text in BELOW:
        return "below"
    if text in ABOVE:
        return "above"
    return "other"


@dataclass(frozen=True)
class CensoredMeasurements:
    """The measurements the exact-value policy removed, kept for counting.

    ``frame`` is one row per censored measurement, carrying the (compound,
    property, relation) triple. ``measured`` names, per base property, the
    compounds that kept an exact measurement for it, which is what makes
    "this compound's *only* result was censored" answerable: a compound with
    both a censored row and an exact one has lost nothing.

    ``seen`` is the number of measurements the policy examined, and
    ``seen_by_property`` the same per base property, so the loss can be
    reported as a share rather than as a bare count.
    """

    frame: pd.DataFrame
    measured: Mapping[str, frozenset[str]] = field(default_factory=dict)
    seen: int = 0
    seen_by_property: Mapping[str, int] = field(default_factory=dict)
    #: Whether ``MMPKG_REQUIRE_EXACT_RELATION`` was in force. Recorded because
    #: it decides what counts as censored, so a report is not comparable
    #: between the two policies.
    strict: bool = False

    @classmethod
    def empty(cls) -> CensoredMeasurements:
        """A record of no censoring at all, for a build that saw none."""
        return cls(frame=empty_frame())

    @classmethod
    def from_split(
        cls,
        kept: pd.DataFrame,
        censored: pd.DataFrame,
        strict: bool = False,
        assay_column: str = "assay_concat",
    ) -> CensoredMeasurements:
        """Build the record from the two halves
        :func:`mmp_kg.utils.mmpdb_utils.split_censored_measurements` returned.

        Both halves are needed: the censored rows say what was lost, and the
        kept rows say which compounds lost nothing because they were also
        measured exactly.
        """
        frame = _triples(censored, assay_column)
        measured: dict[str, frozenset[str]] = {}
        seen_by_property: dict[str, int] = {}
        for half in (kept, censored):
            if half is None or half.empty or assay_column not in half.columns:
                continue
            base = _base_properties(half, assay_column)
            for name, count in base.value_counts().items():
                seen_by_property[str(name)] = (
                    seen_by_property.get(str(name), 0) + int(count)
                )
        if kept is not None and not kept.empty and assay_column in kept.columns:
            exact = _triples(kept, assay_column)
            for name, group in exact.groupby(BASE_PROPERTY):
                measured[str(name)] = frozenset(group[COMPOUND])
        seen = int(len(kept) if kept is not None else 0) + len(frame)
        return cls(
            frame=frame,
            measured=measured,
            seen=seen,
            seen_by_property=seen_by_property,
            strict=bool(strict),
        )

    @classmethod
    def from_assay_data(
        cls, assay_data: pd.DataFrame | None, settings: Settings | None = None
    ) -> CensoredMeasurements:
        """Build the record from the frame the run was built from.

        The same split the properties file was written through, run again over
        the same rows, so the record describes exactly the measurements that
        did not reach mmpdb. It is derived from the assay data rather than
        threaded out of ``write_properties_file`` for the reason
        :class:`mmp_kg.utils.provenance.BuildDocuments` is: the export needs it
        whether or not this run wrote the properties file, and a
        ``--skip-mmpdb`` run writes no properties file at all.
        """
        # Imported here: mmpdb_utils imports this module, so importing it at
        # module scope would be a cycle.
        from mmp_kg.utils import mmpdb_utils

        # Resolved once, here, and then passed to the split. Reading
        # ``require_exact_relation`` off the argument instead recorded
        # ``strict=False`` whenever a caller left ``settings`` out while the
        # process-wide settings had it set -- the split resolving them for
        # itself and filtering strictly all the same. The report then labelled
        # strict counts "default", which is the one thing it must not get
        # wrong, the two policies censoring different rows.
        settings = settings or get_settings()
        if assay_data is None or assay_data.empty:
            return cls(frame=empty_frame(), strict=settings.require_exact_relation)
        kept, censored = mmpdb_utils.split_censored_measurements(
            assay_data, settings
        )
        return cls.from_split(
            kept, censored, strict=settings.require_exact_relation
        )

    @property
    def base_properties(self) -> tuple[str, ...]:
        """Base properties that lost at least one measurement, sorted."""
        if self.frame.empty:
            return ()
        return tuple(sorted(set(self.frame[BASE_PROPERTY])))

    def censored_only(self, base_property: str) -> frozenset[str]:
        """Compounds whose *only* result for this property was censored.

        A compound measured both ways keeps its exact value, so it is not in
        this set: its pairs are unaffected.
        """
        if self.frame.empty:
            return frozenset()
        rows = self.frame.loc[self.frame[BASE_PROPERTY] == str(base_property)]
        return frozenset(rows[COMPOUND]) - self.measured.get(str(base_property), frozenset())

    def directions(self, base_property: str) -> dict[str, int]:
        """Censored measurements for one property, counted by direction."""
        out = {"below": 0, "above": 0, "other": 0}
        if self.frame.empty:
            return out
        rows = self.frame.loc[self.frame[BASE_PROPERTY] == str(base_property)]
        for relation in rows[RELATION]:
            out[direction_of(relation)] += 1
        return out

    def totals(self) -> dict[str, int]:
        """Censored measurements over the whole build, by direction."""
        out = {
            "measurements_seen": int(self.seen),
            "censored": len(self.frame),
            "below": 0,
            "above": 0,
            "other": 0,
        }
        for relation in self.frame[RELATION] if not self.frame.empty else ():
            out[direction_of(relation)] += 1
        return out


def empty_frame() -> pd.DataFrame:
    """An empty record, with the columns a populated one carries."""
    return pd.DataFrame({COMPOUND: [], BASE_PROPERTY: [], RELATION: []}).astype(str)


def _base_properties(frame: pd.DataFrame, assay_column: str) -> pd.Series:
    """The assay labels of ``frame``, sanitised to property names."""
    return frame[assay_column].map(property_scaling.sanitise_property_name).astype(str)


def _triples(frame: pd.DataFrame, assay_column: str) -> pd.DataFrame:
    """The (compound, property, relation) triples of ``frame``."""
    if (
        frame is None
        or frame.empty
        or assay_column not in frame.columns
        or "molregno" not in frame.columns
    ):
        return empty_frame()
    out = pd.DataFrame({
        COMPOUND: frame["molregno"].astype(str),
        BASE_PROPERTY: _base_properties(frame, assay_column),
        RELATION: (
            frame["standard_relation"].astype("string").str.strip().fillna("")
            if "standard_relation" in frame.columns
            else ""
        ),
    })
    return out.reset_index(drop=True)


#: What the per-property entry of the report calls each count, so the report,
#: the log lines and the tests cannot drift apart.
USABLE = "usable"
BLOCKED_BY_CENSORING = "blocked_by_censoring"
BLOCKED_WITH_A_CENSORED_MEMBER = "blocked_with_a_censored_member"


def _pair_counts(
    pairs: pd.DataFrame,
    measured: frozenset[str] | set[str],
    censored_only: frozenset[str] | set[str],
) -> tuple[dict[str, int], dict[str, int]]:
    """Usable and blocked pair counts for one property.

    Returns ``(distinct unordered pairs, pair rows)``. Both are given because
    they answer different questions: the unordered count is how many compound
    pairs an analyst can compare, and the row count is how many (pair, rule
    environment, constant) contexts mmpdb would have had statistics from.

    A pair is *usable* when both compounds hold a value for the property,
    *blocked by censoring* when it is not usable and every member without a
    value had only a censored result, and *blocked with a censored member*
    when it is not usable and at least one member had only a censored result.
    The first is what censoring alone cost; see the module docstring.
    """
    first, second = pairs["compound1"], pairs["compound2"]
    first_has, second_has = first.isin(measured), second.isin(measured)
    first_cens, second_cens = first.isin(censored_only), second.isin(censored_only)

    usable = first_has & second_has
    sole = (~usable) & (first_has | first_cens) & (second_has | second_cens)
    any_censored = (~usable) & (
        (~first_has & first_cens) | (~second_has & second_cens)
    )

    masks = {
        USABLE: usable,
        BLOCKED_BY_CENSORING: sole,
        BLOCKED_WITH_A_CENSORED_MEMBER: any_censored,
    }
    rows = {name: int(mask.sum()) for name, mask in masks.items()}
    distinct = {
        name: int(pairs.loc[mask, "pair_key"].nunique()) for name, mask in masks.items()
    }
    return distinct, rows


def unordered_pair_key(pairs: pd.DataFrame) -> pd.Series:
    """Identity of the unordered pair each ``pair`` row stands for.

    mmpdb's ``compound1``/``compound2`` order follows its canonicalisation of
    the *rule*, not any asymmetry between the compounds, so counting distinct
    pairs means ordering the two ids -- lexicographically, as
    ``get_compound_compound_edges`` does, for the reasons given there.
    """
    both = pairs[["compound1", "compound2"]]
    return both.min(axis=1) + "|" + both.max(axis=1)


def summarise(
    record: CensoredMeasurements,
    property_names: Sequence[str],
    measured_by_property: Mapping[str, Iterable[str]],
    pairs: pd.DataFrame,
) -> dict[str, dict]:
    """Per-property figures, keyed by the property name the graph uses.

    Keyed on the *written* property name -- ``3301370_CL_..._Homo_sapiens``,
    ``..._log``, ``..._z`` -- because that is what a ``Property`` node and a
    ``MMP_RULE_ENVIRONMENT`` relationship carry, so the report can be compared
    against the graph without string surgery. The censored measurement counts
    repeat across the scales of one assay, censoring being a property of the
    measurement; the pair counts need not, because a scale is not written for
    every compound the raw column covers (a non-positive value is dropped from
    a log scale).

    ``pairs`` is the frame ``get_pair_compounds`` returns, with
    :func:`unordered_pair_key` already applied.
    """
    out: dict[str, dict] = {}
    for name in property_names:
        base, scale = property_scaling.split_scale(name)
        measured = frozenset(str(c) for c in measured_by_property.get(name, ()))
        lost = record.censored_only(base)
        distinct, rows = _pair_counts(pairs, measured, lost)
        directions = record.directions(base)
        out[str(name)] = {
            "base_property": base,
            "scale": scale,
            "measurements_seen": int(record.seen_by_property.get(base, 0)),
            "censored": int(directions["below"] + directions["above"]
                            + directions["other"]),
            "censored_below": directions["below"],
            "censored_above": directions["above"],
            "censored_other": directions["other"],
            "compounds_censored_only": len(lost),
            "compounds_measured": len(measured),
            "pairs": distinct,
            "pair_rows": rows,
        }
    return out


def report_payload(
    record: CensoredMeasurements, properties: Mapping[str, dict]
) -> dict:
    """The censoring report, as JSON-ready data.

    Shaped like :func:`mmp_kg.utils.property_scaling.scaling_report`, which is
    the established pattern for a report written beside the properties file.
    """
    return {
        "policy": "strict" if record.strict else "default",
        "totals": record.totals(),
        "properties": {name: dict(entry) for name, entry in sorted(properties.items())},
        "note": (
            "A censored measurement is a detection-limit threshold, not a "
            "value, and is excluded before indexing; nothing here is imputed. "
            "'blocked_by_censoring' counts pairs whose every unmeasured member "
            "had only a censored result, so censoring alone is why the pair "
            "contributes nothing; 'blocked_with_a_censored_member' also counts "
            "pairs whose other member was never measured for the property, so "
            "it is the wider figure. Counts repeat across the scales of one "
            "assay because censoring is a property of the measurement."
        ),
    }


def log_property_losses(record: CensoredMeasurements, properties: Mapping[str, dict]) -> None:
    """Say per property what censoring cost, at the point of export.

    One line per property that lost something, naming the pairs as well as the
    measurements: the measurements are countable before indexing, the pairs
    only afterwards, and it is the pairs that decide whether a statistic is
    worth reading.
    """
    for name, entry in sorted(properties.items()):
        if not entry["censored"]:
            continue
        _logger.warning(
            "  %s: %d censored measurement(s) (below: %d, above: %d) left %d "
            "compound(s) with no value; %d pair(s) usable, %d blocked by "
            "censoring alone, %d with a censored member",
            name, entry["censored"], entry["censored_below"],
            entry["censored_above"], entry["compounds_censored_only"],
            entry["pairs"][USABLE],
            entry["pairs"][BLOCKED_BY_CENSORING],
            entry["pairs"][BLOCKED_WITH_A_CENSORED_MEMBER],
        )
