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
clearance, reads from 3 to 150 -- and whether a pair survives depends on where
its two measurements fell, which is the quantity the statistics are about. Low
clearance is the good outcome, so a transformation pushing a compound below the
floor produces a pair that vanishes, and the same holds at the ceiling. The
selection is on the outcome, in both tails.

What that selection did to a given rule's ``count``, ``avg``, ``std`` and
``p_value`` is **not determined by the figures here, and this module claims no
direction for it** (``num_pairs`` is not among them: the export reads it from
``rule_environment``, not from the property's statistics row):

* truncation bounds the measurements, not the paired differences -- two results
  both reported as ``<3.0`` may differ by almost nothing, while a pair running
  from 10 to 100 survives;
* discarding pairs whose difference was near zero, both members against the
  same bound, can raise the mean magnitude of what remains rather than lower
  it;
* a pair with both members censored against the same bound has no knowable
  delta, so it carries no direction at all -- though two bounds on opposite
  sides do give one, ``<3.0`` against ``>150.0`` being an increase of more than
  147.

So the bias is potential, its direction and magnitude unknown from these counts
alone, and what any ``p_value`` would have been on complete data is unknown with
them. Establishing either needs a model that uses the censored information,
which is the separately planned work named below. What this module does is size
the discarded fraction, so a reader can see which rules rest on a small
selected subset. Before it the only signal was one aggregate log line covering
all 15 assays at once, and censoring is not spread evenly across them: on the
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

#: Column holding the ChEMBL ``standard_relation`` that excluded the row.
RELATION = "relation"

#: Column holding which kind of exclusion the row is -- ``below``, ``above`` or
#: ``other``. Derived from the relation once, when the record is built, because
#: every count here turns on it.
DIRECTION = "direction"

#: Column holding the number ChEMBL reported, which for a censored row is the
#: *limit* and not a measurement -- 3.0 for ``<3.0``. Kept because a bound and
#: an exact value together can prove which way a blocked pair moved, even
#: though neither gives the size of the move. Nothing is imputed from it: see
#: :func:`mmp_kg.utils.censored_edges.pair_directions`.
VALUE = "value"

#: Relations grouped as "below the assay's floor" and "above its ceiling", for
#: reporting the loss by direction. A direction is what an analyst needs --
#: a floor truncates the good tail of a clearance assay and a ceiling the bad
#: one.
BELOW = frozenset({"<", "<=", "<<"})
ABOVE = frozenset({">", ">=", ">>"})

#: Values of ``unindexed_reason`` on an entry in the report's
#: ``unindexed_properties`` section -- why the build holds no property for the
#: assay. ``ALL_MEASUREMENTS_EXCLUDED`` is the case the section exists for.
#: ``NO_COLUMN_DESPITE_EXACT_MEASUREMENTS`` says only that exact measurements
#: survived and no column was written from them, which the requested scales can
#: cause on their own, so the loss there is not the whole assay.
ALL_MEASUREMENTS_EXCLUDED = "all_measurements_excluded"
NO_COLUMN_DESPITE_EXACT_MEASUREMENTS = "no_column_despite_exact_measurements"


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

    ``frame`` is one row per *excluded* measurement, carrying the (compound,
    property, relation) triple and the direction derived from the relation.
    ``measured`` names, per base property, the compounds that kept an exact
    measurement for it, which is what makes "this compound's *only* result was
    censored" answerable: a compound with both a censored row and an exact one
    has lost nothing.

    **Not every excluded row is a censored one, and they are kept apart.** The
    exact-value policy also removes ``~`` and ``!=``, and under
    ``MMPKG_REQUIRE_EXACT_RELATION`` it removes rows with no relation at all --
    which is most of ChEMBL. None of those is evidence of a detection limit, so
    they are counted as ``excluded_other`` and take no part in the censored
    compound sets or the pair counts. Counting them as censoring attributed
    blocked pairs to an assay window that was never reached.

    ``seen`` is the number of measurements the policy examined, and
    ``seen_by_property`` the same per base property, so the loss can be
    reported as a share rather than as a bare count.
    """

    frame: pd.DataFrame
    measured: Mapping[str, frozenset[str]] = field(default_factory=dict)
    #: The retained measurements as (compound, base property, value) rows --
    #: the same compounds ``measured`` names, with the numbers. Carried because
    #: a bound and an exact value together can prove which way a blocked pair
    #: moved, which a set of names cannot.
    exact: pd.DataFrame = field(default_factory=lambda: empty_exact_frame())
    seen: int = 0
    seen_by_property: Mapping[str, int] = field(default_factory=dict)
    #: Whether ``MMPKG_REQUIRE_EXACT_RELATION`` was in force. Recorded because
    #: it decides what counts as censored, so a report is not comparable
    #: between the two policies.
    strict: bool = False
    #: The transform each base property is indexed on, as
    #: :func:`mmp_kg.utils.property_scaling.resolve_transforms` chose it for
    #: this run. Recorded because a bound that proves a difference in the raw
    #: data does not always prove one on the scale the property is indexed on:
    #: see :func:`mmp_kg.utils.censored_edges.pair_directions`. Empty where the
    #: record was built without the assay data's type and unit columns, which
    #: the resolution reads; a consumer then has to treat the transform as
    #: unknown rather than as the identity.
    transforms: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def empty(cls) -> CensoredMeasurements:
        """A record of no censoring at all, for a build that saw none."""
        return cls(frame=empty_frame(), exact=empty_exact_frame())

    @classmethod
    def from_split(
        cls,
        kept: pd.DataFrame,
        censored: pd.DataFrame,
        strict: bool = False,
        assay_column: str = "assay_concat",
        transforms: Mapping[str, str] | None = None,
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
        exact_values = _exact_values(kept, assay_column)
        if not exact_values.empty:
            for name, group in exact_values.groupby(BASE_PROPERTY):
                measured[str(name)] = frozenset(group[COMPOUND])
        seen = int(len(kept) if kept is not None else 0) + len(frame)
        return cls(
            frame=frame,
            measured=measured,
            transforms=dict(transforms or {}),
            exact=exact_values,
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
            return cls(
                frame=empty_frame(),
                exact=empty_exact_frame(),
                strict=settings.require_exact_relation,
            )
        kept, censored = mmpdb_utils.split_censored_measurements(
            assay_data, settings
        )
        # Resolved on the rows the build indexes, prepared the way the
        # properties writer prepares them, so the record and the build cannot
        # disagree about which scale a property is indexed on. Resolving on the
        # whole of ``assay_data`` was wrong rather than merely untidy: a
        # censored ``>105`` row carries a value the build never indexes, and
        # ``choose_transform`` reads the values to decide whether a column
        # reported in ``%`` behaves like a percentage, so one such row moved a
        # genuine percentage column from ``logit`` to ``log10`` here while the
        # writer kept it on ``logit``. ``prepared_properties`` also sanitises
        # the labels before the grouping rather than after it, so two labels
        # sanitising alike are resolved as the one property the writer pivots
        # them into.
        transforms = property_scaling.resolve_transforms(
            mmpdb_utils.prepared_properties(kept), settings.property_transforms
        )
        return cls.from_split(
            kept, censored, strict=settings.require_exact_relation,
            transforms=transforms,
        )

    @property
    def base_properties(self) -> tuple[str, ...]:
        """Base properties that lost at least one measurement, sorted."""
        if self.frame.empty:
            return ()
        return tuple(sorted(set(self.frame[BASE_PROPERTY])))

    def _rows_for(self, base_property: str, directions: tuple[str, ...]) -> pd.DataFrame:
        """Excluded rows for one property, of the given kinds."""
        if self.frame.empty:
            return self.frame
        return self.frame.loc[
            (self.frame[BASE_PROPERTY] == str(base_property))
            & self.frame[DIRECTION].isin(directions)
        ]

    def censored_only(self, base_property: str) -> frozenset[str]:
        """Compounds whose *only* result for this property was a **bound**.

        A compound measured both ways keeps its exact value, so it is not in
        this set: its pairs are unaffected. Nor is a compound excluded for a
        relation that is not a bound -- ``~``, ``!=``, or, under strict mode, no
        relation at all. Those rows say nothing about the assay's window, so
        counting them here attributed pairs to censoring that no detection limit
        had touched: under strict mode a compound whose one measurement carried
        no relation, which is most of ChEMBL, blocked its pairs "by censoring".
        They are reported by :meth:`excluded_other_only` instead.
        """
        rows = self._rows_for(base_property, ("below", "above"))
        if rows.empty:
            return frozenset()
        return frozenset(rows[COMPOUND]) - self.measured.get(
            str(base_property), frozenset()
        )

    def excluded_other_only(self, base_property: str) -> frozenset[str]:
        """Compounds left with no value by an exclusion that is not a bound.

        Reported, and kept out of every censoring count: the measurement was
        rejected as inexact, which is not the same finding and does not say the
        result was outside the assay's range.
        """
        rows = self._rows_for(base_property, ("other",))
        if rows.empty:
            return frozenset()
        return (
            frozenset(rows[COMPOUND])
            - self.measured.get(str(base_property), frozenset())
            - self.censored_only(base_property)
        )

    def directions(self, base_property: str) -> dict[str, int]:
        """Excluded measurements for one property, counted by kind.

        ``below`` and ``above`` are the censored ones; ``other`` is every
        further exclusion the exact-value policy made.
        """
        out = {"below": 0, "above": 0, "other": 0}
        if self.frame.empty:
            return out
        rows = self.frame.loc[self.frame[BASE_PROPERTY] == str(base_property)]
        for direction in rows[DIRECTION]:
            out[direction] += 1
        return out

    def totals(self) -> dict[str, int]:
        """Excluded measurements over the whole build, by kind.

        ``censored`` is the bounded rows alone -- the detection-limit results
        this module is about. ``excluded_other`` is the rest of what the
        exact-value policy removed, kept separate because it is not evidence of
        an assay window.
        """
        out = {"measurements_seen": int(self.seen), "below": 0, "above": 0,
               "excluded_other": 0}
        for direction in self.frame[DIRECTION] if not self.frame.empty else ():
            out["excluded_other" if direction == "other" else direction] += 1
        out["censored"] = out["below"] + out["above"]
        return out


def empty_frame() -> pd.DataFrame:
    """An empty record, with the columns a populated one carries."""
    frame = pd.DataFrame(
        {COMPOUND: [], BASE_PROPERTY: [], RELATION: [], DIRECTION: []}
    ).astype(str)
    frame[VALUE] = pd.Series([], dtype="float64")
    return frame


def empty_exact_frame() -> pd.DataFrame:
    """An empty frame of retained measurements, with a populated one's columns."""
    frame = pd.DataFrame({COMPOUND: [], BASE_PROPERTY: []}).astype(str)
    frame[VALUE] = pd.Series([], dtype="float64")
    return frame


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
    out[DIRECTION] = [direction_of(value) for value in out[RELATION]]
    out[VALUE] = _numeric_values(frame)
    return out.reset_index(drop=True)


def _exact_values(frame: pd.DataFrame, assay_column: str) -> pd.DataFrame:
    """The (compound, property, value) rows of the measurements that were kept."""
    if (
        frame is None
        or frame.empty
        or assay_column not in frame.columns
        or "molregno" not in frame.columns
    ):
        return empty_exact_frame()
    out = pd.DataFrame({
        COMPOUND: frame["molregno"].astype(str),
        BASE_PROPERTY: _base_properties(frame, assay_column),
        VALUE: _numeric_values(frame),
    })
    return out.reset_index(drop=True)


def _numeric_values(frame: pd.DataFrame) -> pd.Series:
    """``standard_value`` as a number, or all-missing where there is no column.

    A caller building a record from a frame of its own need not carry the
    values: the counts do not use them, only the direction of a blocked pair
    does, and a pair with no value on either side has no provable direction.
    """
    if "standard_value" in frame.columns:
        return pd.to_numeric(frame["standard_value"], errors="coerce").to_numpy()
    return pd.Series([float("nan")] * len(frame), dtype="float64").to_numpy()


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


def _entry(
    record: CensoredMeasurements,
    base: str,
    scale: str | None,
    measured: frozenset[str],
    pairs: pd.DataFrame,
    indexed: bool,
) -> dict:
    """One report entry, for an indexed property or an unindexed assay."""
    lost = record.censored_only(base)
    distinct, rows = _pair_counts(pairs, measured, lost)
    directions = record.directions(base)
    return {
        "base_property": base,
        "scale": scale,
        "indexed": indexed,
        "measurements_seen": int(record.seen_by_property.get(base, 0)),
        "censored": directions["below"] + directions["above"],
        "censored_below": directions["below"],
        "censored_above": directions["above"],
        "excluded_other": directions["other"],
        "compounds_censored_only": len(lost),
        "compounds_excluded_other_only": len(record.excluded_other_only(base)),
        "compounds_measured": len(measured),
        "pairs": distinct,
        "pair_rows": rows,
    }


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
        out[str(name)] = _entry(record, base, scale, measured, pairs, indexed=True)
    return out


def summarise_unindexed(
    record: CensoredMeasurements,
    property_names: Sequence[str],
    pairs: pd.DataFrame,
) -> dict[str, dict]:
    """Figures for assays that reached the graph as no property at all.

    An assay every one of whose measurements was excluded has no column in the
    properties file, so ``mmpdb index`` never sees it, there is no
    ``property_name`` row for it and :func:`summarise` -- which walks the
    database's own property names -- cannot report it. That is the *worst* case
    the report exists to describe, and it was the one case missing from it: the
    totals counted the rows while the per-property section passed over the
    assay in silence.

    Keyed on the base property, in a section of its own, and carrying
    ``scale: null`` with ``indexed: false``. No property name, node or scale is
    invented for an assay the graph does not hold.

    **An absent column does not prove every measurement was excluded**, and the
    two are reported apart under ``unindexed_reason``. The requested scales can
    leave an assay with no column while its exact measurements survive: a ``z``
    column needs spread to standardise, so under ``--property-scale z`` an assay
    measured exactly on one compound and censored on the other is written on no
    scale at all. The compounds that kept an exact value are taken from
    ``record.measured``, as they are for an indexed property, so the pair counts
    answer the same question in both sections -- a pair of a measured compound
    and a censored-only one is blocked by censoring here too, and asserting an
    empty measured set reported it as nothing at all.

    An assay that lost no measurement is not here whether or not it was
    indexed: this report covers the exclusions, and a column missing for want
    of spread is ``property_scaling``'s to report, which it does.
    """
    indexed = {property_scaling.split_scale(name)[0] for name in property_names}
    out: dict[str, dict] = {}
    for base in record.base_properties:
        if base in indexed:
            continue
        measured = frozenset(record.measured.get(base, frozenset()))
        entry = _entry(record, base, None, measured, pairs, indexed=False)
        entry["unindexed_reason"] = (
            ALL_MEASUREMENTS_EXCLUDED
            if entry["compounds_measured"] == 0
            else NO_COLUMN_DESPITE_EXACT_MEASUREMENTS
        )
        out[base] = entry
    return out


def report_payload(
    record: CensoredMeasurements,
    properties: Mapping[str, dict],
    unindexed: Mapping[str, dict] | None = None,
) -> dict:
    """The censoring report, as JSON-ready data.

    Shaped like :func:`mmp_kg.utils.property_scaling.scaling_report`, which is
    the established pattern for a report written beside the properties file.

    ``unindexed`` holds the assays the build indexed no property for, keyed by
    base property, each carrying ``unindexed_reason``; see
    :func:`summarise_unindexed`. Always present, empty where every assay that
    lost a measurement was indexed.
    """
    return {
        "policy": "strict" if record.strict else "default",
        "totals": record.totals(),
        "properties": {name: dict(entry) for name, entry in sorted(properties.items())},
        "unindexed_properties": {
            name: dict(entry) for name, entry in sorted((unindexed or {}).items())
        },
        "note": (
            "A censored measurement is a detection-limit threshold, not a "
            "value, and is excluded before indexing; nothing here is imputed. "
            "'censored' counts the bounded rows alone; 'excluded_other' counts "
            "the further rows the exact-value policy removed ('~', '!=', and "
            "under the strict policy a row with no relation), which are not "
            "evidence of a detection limit and take no part in the pair "
            "counts. 'blocked_by_censoring' counts pairs whose every unmeasured "
            "member had only a bounded result, so censoring alone is why the "
            "pair contributes nothing; 'blocked_with_a_censored_member' also "
            "counts pairs whose other member was never measured for the "
            "property, so it is the wider figure. Counts repeat across the "
            "scales of one assay because censoring is a property of the "
            "measurement. 'unindexed_properties' holds assays the build "
            "indexed no property for at all, which carry no graph node or "
            "scale; 'unindexed_reason' says whether every measurement was "
            "excluded or exact measurements survived with no column written "
            "from them, which the requested scales can cause on their own. "
            "These counts size a potential selection bias; they do not "
            "measure its direction or correct any statistic."
        ),
    }


def log_property_losses(
    record: CensoredMeasurements,
    properties: Mapping[str, dict],
    unindexed: Mapping[str, dict] | None = None,
) -> None:
    """Say per property what censoring cost, at the point of export.

    One line per property that lost something, naming the pairs as well as the
    measurements: the measurements are countable before indexing, the pairs
    only afterwards, and it is the pairs that decide whether a statistic is
    worth reading. An assay the build indexed no property for is named last and
    said to be absent from the graph, that being the largest loss available and
    the easiest to miss -- but only an assay whose every measurement was
    excluded is reported as having lost everything; where exact measurements
    survived, the line says how many were excluded and that the column is
    absent for some other reason.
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
    for name, entry in sorted((unindexed or {}).items()):
        if entry.get("unindexed_reason") == NO_COLUMN_DESPITE_EXACT_MEASUREMENTS:
            # Exact measurements survived, so the absent column is not this
            # assay losing everything: say what was excluded and no more.
            _logger.warning(
                "  %s: NOT INDEXED -- %d of %d measurement(s) excluded (%d "
                "censored, %d other) and %d compound(s) kept an exact value, "
                "so the build holds no property for this assay for another "
                "reason; %d pair(s) that censoring alone blocked have nothing "
                "in the graph to hang from",
                name, entry["censored"] + entry["excluded_other"],
                entry["measurements_seen"], entry["censored"],
                entry["excluded_other"], entry["compounds_measured"],
                entry["pairs"][BLOCKED_BY_CENSORING],
            )
            continue
        _logger.warning(
            "  %s: NOT INDEXED -- all %d measurement(s) were excluded (%d "
            "censored, %d other), so the build holds no property for this "
            "assay at all and %d pair(s) that censoring alone blocked have "
            "nothing in the graph to hang from",
            name, entry["measurements_seen"], entry["censored"],
            entry["excluded_other"], entry["pairs"][BLOCKED_BY_CENSORING],
        )
