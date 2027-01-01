"""The machine-learning layer over the matched molecular pair graph.

This package answers one question: does the graph structure predict a property
change better than methods that ignore it? Everything here exists to make that
comparison honest rather than to make a model win, so the data layer comes
first and the baselines come with it.

Four leaks this package is built to close
=========================================

**A random split over matched pairs leaks.** The two compounds of a matched
pair differ by one transformation, so a compound landing on both sides of a
random split lets a model memorise compounds instead of learning
transformations. :mod:`mmp_kg.ml.splits` therefore offers no random splitter:
it splits by scaffold or by document, and assigns every *compound* to exactly
one side so that no pair can straddle the boundary.

**The stored ``z`` scale is fitted over the whole build.** ``centre`` and
``spread`` come from every compound in the build, test rows included --
:func:`mmp_kg.utils.property_scaling.scaling_report` says so itself.
:mod:`mmp_kg.ml.scaling` refits them on the training split alone.

**A rule's statistics contain the labels being predicted.**
``MMP_RULE_ENVIRONMENT.avg`` is the mean of that rule environment's deltas for
that property, *including the pairs in the evaluation set*, so feeding it as an
input feature hands a model a fraction of its own label. :mod:`mmp_kg.ml.leakage`
recomputes every rule statistic from the training pairs alone and refuses a
feature frame carrying a stored one.

**The labels are already a biased sample.** Censored measurements are dropped
before the properties file is written, and a transformation that works well is
what pushes a compound past an assay's limit, so the discarded pairs are
disproportionately the ones where the chemistry mattered most. That cannot be
fixed here and is not imputed; it is reported, per endpoint, from
``MMP_RULE_ENVIRONMENT.censored_pairs``.

What is deliberately not here
=============================

No pooled headline metric. Supervision is spread very unevenly across
endpoints -- on a five-document build LogD7.4 holds the majority of the deltas
-- so a single number over all endpoints is the largest endpoint's number
wearing a hat. Every report in this package is per endpoint, with the test-set
size beside the figure.
"""

from mmp_kg.ml import baselines, export, features, leakage, report, scaling, splits

#: :mod:`mmp_kg.ml.gnn` is deliberately absent from this list. It imports
#: PyTorch at module level, and CI installs the ``dev`` extra only, so
#: importing it here would make every test in the suite depend on a wheel the
#: main install does not carry. Import it directly -- ``from mmp_kg.ml import
#: gnn`` -- in the places that need a model, as ``tools/run_ml_experiment.py``
#: does inside the function that trains one. Everything the leakage guards rest
#: on lives in :mod:`mmp_kg.ml.features`, which needs nothing but pandas and is
#: therefore tested on every commit.
__all__ = [
    "baselines", "export", "features", "leakage", "report", "scaling", "splits",
]
