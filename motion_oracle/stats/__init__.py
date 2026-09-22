"""Statistical acceptance: confidence intervals, equivalence tests and the SPRT.

The question this package answers is the second half of the research question:
*how many test runs are statistically needed to accept or reject a software
release?* Three layers, in increasing order of how much they save:

:mod:`intervals`  fixed-sample evidence - t and bootstrap confidence intervals,
                  one-sided upper bounds, TOST equivalence, tolerance bounds.
:mod:`sprt`       sequential evidence - Wald's test, run by run, stopping as
                  soon as the accumulated log-likelihood ratio crosses a
                  boundary.
:mod:`power`      how well either performs - operating characteristic curves,
                  average sample number, and the fixed-n baseline to beat.
"""

from __future__ import annotations

from .intervals import (
    CIResult,
    EquivalenceResult,
    bootstrap_ci,
    mean_ci_t,
    one_sided_upper_bound,
    tolerance_upper_bound,
    tost_equivalence,
)
from .sprt import (
    SPRT,
    BernoulliSPRT,
    GaussianSPRT,
    SequentialTTest,
    SprtBoundaries,
    SprtDecision,
    SprtResult,
)
from .acceptance import (
    AcceptanceVerdict,
    MetricVerdict,
    evaluate_build,
    evaluate_metric,
    evaluate_suite,
    sequential_stopper,
)
from .power import (
    OperatingCharacteristic,
    average_sample_number,
    compare_sprt_to_fixed,
    fixed_n_for_mean_test,
    operating_characteristic,
    wald_asn,
)

__all__ = [
    "CIResult", "EquivalenceResult", "mean_ci_t", "bootstrap_ci",
    "one_sided_upper_bound", "tolerance_upper_bound", "tost_equivalence",
    "SPRT", "SprtBoundaries", "SprtDecision", "SprtResult",
    "GaussianSPRT", "BernoulliSPRT", "SequentialTTest",
    "OperatingCharacteristic", "operating_characteristic",
    "average_sample_number",
    "fixed_n_for_mean_test", "wald_asn", "compare_sprt_to_fixed",
    "AcceptanceVerdict", "MetricVerdict",
    "evaluate_build", "evaluate_metric", "evaluate_suite",
    "sequential_stopper",
]
