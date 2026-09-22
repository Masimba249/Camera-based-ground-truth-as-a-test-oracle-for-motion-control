"""The release gate: from a pile of run metrics to a pass/fail decision.

This is where the two halves of the research question meet. The oracle supplies
trustworthy measurements; this module decides how many of them are needed and
what they mean.

The decision procedure
----------------------
For each gated metric, in this order:

1. **Sequential test.** A Wald SPRT discriminates "mean at or below
   ``limit - indifference``" from "mean at ``limit``". Fed run by run, it stops
   as soon as either boundary is crossed. This is what sets the run count.
2. **Confidence interval.** A one-sided upper confidence bound on the mean, for
   the report. A decision without an effect size is not a useful engineering
   result - "rejected" is much less actionable than "rejected; the mean is
   3.2 % against a 2.0 % limit, 95 % CI [3.0, 3.4]".
3. **Tolerance bound.** Where the requirement is per-run rather than on the
   average, the 95/95 bound says what fraction of runs comply.

A caveat worth stating plainly: an interval computed on data gathered under a
sequential stopping rule is not exactly valid, because the stopping time and the
data are dependent - stopping early on an accept slightly biases the sample low.
The *decision* carries the guarantee, because that is what the SPRT controls and
what the operating-characteristic study measures directly. The intervals are
reported as effect sizes to make the decision actionable, and they are computed
over exactly the runs the decision consumed.

A build passes only if *every* gated metric passes. Metrics are not combined
into a score: a robot that drives 1 m accurately but cannot stop is not
half-acceptable, and averaging would say it was.

Multiplicity
------------
Gating on five metrics at alpha = 0.05 each gives a family-wise false-reject
rate near 23 %, which would mean roughly one good build in four rejected. The
default is therefore a Bonferroni split of alpha across the gated metrics; beta
is deliberately *not* split, because the union of failure modes only makes it
harder for a bad build to escape, and inflating beta to compensate would be
optimising the wrong error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import AcceptanceConfig, MetricLimit
from .intervals import (CIResult, bootstrap_ci, one_sided_upper_bound,
                        tolerance_upper_bound)
from .sprt import GaussianSPRT, SPRT, SequentialTTest, SprtDecision, SprtResult


@dataclass
class MetricVerdict:
    """The decision on one metric, with all the evidence behind it."""

    metric: str
    limit: MetricLimit
    decision: str                     # "accept" | "reject" | "inconclusive"
    n_runs: int                       # runs the sequential test actually consumed
    mean: float
    sd: float
    n_available: int = 0              # runs that were on hand
    maneuver: str = ""                # which maneuver produced these runs
    sprt: Optional[SprtResult] = None
    upper_bound: Optional[CIResult] = None
    tolerance: Optional[CIResult] = None
    bootstrap: Optional[CIResult] = None
    alpha_used: float = 0.05
    margin: float = float("nan")      # limit - mean, in the metric's own unit
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.decision == "accept"

    @property
    def runs_saved(self) -> int:
        """Runs that did not have to be executed because the test stopped early."""
        return max(0, self.n_available - self.n_runs)

    def summary(self) -> str:
        unit = self.limit.unit
        u = f" {unit}" if unit else ""
        bound = (f", 95% upper bound {self.upper_bound.high:.4g}{u}"
                 if self.upper_bound and math.isfinite(self.upper_bound.high) else "")
        spare = (f" (of {self.n_available} available)"
                 if self.n_available > self.n_runs else "")
        where = f"{self.maneuver}/" if self.maneuver else ""
        return (f"{where}{self.metric}: {self.decision.upper()} after "
                f"{self.n_runs} runs{spare} - mean {self.mean:.4g}{u} vs limit "
                f"{self.limit.limit:.4g}{u}{bound}")

    def to_dict(self) -> Dict[str, object]:
        return {
            "metric": self.metric, "maneuver": self.maneuver,
            "decision": self.decision, "n_runs": self.n_runs,
            "n_available": self.n_available, "runs_saved": self.runs_saved,
            "mean": self.mean, "sd": self.sd, "margin": self.margin,
            "alpha_used": self.alpha_used, "note": self.note,
            "limit": {"limit": self.limit.limit, "direction": self.limit.direction,
                      "indifference": self.limit.indifference, "unit": self.limit.unit,
                      "description": self.limit.description},
            "sprt": self.sprt.to_dict() if self.sprt else None,
            "upper_bound": self.upper_bound.to_dict() if self.upper_bound else None,
            "tolerance": self.tolerance.to_dict() if self.tolerance else None,
            "bootstrap": self.bootstrap.to_dict() if self.bootstrap else None,
        }


@dataclass
class AcceptanceVerdict:
    """The overall release decision."""

    build_id: str
    decision: str                     # "accept" | "reject" | "inconclusive"
    metrics: List[MetricVerdict] = field(default_factory=list)
    total_runs: int = 0
    runs_by_maneuver: Dict[str, int] = field(default_factory=dict)
    alpha: float = 0.05
    beta: float = 0.10
    notes: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.decision == "accept"

    @property
    def failures(self) -> List[MetricVerdict]:
        return [m for m in self.metrics if m.decision == "reject"]

    @property
    def inconclusive(self) -> List[MetricVerdict]:
        return [m for m in self.metrics if m.decision == "inconclusive"]

    def summary(self) -> str:
        lines = [f"BUILD {self.build_id}: {self.decision.upper()} "
                 f"({self.total_runs} runs total, alpha={self.alpha:g}, beta={self.beta:g})"]
        for m in self.metrics:
            mark = {"accept": "PASS", "reject": "FAIL", "inconclusive": "????"}[m.decision]
            lines.append(f"  [{mark}] {m.summary()}")
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        return {"build_id": self.build_id, "decision": self.decision,
                "total_runs": self.total_runs,
                "runs_by_maneuver": dict(self.runs_by_maneuver),
                "alpha": self.alpha, "beta": self.beta, "notes": list(self.notes),
                "metrics": [m.to_dict() for m in self.metrics]}


def _pilot_sigma(values: Sequence[float], limit: MetricLimit,
                 floor_fraction: float = 0.05) -> float:
    """Standard deviation for the sequential test, with a sensible floor.

    A sample standard deviation from five runs is itself noisy, and an unlucky
    low estimate makes the SPRT wildly overconfident - it would stop after three
    runs on almost no evidence. The floor ties sigma to the indifference zone, so
    the test can never claim more precision than the specification itself
    distinguishes.

    One caveat, stated rather than hidden: when this fallback is used on a
    finished results directory, sigma is estimated from the same runs the
    sequential test then consumes, which is a mild look-ahead. In the intended
    workflow it does not arise - sigma is a *design* parameter measured once
    during golden-build characterisation and passed in explicitly, which is what
    ``run --sequential`` and the studies do.
    """
    a = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    width = abs(limit.h1_mean - limit.h0_mean)
    floor = max(floor_fraction * width, 1e-9)
    return max(sd, floor)


def make_metric_test(limit: MetricLimit, sigma: float, alpha: float, beta: float,
                     n_min: int, n_max: int, kind: str = "gaussian") -> SPRT:
    """Build the sequential test for one metric limit.

    For a ``lower`` metric (bigger is better) the observations are negated by
    the caller so that the test always looks for an *upper* excursion. Keeping
    one direction inside the test keeps the boundary arithmetic honest.
    """
    mu0, mu1 = limit.h0_mean, limit.h1_mean
    if limit.direction == "lower":
        mu0, mu1 = -mu0, -mu1
    if kind in ("t", "sequential-t"):
        return SequentialTTest.from_limits(mu0, mu1, sigma, alpha, beta, n_min, n_max)
    return GaussianSPRT(mu0, mu1, sigma, alpha, beta, n_min, n_max)


def evaluate_metric(metric: str, values: Sequence[float], limit: MetricLimit,
                    cfg: AcceptanceConfig, alpha: Optional[float] = None,
                    sigma: Optional[float] = None,
                    test_kind: str = "gaussian",
                    maneuver: str = "") -> MetricVerdict:
    """Decide one metric from its observed values."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    alpha = cfg.alpha if alpha is None else float(alpha)

    if n == 0:
        return MetricVerdict(metric, limit, "inconclusive", 0, float("nan"),
                             float("nan"), n_available=0, maneuver=maneuver,
                             alpha_used=alpha,
                             note="no valid runs produced this metric")

    sigma_used = _pilot_sigma(clean, limit) if sigma is None else float(sigma)

    # Orient everything so that "larger is worse".
    signed = [(-v if limit.direction == "lower" else v) for v in clean]

    test = make_metric_test(limit, sigma_used, alpha, cfg.beta, cfg.n_min, cfg.n_max,
                            kind=test_kind)
    if cfg.truncation_rule == "conservative":
        test._truncate = lambda llr: SprtDecision.REJECT  # type: ignore[assignment]
    sprt = test.run(signed)

    decision = {"accept": "accept", "reject": "reject",
                "continue": "inconclusive"}[sprt.decision.value]

    # Descriptive statistics are computed over exactly the runs the decision
    # used, not over every run that happened to be on disk. Mixing the two
    # would report an interval from data the test never saw.
    used = clean[:max(1, sprt.n)]
    m = len(used)
    mean = float(np.mean(used))
    sd = float(np.std(used, ddof=1)) if m > 1 else float("nan")

    upper = tolerance = boot = None
    if m >= 2:
        upper = one_sided_upper_bound(used, cfg.confidence)
    if m >= 3:
        tolerance = tolerance_upper_bound(used, 0.95, cfg.confidence)
        boot = bootstrap_ci(used, cfg.confidence, cfg.bootstrap_resamples)

    margin = (limit.limit - mean) if limit.direction == "upper" else (mean - limit.limit)
    note = ""
    if sprt.truncated:
        note = (f"sequential test hit its {cfg.n_max}-run cap and was decided on "
                f"the likelihood; treat the result as borderline")
    return MetricVerdict(metric=metric, limit=limit, decision=decision,
                         n_runs=sprt.n, mean=mean, sd=sd, n_available=n,
                         maneuver=maneuver, sprt=sprt, upper_bound=upper,
                         tolerance=tolerance, bootstrap=boot, alpha_used=alpha,
                         margin=margin, note=note)


def evaluate_build(series: Dict[str, Sequence[float]], cfg: AcceptanceConfig,
                   build_id: str = "unknown",
                   runs_by_maneuver: Optional[Dict[str, int]] = None,
                   correct_multiplicity: bool = True,
                   test_kind: str = "gaussian") -> AcceptanceVerdict:
    """Decide a whole build from one series of values per gated metric.

    Only metrics that appear in both ``series`` and ``cfg.limits`` are gated; a
    metric with a limit but no data is reported as inconclusive rather than
    quietly skipped, because a gate that silently does not run is worse than no
    gate at all.
    """
    gated = list(cfg.limits.keys())
    k = max(1, len(gated))
    alpha_each = cfg.alpha / k if correct_multiplicity else cfg.alpha

    verdicts: List[MetricVerdict] = []
    for metric in gated:
        verdicts.append(evaluate_metric(metric, series.get(metric, []),
                                        cfg.limits[metric], cfg, alpha=alpha_each,
                                        test_kind=test_kind))

    if any(v.decision == "reject" for v in verdicts):
        decision = "reject"
    elif any(v.decision == "inconclusive" for v in verdicts):
        decision = "inconclusive"
    elif verdicts:
        decision = "accept"
    else:
        decision = "inconclusive"

    notes: List[str] = []
    if correct_multiplicity and k > 1:
        notes.append(f"alpha Bonferroni-split across {k} gated metrics: "
                     f"{alpha_each:.4f} each, {cfg.alpha:g} family-wise")
    total = sum((runs_by_maneuver or {}).values()) or max(
        (v.n_runs for v in verdicts), default=0)

    return AcceptanceVerdict(build_id=build_id, decision=decision, metrics=verdicts,
                             total_runs=total,
                             runs_by_maneuver=dict(runs_by_maneuver or {}),
                             alpha=cfg.alpha, beta=cfg.beta, notes=notes)


def evaluate_suite(series_by_maneuver: Dict[str, Dict[str, Sequence[float]]],
                   cfg: AcceptanceConfig, build_id: str = "unknown",
                   runs_by_maneuver: Optional[Dict[str, int]] = None,
                   correct_multiplicity: bool = True,
                   test_kind: str = "gaussian") -> AcceptanceVerdict:
    """Decide a build from a whole suite, gating each maneuver on its own limits.

    ``series_by_maneuver`` maps maneuver name -> metric name -> run values.

    Every (maneuver, metric) pair is a separate hypothesis test, and the
    family-wise error rate is split across all of them. Five maneuvers with four
    gates each is twenty tests; at an uncorrected alpha of 0.05 that would reject
    roughly two good builds in three.
    """
    pairs: List[Tuple[str, str, MetricLimit]] = []
    for maneuver in sorted(series_by_maneuver):
        for metric, limit in cfg.limits_for(maneuver).items():
            pairs.append((maneuver, metric, limit))
    if not pairs:
        return AcceptanceVerdict(build_id=build_id, decision="inconclusive",
                                 alpha=cfg.alpha, beta=cfg.beta,
                                 notes=["no gated metrics for any maneuver"])

    alpha_each = cfg.alpha / len(pairs) if correct_multiplicity else cfg.alpha
    verdicts = [
        evaluate_metric(metric, series_by_maneuver[maneuver].get(metric, []),
                        limit, cfg, alpha=alpha_each, test_kind=test_kind,
                        maneuver=maneuver)
        for maneuver, metric, limit in pairs
    ]

    if any(v.decision == "reject" for v in verdicts):
        decision = "reject"
    elif any(v.decision == "inconclusive" for v in verdicts):
        decision = "inconclusive"
    else:
        decision = "accept"

    notes: List[str] = []
    if correct_multiplicity and len(pairs) > 1:
        notes.append(f"alpha Bonferroni-split across {len(pairs)} "
                     f"(maneuver, metric) gates: {alpha_each:.5f} each, "
                     f"{cfg.alpha:g} family-wise")
    runs = dict(runs_by_maneuver or {})
    total = sum(runs.values()) if runs else max((v.n_runs for v in verdicts), default=0)
    return AcceptanceVerdict(build_id=build_id, decision=decision, metrics=verdicts,
                             total_runs=total, runs_by_maneuver=runs,
                             alpha=cfg.alpha, beta=cfg.beta, notes=notes)


def sequential_stopper(limit: MetricLimit, cfg: AcceptanceConfig,
                       sigma: float, alpha: Optional[float] = None
                       ) -> Tuple[SPRT, Callable[[Sequence[float]], bool]]:
    """A live SPRT plus a predicate the runner can poll after each run.

    This is what turns the statistics from a post-hoc analysis into something
    that actually saves laboratory time: the run session stops the moment the
    test is conclusive, rather than completing a run count decided in advance.
    """
    test = make_metric_test(limit, sigma, alpha or cfg.alpha, cfg.beta,
                            cfg.n_min, cfg.n_max)

    def stop_after(values: Sequence[float]) -> bool:
        test.reset()
        signed = [(-v if limit.direction == "lower" else v)
                  for v in values if math.isfinite(v)]
        for value in signed:
            if test.update(value).is_final:
                return True
        return False

    return test, stop_after
