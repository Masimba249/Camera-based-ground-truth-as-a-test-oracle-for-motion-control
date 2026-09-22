"""Fixed-sample statistics: confidence intervals, equivalence and tolerance bounds.

Which interval answers which question
-------------------------------------
Confusing these is the most common way an otherwise careful test report ends up
claiming something it has not shown.

**Confidence interval on the mean** - "where is the average error?" Appropriate
when the specification is about typical behaviour. Narrows like 1/sqrt(n) and
can be made arbitrarily tight with enough runs.

**Tolerance bound** - "below what value do 95 % of runs fall, with 95 %
confidence?" Appropriate when the specification is about *every* run, which is
usually what a safety-adjacent motion requirement actually means. It does *not*
shrink to zero with more runs; it converges on the true percentile, and that is
the honest behaviour.

**Equivalence (TOST)** - "is the error small, rather than merely not proven
large?" A non-significant difference test is not evidence of equivalence, and
this is the test that does make that claim. It is the right frame for release
acceptance: the burden of proof should be on showing the build is *good*, not
on showing it is bad.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from scipy import stats


@dataclass
class CIResult:
    """An interval estimate with everything needed to report it."""

    estimate: float
    low: float
    high: float
    n: int
    confidence: float
    method: str
    sd: float = float("nan")
    se: float = float("nan")
    note: str = ""

    @property
    def half_width(self) -> float:
        return 0.5 * (self.high - self.low)

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def summary(self, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        return (f"{self.estimate:.4g}{u} "
                f"[{self.low:.4g}, {self.high:.4g}]{u} "
                f"({100 * self.confidence:.0f}% {self.method}, n={self.n})")

    def to_dict(self) -> Dict[str, object]:
        return {"estimate": self.estimate, "low": self.low, "high": self.high,
                "n": self.n, "confidence": self.confidence, "method": self.method,
                "sd": self.sd, "se": self.se, "note": self.note}


def _clean(data: Sequence[float]) -> np.ndarray:
    a = np.asarray(list(data), dtype=float).ravel()
    return a[np.isfinite(a)]


def mean_ci_t(data: Sequence[float], confidence: float = 0.95) -> CIResult:
    """Two-sided Student-t confidence interval for the mean.

    With the small samples this project is built around (n of 5 to 40), the t
    interval is materially wider than the normal one and the difference is not
    academic: at n = 5 the multiplier is 2.78 rather than 1.96.
    """
    a = _clean(data)
    n = len(a)
    if n == 0:
        return CIResult(float("nan"), float("nan"), float("nan"), 0, confidence, "t")
    mean = float(np.mean(a))
    if n == 1:
        return CIResult(mean, -math.inf, math.inf, 1, confidence, "t",
                        note="a single run supports no interval at all")
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    half = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1)) * se
    return CIResult(mean, mean - half, mean + half, n, confidence, "t", sd=sd, se=se)


def one_sided_upper_bound(data: Sequence[float], confidence: float = 0.95) -> CIResult:
    """One-sided upper confidence bound on the mean.

    The right tool for an upper-limit specification: we care whether the mean
    error could be above the limit, not whether it could be implausibly low.
    Using the two-sided interval's upper end instead is a common and needlessly
    conservative habit.
    """
    a = _clean(data)
    n = len(a)
    if n < 2:
        return CIResult(float(np.mean(a)) if n else float("nan"),
                        -math.inf, math.inf, n, confidence, "t-upper",
                        note="need at least two runs")
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    high = mean + float(stats.t.ppf(confidence, n - 1)) * se
    return CIResult(mean, -math.inf, high, n, confidence, "t-upper", sd=sd, se=se)


def bootstrap_ci(data: Sequence[float], confidence: float = 0.95,
                 n_resamples: int = 5000,
                 statistic: Optional[Callable[[np.ndarray], float]] = None,
                 method: str = "BCa", seed: Optional[int] = 12345) -> CIResult:
    """Bootstrap confidence interval, bias-corrected and accelerated by default.

    Worth having because several of the metrics here are strictly positive and
    right-skewed - an RMS error cannot go below zero, so its sampling
    distribution is not symmetric and the t interval's lower end can fall in
    impossible territory. BCa corrects for both the skew and the median bias.

    Falls back to the percentile method when BCa degenerates, which it does for
    a statistic that is constant across resamples.
    """
    a = _clean(data)
    n = len(a)
    if n < 3:
        return mean_ci_t(a, confidence)
    stat = statistic or (lambda x: float(np.mean(x)))
    estimate = float(stat(a))
    rng = np.random.default_rng(seed)
    try:
        # BCa needs a non-degenerate resampling distribution and complains
        # loudly when it does not get one. The fallback below handles that case
        # correctly, so the warning is noise rather than information.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                res = stats.bootstrap((a,), stat, confidence_level=confidence,
                                      n_resamples=int(n_resamples), method=method,
                                      random_state=rng, vectorized=False)
        low = float(res.confidence_interval.low)
        high = float(res.confidence_interval.high)
        used = method
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("non-finite bootstrap interval")
    except Exception:
        idx = rng.integers(0, n, size=(int(n_resamples), n))
        draws = np.array([stat(a[i]) for i in idx])
        alpha = (1.0 - confidence) / 2.0
        low = float(np.quantile(draws, alpha))
        high = float(np.quantile(draws, 1.0 - alpha))
        used = "percentile"
    return CIResult(estimate, low, high, n, confidence, f"bootstrap-{used}",
                    sd=float(np.std(a, ddof=1)),
                    se=float(np.std(a, ddof=1) / math.sqrt(n)))


def tolerance_upper_bound(data: Sequence[float], coverage: float = 0.95,
                          confidence: float = 0.95) -> CIResult:
    """One-sided normal tolerance bound: ``coverage`` of runs fall below it.

    Uses the exact non-central t factor
    ``k = t_{n-1, ncp}(confidence) / sqrt(n)`` with ``ncp = z_coverage *
    sqrt(n)``, not the normal-theory approximation, because at n = 5 the two
    differ by more than 15 %.

    Unlike a confidence interval on the mean, this bound does not collapse
    towards the mean as runs accumulate - it converges on the true 95th
    percentile. A specification that says "no run shall exceed X" needs this,
    and reporting a mean CI against it overstates the evidence considerably.
    """
    a = _clean(data)
    n = len(a)
    if n < 3:
        return CIResult(float(np.mean(a)) if n else float("nan"),
                        -math.inf, math.inf, n, confidence, "tolerance",
                        note="need at least three runs for a tolerance bound")
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    z = float(stats.norm.ppf(coverage))
    ncp = z * math.sqrt(n)
    # The noncentral-t quantile is numerically delicate at small degrees of
    # freedom and large noncentrality - exactly the corner a sequential test
    # lands in when it stops after four runs. Compute it quietly and fall back
    # on the normal-theory factor if it does not come back finite.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            k = float(stats.nct.ppf(confidence, n - 1, ncp)) / math.sqrt(n)
    note = f"k={k:.3f}"
    if not math.isfinite(k):
        z_conf = float(stats.norm.ppf(confidence))
        k = z + z_conf * math.sqrt(1.0 / n + z ** 2 / (2.0 * (n - 1)))
        note = f"k={k:.3f} (normal approximation; the exact factor overflowed at n={n})"
    return CIResult(mean, -math.inf, mean + k * sd, n, confidence,
                    f"tolerance-{100 * coverage:.0f}/{100 * confidence:.0f}",
                    sd=sd, se=sd / math.sqrt(n), note=note)


@dataclass
class EquivalenceResult:
    """Outcome of a two-one-sided-tests (TOST) equivalence check."""

    equivalent: bool
    p_value: float
    mean: float
    low_bound: float
    high_bound: float
    ci: CIResult
    n: int
    alpha: float

    def summary(self, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        verdict = "EQUIVALENT" if self.equivalent else "NOT SHOWN EQUIVALENT"
        return (f"{verdict}: mean {self.mean:.4g}{u} vs bounds "
                f"[{self.low_bound:.4g}, {self.high_bound:.4g}]{u}, "
                f"p={self.p_value:.4g}, n={self.n}")

    def to_dict(self) -> Dict[str, object]:
        return {"equivalent": self.equivalent, "p_value": self.p_value,
                "mean": self.mean, "low_bound": self.low_bound,
                "high_bound": self.high_bound, "n": self.n, "alpha": self.alpha,
                "ci": self.ci.to_dict()}


def tost_equivalence(data: Sequence[float], low_bound: float, high_bound: float,
                     alpha: float = 0.05) -> EquivalenceResult:
    """Two one-sided tests for equivalence within ``[low_bound, high_bound]``.

    Rejecting "the mean is at or below ``low_bound``" *and* "the mean is at or
    above ``high_bound``" establishes that the mean lies strictly between them.
    Equivalently, and more usefully for a report: the ``1 - 2*alpha`` confidence
    interval lies entirely inside the bounds.

    This is the test that lets a release report say "the build is good" rather
    than "we failed to prove the build is bad".
    """
    a = _clean(data)
    n = len(a)
    ci = mean_ci_t(a, confidence=1.0 - 2.0 * alpha)
    if n < 2:
        return EquivalenceResult(False, float("nan"), float(np.mean(a)) if n else float("nan"),
                                 low_bound, high_bound, ci, n, alpha)
    mean = float(np.mean(a))
    se = float(np.std(a, ddof=1)) / math.sqrt(n)
    if se <= 0:
        equivalent = low_bound < mean < high_bound
        return EquivalenceResult(equivalent, 0.0 if equivalent else 1.0, mean,
                                 low_bound, high_bound, ci, n, alpha)
    df = n - 1
    t_low = (mean - low_bound) / se
    t_high = (mean - high_bound) / se
    p_low = float(stats.t.sf(t_low, df))        # H0: mean <= low_bound
    p_high = float(stats.t.cdf(t_high, df))     # H0: mean >= high_bound
    p = max(p_low, p_high)
    return EquivalenceResult(p < alpha, p, mean, low_bound, high_bound, ci, n, alpha)


def summarise(data: Sequence[float], confidence: float = 0.95,
              n_resamples: int = 5000) -> Dict[str, object]:
    """Everything a results table wants about one metric, in one call."""
    a = _clean(data)
    if len(a) == 0:
        return {"n": 0}
    t_ci = mean_ci_t(a, confidence)
    out: Dict[str, object] = {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else float("nan"),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "median": float(np.median(a)),
        "t_ci": t_ci.to_dict(),
    }
    if len(a) >= 3:
        out["bootstrap_ci"] = bootstrap_ci(a, confidence, n_resamples).to_dict()
        out["tolerance_95_95"] = tolerance_upper_bound(a, 0.95, confidence).to_dict()
        out["upper_bound"] = one_sided_upper_bound(a, confidence).to_dict()
        # Shapiro-Wilk is reported, never acted on automatically: with n = 8 it
        # has almost no power, so "not rejected" says very little. It is here so
        # a reviewer can see whether the normal-theory intervals are plausible.
        if 3 <= len(a) <= 5000:
            try:
                out["shapiro_p"] = float(stats.shapiro(a).pvalue)
            except Exception:
                out["shapiro_p"] = float("nan")
    return out
