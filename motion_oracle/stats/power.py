"""How good is the test? Operating characteristics, ASN, and the fixed-n baseline.

A sequential test is only worth having if it actually saves runs *at the same
error rates*. This module measures that rather than asserting it:

:func:`fixed_n_for_mean_test`   the number of runs a classical fixed-sample test
                                needs - the baseline to beat.
:func:`wald_asn`                Wald's closed-form expected sample number.
:func:`operating_characteristic` Monte Carlo P(accept) and E[n] as a function of
                                the true mean, which is the only honest way to
                                report a *truncated* SPRT's real error rates.
:func:`compare_sprt_to_fixed`   the headline comparison, at matched alpha/beta.

Why Monte Carlo and not just the formulas
-----------------------------------------
Wald's boundaries ignore overshoot (the log-likelihood ratio jumps past the
boundary rather than landing on it) and his ASN approximation ignores truncation
at ``n_max``. Both effects are small but they move the error rates in the
*unconservative* direction, and a release gate should not quote a nominal 5 %
false-reject rate when the realised one is 6 %. Simulating the whole procedure
end to end costs seconds and removes the question.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .sprt import SPRT


def fixed_n_for_mean_test(mu0: float, mu1: float, sigma: float,
                          alpha: float = 0.05, beta: float = 0.10,
                          one_sided: bool = True) -> int:
    """Runs needed by a fixed-sample test to separate ``mu0`` from ``mu1``.

    The classical normal-theory formula
    ``n = ((z_alpha + z_beta) * sigma / (mu1 - mu0))^2``, rounded up, then
    inflated by one iteration of the t-distribution correction because at these
    sample sizes the normal approximation understates the requirement by a run
    or two.
    """
    delta = abs(mu1 - mu0)
    if delta <= 0 or sigma <= 0:
        raise ValueError("need a positive effect size and sigma")
    z_a = stats.norm.isf(alpha if one_sided else alpha / 2.0)
    z_b = stats.norm.isf(beta)
    n = ((z_a + z_b) * sigma / delta) ** 2
    n_normal = max(2, int(math.ceil(n)))
    # One t-correction pass: re-evaluate the multipliers with df from the
    # normal-theory answer. Converges immediately for anything above n = 3.
    for _ in range(4):
        df = max(1, n_normal - 1)
        t_a = stats.t.isf(alpha if one_sided else alpha / 2.0, df)
        t_b = stats.t.isf(beta, df)
        updated = max(2, int(math.ceil(((t_a + t_b) * sigma / delta) ** 2)))
        if updated == n_normal:
            break
        n_normal = updated
    return n_normal


def wald_asn(mu_true: float, mu0: float, mu1: float, sigma: float,
             alpha: float = 0.05, beta: float = 0.10) -> float:
    """Wald's expected sample number for a Gaussian SPRT at a given true mean.

    ``E[n] = E[Lambda_final] / E[lambda_per_observation]``, with the numerator
    approximated by the boundary values weighted by the probability of hitting
    each. Ignores overshoot and truncation, so it is a lower bound on what the
    real procedure does - which is exactly why the Monte Carlo result is the one
    that gets reported.
    """
    A = math.log((1.0 - beta) / alpha)
    B = math.log(beta / (1.0 - alpha))
    delta = mu1 - mu0
    if delta == 0 or sigma <= 0:
        return float("inf")
    # Mean log-likelihood ratio contributed by one observation.
    per_obs = delta / sigma ** 2 * (mu_true - 0.5 * (mu0 + mu1))
    # Probability of ending at the reject boundary, via the standard
    # exponential-martingale argument.
    if abs(per_obs) < 1e-12:
        return float(-A * B / (delta / sigma) ** 2)
    h = 2.0 * (mu_true - 0.5 * (mu0 + mu1)) / delta   # Wald's h exponent
    if abs(h) < 1e-9:
        p_reject = -B / (A - B)
    else:
        try:
            p_reject = (1.0 - math.exp(-h * B)) / (math.exp(-h * A) - math.exp(-h * B))
        except OverflowError:
            p_reject = 1.0 if per_obs > 0 else 0.0
    p_reject = float(np.clip(p_reject, 0.0, 1.0))
    return float((p_reject * A + (1.0 - p_reject) * B) / per_obs)


@dataclass
class OperatingCharacteristic:
    """Monte Carlo behaviour of a decision procedure over a range of true means."""

    mu_values: np.ndarray
    p_accept: np.ndarray
    mean_n: np.ndarray
    p95_n: np.ndarray
    max_n: np.ndarray
    truncated_fraction: np.ndarray
    label: str = ""
    n_trials: int = 0

    def p_accept_at(self, mu: float) -> float:
        return float(np.interp(mu, self.mu_values, self.p_accept))

    def mean_n_at(self, mu: float) -> float:
        return float(np.interp(mu, self.mu_values, self.mean_n))

    def realised_alpha(self, mu0: float) -> float:
        """P(reject) when the build is genuinely good - the true false-reject rate."""
        return 1.0 - self.p_accept_at(mu0)

    def realised_beta(self, mu1: float) -> float:
        """P(accept) when the build is genuinely bad - the true escape rate."""
        return self.p_accept_at(mu1)

    def to_dict(self) -> Dict[str, object]:
        return {"label": self.label, "n_trials": self.n_trials,
                "mu": self.mu_values.tolist(), "p_accept": self.p_accept.tolist(),
                "mean_n": self.mean_n.tolist(), "p95_n": self.p95_n.tolist(),
                "max_n": self.max_n.tolist(),
                "truncated_fraction": self.truncated_fraction.tolist()}


#: ``sampler(rng, mu, n)`` draws one trial's worth of observations.
Sampler = Callable[[np.random.Generator, float, int], np.ndarray]


def operating_characteristic(make_test: Callable[[], SPRT],
                             mu_values: Sequence[float], sigma: float,
                             n_trials: int = 2000, seed: int = 20260921,
                             sampler: Optional[Sampler] = None,
                             label: str = "") -> OperatingCharacteristic:
    """Simulate the whole sequential procedure at each true mean.

    ``make_test`` is a factory so that every trial gets a fresh test object.
    ``sampler(rng, mu, n)`` generates one trial's worth of observations; the
    default is normal with standard deviation ``sigma``. Supplying an empirical
    sampler - bootstrap resampling of real runs - is how
    ``experiments/sprt_vs_fixed.py`` avoids assuming normality at all.
    """
    rng = np.random.default_rng(seed)
    mu_values = np.asarray(list(mu_values), dtype=float)
    probe = make_test()
    n_max = probe.n_max

    if sampler is None:
        def sampler(gen, mu, n):  # noqa: E306
            return gen.normal(mu, sigma, n)

    p_accept = np.zeros(len(mu_values))
    mean_n = np.zeros(len(mu_values))
    p95_n = np.zeros(len(mu_values))
    max_n = np.zeros(len(mu_values))
    trunc = np.zeros(len(mu_values))

    for i, mu in enumerate(mu_values):
        accepts = 0
        truncations = 0
        counts = np.empty(n_trials, dtype=int)
        for trial in range(n_trials):
            # Draw the whole (bounded) sample up front: far faster than drawing
            # one observation at a time, and identical in distribution because
            # the test never looks beyond n_max.
            data = sampler(rng, float(mu), n_max)
            result = make_test().run(data)
            counts[trial] = result.n
            if result.accepted:
                accepts += 1
            if result.truncated:
                truncations += 1
        p_accept[i] = accepts / n_trials
        mean_n[i] = float(counts.mean())
        p95_n[i] = float(np.percentile(counts, 95))
        max_n[i] = float(counts.max())
        trunc[i] = truncations / n_trials

    return OperatingCharacteristic(mu_values, p_accept, mean_n, p95_n, max_n, trunc,
                                   label=label or probe.name, n_trials=n_trials)


def average_sample_number(make_test: Callable[[], SPRT], mu: float, sigma: float,
                          n_trials: int = 2000, seed: int = 7,
                          sampler: Optional[Callable] = None) -> Tuple[float, float]:
    """``(mean, sd)`` of the stopping time at one true mean."""
    rng = np.random.default_rng(seed + 1)
    if sampler is None:
        def sampler(gen, m, n):  # noqa: E306
            return gen.normal(m, sigma, n)
    probe = make_test()
    counts = np.array([make_test().run(sampler(rng, mu, probe.n_max)).n
                       for _ in range(n_trials)], dtype=float)
    return float(counts.mean()), float(counts.std(ddof=1))


@dataclass
class ComparisonResult:
    """Sequential vs fixed-sample, at matched error rates."""

    fixed_n: int
    mu0: float
    mu1: float
    sigma: float
    alpha: float
    beta: float
    oc: OperatingCharacteristic
    asn_at_mu0: float
    asn_at_mu1: float
    asn_worst: float
    mu_worst: float
    realised_alpha: float
    realised_beta: float
    wald_asn_mu0: float = float("nan")
    wald_asn_mu1: float = float("nan")

    @property
    def saving_at_mu0(self) -> float:
        """Fraction of runs saved when the build is good - the common case."""
        return 1.0 - self.asn_at_mu0 / self.fixed_n if self.fixed_n else float("nan")

    @property
    def saving_at_mu1(self) -> float:
        return 1.0 - self.asn_at_mu1 / self.fixed_n if self.fixed_n else float("nan")

    def summary(self) -> str:
        return (
            f"fixed-n test needs {self.fixed_n} runs "
            f"(alpha={self.alpha:g}, beta={self.beta:g}, "
            f"mu0={self.mu0:g}, mu1={self.mu1:g}, sigma={self.sigma:.4g}).\n"
            f"SPRT averages {self.asn_at_mu0:.1f} runs on a good build "
            f"({100 * self.saving_at_mu0:.0f}% fewer) and "
            f"{self.asn_at_mu1:.1f} on a bad one "
            f"({100 * self.saving_at_mu1:.0f}% fewer);\n"
            f"worst case {self.asn_worst:.1f} runs at mu={self.mu_worst:.4g}.\n"
            f"Realised error rates: alpha={self.realised_alpha:.3f}, "
            f"beta={self.realised_beta:.3f}."
        )

    def to_dict(self) -> Dict[str, object]:
        return {"fixed_n": self.fixed_n, "mu0": self.mu0, "mu1": self.mu1,
                "sigma": self.sigma, "alpha": self.alpha, "beta": self.beta,
                "asn_at_mu0": self.asn_at_mu0, "asn_at_mu1": self.asn_at_mu1,
                "asn_worst": self.asn_worst, "mu_worst": self.mu_worst,
                "saving_at_mu0": self.saving_at_mu0,
                "saving_at_mu1": self.saving_at_mu1,
                "realised_alpha": self.realised_alpha,
                "realised_beta": self.realised_beta,
                "wald_asn_mu0": self.wald_asn_mu0, "wald_asn_mu1": self.wald_asn_mu1,
                "oc": self.oc.to_dict()}


def compare_sprt_to_fixed(mu0: float, mu1: float, sigma: float,
                          alpha: float = 0.05, beta: float = 0.10,
                          n_min: int = 3, n_max: int = 40,
                          n_trials: int = 2000, n_grid: int = 21,
                          seed: int = 20260921,
                          sampler: Optional[Callable] = None,
                          test_kind: str = "gaussian") -> ComparisonResult:
    """Head-to-head: how many runs each approach needs for the same guarantees.

    The grid of true means is extended a little past both hypotheses so that the
    worst-case run count - which occurs inside the indifference zone, where the
    data are least informative - actually appears in the result. Reporting only
    the best case would be the statistical equivalent of quoting a benchmark
    without its tail latency.
    """
    from .sprt import GaussianSPRT, SequentialTTest

    fixed_n = fixed_n_for_mean_test(mu0, mu1, sigma, alpha, beta, one_sided=True)

    if test_kind == "gaussian":
        def make_test():
            return GaussianSPRT(mu0, mu1, sigma, alpha, beta, n_min, n_max)
    elif test_kind in ("t", "sequential-t"):
        def make_test():
            return SequentialTTest.from_limits(mu0, mu1, sigma, alpha, beta, n_min, n_max)
    else:
        raise ValueError(f"unknown test_kind {test_kind!r}")

    span = mu1 - mu0
    lo, hi = mu0 - 0.6 * span, mu1 + 0.6 * span
    grid = np.linspace(lo, hi, int(n_grid))
    # Make sure the two hypothesis points are exactly on the grid.
    grid = np.unique(np.concatenate([grid, [mu0, mu1]]))

    oc = operating_characteristic(make_test, grid, sigma, n_trials, seed, sampler,
                                  label=f"{test_kind}-sprt")
    worst_idx = int(np.argmax(oc.mean_n))

    return ComparisonResult(
        fixed_n=fixed_n, mu0=mu0, mu1=mu1, sigma=sigma, alpha=alpha, beta=beta,
        oc=oc,
        asn_at_mu0=oc.mean_n_at(mu0), asn_at_mu1=oc.mean_n_at(mu1),
        asn_worst=float(oc.mean_n[worst_idx]), mu_worst=float(oc.mu_values[worst_idx]),
        realised_alpha=oc.realised_alpha(mu0), realised_beta=oc.realised_beta(mu1),
        wald_asn_mu0=wald_asn(mu0, mu0, mu1, sigma, alpha, beta),
        wald_asn_mu1=wald_asn(mu1, mu0, mu1, sigma, alpha, beta),
    )


def smallest_detectable_effect(sigma: float, n: int, alpha: float = 0.05,
                               beta: float = 0.10, one_sided: bool = True) -> float:
    """Effect size a fixed-sample test of ``n`` runs can detect with power ``1-beta``.

    The inverse of :func:`fixed_n_for_mean_test`, and the number that answers
    "what is the smallest regression this suite would have caught?" - the
    sensitivity figure the evaluation calls for.
    """
    if n < 2 or sigma <= 0:
        return float("inf")
    df = n - 1
    t_a = stats.t.isf(alpha if one_sided else alpha / 2.0, df)
    t_b = stats.t.isf(beta, df)
    return float((t_a + t_b) * sigma / math.sqrt(n))


def power_at_effect(effect: float, sigma: float, n: int, alpha: float = 0.05,
                    one_sided: bool = True) -> float:
    """Power of a fixed-sample t-test of ``n`` runs against a given effect size.

    Uses the noncentral t distribution rather than the normal approximation,
    which matters at the sample sizes this project works with.
    """
    if n < 2 or sigma <= 0:
        return float("nan")
    df = n - 1
    ncp = effect / sigma * math.sqrt(n)
    crit = stats.t.isf(alpha if one_sided else alpha / 2.0, df)
    return float(stats.nct.sf(crit, df, ncp))
