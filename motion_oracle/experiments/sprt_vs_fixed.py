"""Study 3 - how many runs does a decision actually cost?

The claim a sequential design has to earn is: *fewer runs, same guarantees*.
This study measures both halves of that, against the naive alternative of
picking a run count in advance.

Three things are compared at matched alpha and beta:

**Fixed-n (textbook).** The classical sample size for a one-sided t-test that
separates the two hypotheses with power ``1 - beta``. This is the honest
baseline - it is what a careful engineer without a sequential design would do.

**Fixed-n (habit).** Whatever round number teams actually use - ten runs, or
thirty. Reported with its *realised* error rates, which is usually the
uncomfortable part: a habitual count is either wastefully large or silently
underpowered, and nobody checks which.

**SPRT.** Wald's test, truncated at ``n_max``, with its expected sample number
and realised error rates measured by simulating the whole procedure.

The distributions driving the simulation are bootstrap resamples of *real runs*
executed for this study, so nothing rests on an assumption of normality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import Config, MetricLimit
from ..maneuvers.library import get_maneuver
from ..metrics.trajectory import METRIC_UNITS
from ..stats.acceptance import make_metric_test
from ..stats.power import (ComparisonResult, fixed_n_for_mean_test,
                           operating_characteristic, wald_asn)
from .common import RunBatch, bootstrap_sampler, pooled_sd, run_batch


@dataclass
class HabitualBaseline:
    """What a fixed run count of ``n`` actually delivers."""

    n: int
    realised_alpha: float
    realised_beta: float
    power: float

    def summary(self) -> str:
        return (f"fixed {self.n:>2} runs: false-reject {self.realised_alpha:.3f}, "
                f"missed-regression {self.realised_beta:.3f} "
                f"(power {self.power:.3f})")


@dataclass
class SprtStudyReport:
    """Sequential versus fixed-sample, for one metric."""

    metric: str
    unit: str
    maneuver: str
    mu0: float
    mu1: float
    sigma: float
    alpha: float
    beta: float
    fixed_n_textbook: int = 0
    asn_good: float = float("nan")
    asn_bad: float = float("nan")
    asn_worst: float = float("nan")
    mu_worst: float = float("nan")
    realised_alpha: float = float("nan")
    realised_beta: float = float("nan")
    wald_asn_good: float = float("nan")
    wald_asn_bad: float = float("nan")
    habitual: List[HabitualBaseline] = field(default_factory=list)
    comparison: Optional[ComparisonResult] = None
    golden_summary: str = ""
    regressed_summary: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def saving_good(self) -> float:
        if not self.fixed_n_textbook:
            return float("nan")
        return 1.0 - self.asn_good / self.fixed_n_textbook

    @property
    def saving_bad(self) -> float:
        if not self.fixed_n_textbook:
            return float("nan")
        return 1.0 - self.asn_bad / self.fixed_n_textbook

    def summary(self) -> str:
        u = f" {self.unit}" if self.unit else ""
        lines = [
            f"Sequential vs fixed-sample testing - {self.metric} on {self.maneuver}",
            "=" * 76,
            f"hypotheses  : good mean <= {self.mu0:g}{u}, bad mean >= {self.mu1:g}{u}",
            f"run-to-run  : sigma = {self.sigma:.4g}{u} "
            f"(effect size {abs(self.mu1 - self.mu0) / self.sigma:.2f} sigma)",
            f"error rates : alpha = {self.alpha:g}, beta = {self.beta:g}",
            "",
            f"  {self.golden_summary}",
            f"  {self.regressed_summary}",
            "",
            "Runs needed per decision",
            "-" * 76,
            f"  fixed-n (textbook)     : {self.fixed_n_textbook} runs, every time",
            f"  SPRT, good build       : {self.asn_good:.1f} runs on average "
            f"({100 * self.saving_good:+.0f}% vs fixed)",
            f"  SPRT, regressed build  : {self.asn_bad:.1f} runs on average "
            f"({100 * self.saving_bad:+.0f}% vs fixed)",
            f"  SPRT, worst case       : {self.asn_worst:.1f} runs "
            f"(at a true mean of {self.mu_worst:.4g}{u}, inside the indifference zone)",
            "",
            f"  realised error rates   : alpha = {self.realised_alpha:.3f}, "
            f"beta = {self.realised_beta:.3f}",
        ]
        if self.habitual:
            lines += ["", "What a habitual fixed run count delivers", "-" * 76]
            lines += [f"  {h.summary()}" for h in self.habitual]
            adequate = [h for h in self.habitual
                        if h.realised_alpha <= self.alpha and h.power >= 1.0 - self.beta]
            if adequate:
                smallest = min(h.n for h in adequate)
                largest = max(h.n for h in self.habitual)
                saving = 1.0 - self.asn_good / largest if largest else float("nan")
                lines += [
                    "",
                    f"  {smallest} runs already meets the error rates here, so a "
                    f"habitual {largest}-run count spends",
                    f"  {largest - smallest} runs per release buying nothing. The "
                    f"sequential test reaches the same",
                    f"  decision in {self.asn_good:.1f} runs on average "
                    f"({100 * saving:.0f} % fewer than {largest}), without anyone",
                    "  having to know in advance which fixed count was the right one.",
                ]
        lines += ["", self._when_it_helps(), ""]
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)

    def _when_it_helps(self) -> str:
        """State plainly whether a sequential design was worth it on this gate.

        Reported rather than left for the reader to infer, because the answer
        depends entirely on the effect size and it is not always yes.
        """
        effect = (abs(self.mu1 - self.mu0) / self.sigma
                  if self.sigma > 0 else float("inf"))
        if effect >= 1.8:
            return (
                f"Verdict: at {effect:.1f} sigma this gate is easy, and a correctly "
                f"sized fixed-n\ntest needs only {self.fixed_n_textbook} runs - so "
                "the sequential design saves nothing against it.\nIts value here is "
                "against the run count a team would actually have picked,\nnot "
                "against the textbook one. Sequential testing pays when the effect "
                "is\nunder roughly 1.5 sigma; see docs/statistics.md.")
        return (
            f"Verdict: at {effect:.1f} sigma this gate is genuinely hard, which is "
            f"where a\nsequential design earns its keep - "
            f"{100 * self.saving_good:.0f} % fewer runs on a good build than the "
            f"{self.fixed_n_textbook}\na fixed-n test would need every time.")

    def to_dict(self) -> Dict[str, object]:
        return {
            "metric": self.metric, "unit": self.unit, "maneuver": self.maneuver,
            "mu0": self.mu0, "mu1": self.mu1, "sigma": self.sigma,
            "alpha": self.alpha, "beta": self.beta,
            "fixed_n_textbook": self.fixed_n_textbook,
            "asn_good": self.asn_good, "asn_bad": self.asn_bad,
            "asn_worst": self.asn_worst, "mu_worst": self.mu_worst,
            "saving_good": self.saving_good, "saving_bad": self.saving_bad,
            "realised_alpha": self.realised_alpha, "realised_beta": self.realised_beta,
            "wald_asn_good": self.wald_asn_good, "wald_asn_bad": self.wald_asn_bad,
            "habitual": [{"n": h.n, "alpha": h.realised_alpha,
                          "beta": h.realised_beta, "power": h.power}
                         for h in self.habitual],
            "comparison": self.comparison.to_dict() if self.comparison else None,
            "notes": self.notes,
        }


def _fixed_n_error_rates(good: Sequence[float], bad: Sequence[float],
                         limit: MetricLimit, n: int, alpha: float,
                         n_trials: int = 4000, seed: int = 31) -> HabitualBaseline:
    """Realised error rates of a fixed-``n`` one-sided t-test, by simulation.

    The test rejects when the one-sided upper confidence bound on the mean
    exceeds the limit - the same rule a human would apply by eye to a results
    table, made explicit.
    """
    from scipy import stats

    rng = np.random.default_rng(seed)
    g = np.asarray([v for v in good if math.isfinite(v)], dtype=float)
    b = np.asarray([v for v in bad if math.isfinite(v)], dtype=float)
    if g.size < 2 or b.size < 2 or n < 2:
        return HabitualBaseline(n, float("nan"), float("nan"), float("nan"))

    threshold = limit.limit
    t_crit = stats.t.isf(alpha, n - 1)

    def reject_rate(sample: np.ndarray) -> float:
        rejects = 0
        for _ in range(n_trials):
            draw = rng.choice(sample, size=n, replace=True)
            mean = float(draw.mean())
            sd = float(draw.std(ddof=1))
            se = sd / math.sqrt(n) if sd > 0 else 0.0
            if limit.direction == "upper":
                bound = mean + t_crit * se
                if bound > threshold:
                    rejects += 1
            else:
                bound = mean - t_crit * se
                if bound < threshold:
                    rejects += 1
        return rejects / n_trials

    a = reject_rate(g)
    power = reject_rate(b)
    return HabitualBaseline(n=n, realised_alpha=a, realised_beta=1.0 - power,
                            power=power)


def run_sprt_vs_fixed(config: Config, metric: str = "odometry_distance_error_pct",
                      maneuver: str = "straight_1m",
                      regression: Optional[Dict[str, float]] = None,
                      runs_per_condition: int = 12, n_trials: int = 2000,
                      habitual_counts: Sequence[int] = (5, 10, 20, 30),
                      seed: int = 2026, log=None,
                      golden_batch: Optional[RunBatch] = None,
                      regressed_batch: Optional[RunBatch] = None) -> SprtStudyReport:
    """Measure the run cost of a decision, sequentially and fixed-sample."""
    log = log or (lambda msg: None)
    man = get_maneuver(maneuver)
    # Prefer the limit this maneuver is actually gated on; fall back to the
    # global default so an ungated diagnostic metric can still be studied.
    gates = config.acceptance.limits_for(man.name)
    limit = gates.get(metric) or config.acceptance.limits.get(metric)
    if limit is None:
        known = sorted(set(gates) | set(config.acceptance.limits))
        raise ValueError(f"{metric!r} has no acceptance limit for {man.name}; "
                         f"known: {known}")
    regression = regression or {"wheel_radius_scale": 1.03}

    # ---- measure the two conditions --------------------------------------
    if golden_batch is None:
        log(f"golden build: {runs_per_condition} runs of {man.name}")
        golden_batch = run_batch(config, man, runs_per_condition, label="golden",
                                 seed0=seed, metrics=(metric,))
    if regressed_batch is None:
        fault_text = ", ".join(f"{k}={v:g}" for k, v in regression.items())
        log(f"regressed build ({fault_text}): {runs_per_condition} runs")
        regressed_batch = run_batch(config.with_fault(**regression), man,
                                    runs_per_condition, label="regressed",
                                    seed0=seed + 500, metrics=(metric,))

    good = golden_batch.series(metric)
    bad = regressed_batch.series(metric)
    if good.size < 2 or bad.size < 2:
        raise RuntimeError(f"not enough valid runs to study {metric!r} "
                           f"(golden {good.size}, regressed {bad.size})")

    sigma = pooled_sd(good, bad)
    unit = METRIC_UNITS.get(metric, limit.unit)
    mu0, mu1 = limit.h0_mean, limit.h1_mean

    report = SprtStudyReport(
        metric=metric, unit=unit, maneuver=man.name, mu0=mu0, mu1=mu1, sigma=sigma,
        alpha=config.acceptance.alpha, beta=config.acceptance.beta,
        golden_summary=golden_batch.summary(metric, unit),
        regressed_summary=regressed_batch.summary(metric, unit),
    )
    report.notes.append(
        "the Monte Carlo draws bootstrap resamples of the measured runs, so no "
        "normality assumption is made anywhere in this comparison")
    report.notes.append(
        f"sigma is pooled across the golden and regressed conditions "
        f"({good.size} + {bad.size} runs); using the golden spread alone would "
        "understate the variability a real gate has to cope with")

    # ---- textbook fixed-n --------------------------------------------------
    report.fixed_n_textbook = fixed_n_for_mean_test(mu0, mu1, sigma,
                                                    config.acceptance.alpha,
                                                    config.acceptance.beta,
                                                    one_sided=True)

    # ---- the SPRT, simulated end to end ------------------------------------
    log("simulating the sequential procedure")
    cfg_acc = config.acceptance
    sampler = bootstrap_sampler(np.concatenate([good - good.mean(),
                                                bad - bad.mean()]))

    def make_test():
        return make_metric_test(limit, sigma, cfg_acc.alpha, cfg_acc.beta,
                                cfg_acc.n_min, cfg_acc.n_max)

    span = mu1 - mu0
    grid = np.unique(np.concatenate([
        np.linspace(mu0 - 0.6 * span, mu1 + 0.6 * span, 13), [mu0, mu1]]))
    oc = operating_characteristic(make_test, grid, sigma, n_trials=n_trials,
                                  seed=seed, sampler=sampler,
                                  label=f"sprt-{metric}")
    worst = int(np.argmax(oc.mean_n))
    report.asn_good = oc.mean_n_at(mu0)
    report.asn_bad = oc.mean_n_at(mu1)
    report.asn_worst = float(oc.mean_n[worst])
    report.mu_worst = float(oc.mu_values[worst])
    report.realised_alpha = oc.realised_alpha(mu0)
    report.realised_beta = oc.realised_beta(mu1)
    report.wald_asn_good = wald_asn(mu0, mu0, mu1, sigma,
                                    cfg_acc.alpha, cfg_acc.beta)
    report.wald_asn_bad = wald_asn(mu1, mu0, mu1, sigma,
                                   cfg_acc.alpha, cfg_acc.beta)
    report.comparison = ComparisonResult(
        fixed_n=report.fixed_n_textbook, mu0=mu0, mu1=mu1, sigma=sigma,
        alpha=cfg_acc.alpha, beta=cfg_acc.beta, oc=oc,
        asn_at_mu0=report.asn_good, asn_at_mu1=report.asn_bad,
        asn_worst=report.asn_worst, mu_worst=report.mu_worst,
        realised_alpha=report.realised_alpha, realised_beta=report.realised_beta,
        wald_asn_mu0=report.wald_asn_good, wald_asn_mu1=report.wald_asn_bad)

    if report.realised_alpha > cfg_acc.alpha * 1.25:
        report.notes.append(
            f"realised alpha ({report.realised_alpha:.3f}) exceeds the nominal "
            f"{cfg_acc.alpha:g}: truncation at n_max={cfg_acc.n_max} is forcing "
            "decisions before the evidence is conclusive. Raise n_max, or widen "
            "the indifference zone.")

    # ---- what a habitual fixed count really delivers ------------------------
    log("scoring habitual fixed run counts")
    for n in habitual_counts:
        report.habitual.append(
            _fixed_n_error_rates(good, bad, limit, int(n), cfg_acc.alpha,
                                 n_trials=min(n_trials, 4000), seed=seed + n))
    return report
