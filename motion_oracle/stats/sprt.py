"""Wald's sequential probability ratio test, for accepting or rejecting a build.

The idea
--------
A fixed-sample test fixes ``n`` in advance and looks once. A sequential test
looks after every run and stops as soon as the evidence is conclusive. After
``n`` runs it holds the accumulated log-likelihood ratio

.. math:: \\Lambda_n = \\sum_i \\log \\frac{f_1(x_i)}{f_0(x_i)}

and compares it with two boundaries derived from the error rates alone:

.. math:: A = \\log\\frac{1-\\beta}{\\alpha}, \\qquad B = \\log\\frac{\\beta}{1-\\alpha}

Cross ``A`` and reject; cross ``B`` and accept; otherwise run again. Wald's
result is that this controls the two error rates at (very nearly) their nominal
values *whatever* the stopping time turns out to be - and that for the same
error rates it needs substantially fewer observations on average than any
fixed-sample test. When each observation is a physical robot run that takes a
minute to set up and execute, that saving is the difference between a test
suite that gets run every release and one that does not.

The indifference zone
---------------------
An SPRT discriminates two *simple* hypotheses, so a specification of the form
"mean error at or below 3 cm" has to become a pair: good at ``mu0``, bad at
``mu1``. The gap between them is the indifference zone, and it is not a fudge -
it is the honest statement that nobody can distinguish 2.99 cm from 3.01 cm in
finite time, and that inside the band either verdict is acceptable. Shrinking it
towards zero sends the expected sample size to infinity.

Three variants are provided:

:class:`GaussianSPRT`     metric mean with a known (pilot-estimated) sigma.
:class:`SequentialTTest`  the invariant sequential t-test: exact error control
                          with sigma unknown, at the cost of stating the effect
                          in units of sigma.
:class:`BernoulliSPRT`    per-run pass/fail, when the metric is a yes/no.

Truncation
----------
An untruncated SPRT terminates with probability one but has no upper bound on
the run count, which is unacceptable for a release gate. All tests here truncate
at ``n_max`` and decide on the sign of the accumulated statistic. Truncation
perturbs the error rates, so :mod:`motion_oracle.stats.power` *measures* the
realised alpha and beta by Monte Carlo rather than quoting the nominal ones.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


class SprtDecision(str, Enum):
    """The three states a sequential test can be in."""

    ACCEPT = "accept"       # H0: the build meets the specification
    REJECT = "reject"       # H1: the build does not
    CONTINUE = "continue"   # not yet conclusive - run again

    @property
    def is_final(self) -> bool:
        return self is not SprtDecision.CONTINUE


@dataclass(frozen=True)
class SprtBoundaries:
    """Wald's log-likelihood-ratio boundaries from the two error rates."""

    alpha: float
    beta: float

    def __post_init__(self):
        if not (0.0 < self.alpha < 1.0) or not (0.0 < self.beta < 1.0):
            raise ValueError("alpha and beta must be strictly between 0 and 1")
        if self.alpha + self.beta >= 1.0:
            raise ValueError("alpha + beta must be below 1 for the boundaries to bracket 0")

    @property
    def upper(self) -> float:
        """Reject above this: ``log((1 - beta) / alpha)``."""
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    def lower(self) -> float:
        """Accept below this: ``log(beta / (1 - alpha))``."""
        return math.log(self.beta / (1.0 - self.alpha))

    def classify(self, llr: float) -> SprtDecision:
        if llr >= self.upper:
            return SprtDecision.REJECT
        if llr <= self.lower:
            return SprtDecision.ACCEPT
        return SprtDecision.CONTINUE

    def to_dict(self) -> Dict[str, float]:
        return {"alpha": self.alpha, "beta": self.beta,
                "upper": self.upper, "lower": self.lower}


@dataclass
class SprtResult:
    """The state and history of a sequential test."""

    decision: SprtDecision
    n: int
    llr: float
    boundaries: SprtBoundaries
    llr_path: List[float] = field(default_factory=list)
    observations: List[float] = field(default_factory=list)
    truncated: bool = False
    test: str = ""
    detail: Dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.decision is SprtDecision.ACCEPT

    @property
    def rejected(self) -> bool:
        return self.decision is SprtDecision.REJECT

    def summary(self) -> str:
        tail = " (truncated)" if self.truncated else ""
        return (f"{self.test}: {self.decision.value.upper()} after {self.n} runs, "
                f"llr={self.llr:+.3f} vs [{self.boundaries.lower:+.3f}, "
                f"{self.boundaries.upper:+.3f}]{tail}")

    def to_dict(self) -> Dict[str, object]:
        return {"decision": self.decision.value, "n": self.n, "llr": self.llr,
                "truncated": self.truncated, "test": self.test,
                "boundaries": self.boundaries.to_dict(),
                "llr_path": [float(v) for v in self.llr_path],
                "observations": [float(v) for v in self.observations],
                "detail": dict(self.detail)}


class SPRT(abc.ABC):
    """Base class: accumulate observations, expose a decision after each one."""

    def __init__(self, alpha: float = 0.05, beta: float = 0.10,
                 n_min: int = 3, n_max: int = 40):
        if n_min < 1:
            raise ValueError("n_min must be at least 1")
        if n_max < n_min:
            raise ValueError("n_max must be at least n_min")
        self.boundaries = SprtBoundaries(alpha, beta)
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.observations: List[float] = []
        self.llr_path: List[float] = []
        self._decision = SprtDecision.CONTINUE
        self._truncated = False

    # ------------------------------------------------------------ subclass

    @abc.abstractmethod
    def _log_likelihood_ratio(self) -> float:
        """Accumulated ``log f1/f0`` over all observations so far."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...

    def _detail(self) -> Dict[str, float]:
        return {}

    # --------------------------------------------------------------- state

    @property
    def n(self) -> int:
        return len(self.observations)

    @property
    def llr(self) -> float:
        return self.llr_path[-1] if self.llr_path else 0.0

    @property
    def decision(self) -> SprtDecision:
        return self._decision

    def reset(self) -> None:
        self.observations.clear()
        self.llr_path.clear()
        self._decision = SprtDecision.CONTINUE
        self._truncated = False

    # --------------------------------------------------------------- drive

    def update(self, value: float) -> SprtDecision:
        """Add one observation and return the decision after it."""
        if not math.isfinite(value):
            raise ValueError("cannot add a non-finite observation to a sequential test")
        self.observations.append(float(value))
        llr = self._log_likelihood_ratio()
        if not math.isfinite(llr):
            # A degenerate sample (zero variance, say) must not be allowed to
            # produce an infinite statistic and an instant verdict.
            llr = self.llr_path[-1] if self.llr_path else 0.0
        self.llr_path.append(float(llr))

        if self.n < self.n_min:
            # A minimum run count guards against an unlucky first run ending the
            # test before the rig has demonstrated it is even working.
            self._decision = SprtDecision.CONTINUE
        else:
            self._decision = self.boundaries.classify(llr)
            if self._decision is SprtDecision.CONTINUE and self.n >= self.n_max:
                self._decision = self._truncate(llr)
                self._truncated = True
        return self._decision

    def _truncate(self, llr: float) -> SprtDecision:
        """Forced decision at ``n_max``.

        The likelihood rule - accept if the evidence leans towards H0 - is used
        rather than "accept if we never rejected", because the latter turns the
        run-count cap into a silent bias towards passing the build. Where a
        release process would rather fail an inconclusive build than ship it,
        ``truncation_rule: conservative`` in the acceptance config flips this.
        """
        return SprtDecision.ACCEPT if llr < 0.0 else SprtDecision.REJECT

    def run(self, values: Sequence[float]) -> SprtResult:
        """Feed a whole sample in order and stop at the first final decision."""
        self.reset()
        for value in values:
            if self.update(value).is_final:
                break
        return self.result()

    def result(self) -> SprtResult:
        return SprtResult(
            decision=self._decision, n=self.n, llr=self.llr,
            boundaries=self.boundaries, llr_path=list(self.llr_path),
            observations=list(self.observations), truncated=self._truncated,
            test=self.name, detail=self._detail())


class ConservativeTruncationMixin:
    """Reject anything still undecided at ``n_max`` (ship-nothing-unproven)."""

    def _truncate(self, llr: float) -> SprtDecision:
        return SprtDecision.REJECT


class GaussianSPRT(SPRT):
    """SPRT on a normal mean with a known standard deviation.

    ``mu0`` is the mean under "acceptable", ``mu1`` under "not acceptable".
    ``sigma`` is normally the pooled run-to-run standard deviation measured
    during golden-build characterisation.

    The per-observation contribution has the classic closed form

    .. math:: \\frac{(\\mu_1-\\mu_0)}{\\sigma^2}\\left(x - \\frac{\\mu_0+\\mu_1}{2}\\right)

    so the test reduces to comparing the running sum against two straight lines -
    which is exactly how it is drawn in the report.
    """

    def __init__(self, mu0: float, mu1: float, sigma: float, alpha: float = 0.05,
                 beta: float = 0.10, n_min: int = 3, n_max: int = 40):
        super().__init__(alpha, beta, n_min, n_max)
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if math.isclose(mu0, mu1):
            raise ValueError("mu0 and mu1 must differ - an empty indifference zone "
                             "gives an unbounded expected sample size")
        self.mu0 = float(mu0)
        self.mu1 = float(mu1)
        self.sigma = float(sigma)

    @property
    def name(self) -> str:
        return f"gaussian-sprt(mu0={self.mu0:g}, mu1={self.mu1:g}, sigma={self.sigma:g})"

    def _log_likelihood_ratio(self) -> float:
        x = np.asarray(self.observations, dtype=float)
        delta = self.mu1 - self.mu0
        midpoint = 0.5 * (self.mu0 + self.mu1)
        return float(delta / self.sigma ** 2 * np.sum(x - midpoint))

    def _detail(self) -> Dict[str, float]:
        x = np.asarray(self.observations, dtype=float)
        return {"mu0": self.mu0, "mu1": self.mu1, "sigma": self.sigma,
                "mean": float(np.mean(x)) if x.size else float("nan")}

    def boundary_lines(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(runs, accept_sum, reject_sum)`` in units of the running total of x.

        Converting the log-likelihood boundaries back into the metric's own
        units is what makes an SPRT chart readable by someone who does not want
        to think in log-likelihood ratios.
        """
        runs = np.arange(1, int(n) + 1)
        delta = self.mu1 - self.mu0
        midpoint = 0.5 * (self.mu0 + self.mu1)
        scale = self.sigma ** 2 / delta
        return (runs,
                self.boundaries.lower * scale + midpoint * runs,
                self.boundaries.upper * scale + midpoint * runs)


class SequentialTTest(SPRT):
    """The invariant sequential t-test: exact error control with sigma unknown.

    Wald's normal SPRT needs sigma. Plugging in an estimate and carrying on is
    common, and it quietly breaks the error guarantees when the estimate is off.
    The invariant version (Rushton's sequential t-test) avoids this by working
    with the scale-invariant statistic :math:`t_n = \\sqrt{n}\\,\\bar{x}/s` and the
    ratio of noncentral to central t densities:

    .. math::
       \\Lambda_n = \\log \\frac{f_{n-1,\\ \\sqrt{n}\\delta_1}(t_n)}
                                {f_{n-1,\\ \\sqrt{n}\\delta_0}(t_n)}

    The cost is that the hypotheses are about the *standardised* effect
    :math:`\\delta = \\mu/\\sigma`, so the indifference zone has to be expressed
    in units of sigma. In practice a pilot sigma from golden-build
    characterisation converts the engineering limit into a delta once, and the
    test then holds its error rates whatever the true sigma turns out to be.

    Observations are supplied in the metric's own units and shifted by
    ``reference`` (normally ``mu0``) internally.
    """

    def __init__(self, delta0: float, delta1: float, reference: float = 0.0,
                 alpha: float = 0.05, beta: float = 0.10,
                 n_min: int = 3, n_max: int = 40):
        super().__init__(alpha, beta, max(n_min, 2), n_max)
        if math.isclose(delta0, delta1):
            raise ValueError("delta0 and delta1 must differ")
        self.delta0 = float(delta0)
        self.delta1 = float(delta1)
        self.reference = float(reference)

    @property
    def name(self) -> str:
        return (f"sequential-t(delta0={self.delta0:g}, delta1={self.delta1:g}, "
                f"ref={self.reference:g})")

    def _log_likelihood_ratio(self) -> float:
        x = np.asarray(self.observations, dtype=float) - self.reference
        n = len(x)
        if n < 2:
            return 0.0
        sd = float(np.std(x, ddof=1))
        if sd <= 1e-12:
            # Zero spread: fall back on the sign of the mean rather than
            # dividing by zero. Real metrics never do this; a stubbed one might.
            return 0.0
        t = math.sqrt(n) * float(np.mean(x)) / sd
        df = n - 1
        lp1 = float(stats.nct.logpdf(t, df, math.sqrt(n) * self.delta1))
        lp0 = float(stats.nct.logpdf(t, df, math.sqrt(n) * self.delta0))
        return lp1 - lp0

    def _detail(self) -> Dict[str, float]:
        x = np.asarray(self.observations, dtype=float) - self.reference
        if len(x) < 2:
            return {"delta0": self.delta0, "delta1": self.delta1}
        sd = float(np.std(x, ddof=1))
        return {"delta0": self.delta0, "delta1": self.delta1,
                "reference": self.reference,
                "mean": float(np.mean(x)) + self.reference,
                "sd": sd,
                "observed_delta": float(np.mean(x) / sd) if sd > 0 else float("nan")}

    @classmethod
    def from_limits(cls, mu0: float, mu1: float, sigma_pilot: float,
                    alpha: float = 0.05, beta: float = 0.10,
                    n_min: int = 3, n_max: int = 40) -> "SequentialTTest":
        """Build from engineering limits plus a pilot sigma.

        ``sigma_pilot`` converts the limits into standardised effects once, at
        design time. It does not have to be right for the error rates to hold -
        it only sets *where* on the effect axis the test is sharpest.
        """
        if sigma_pilot <= 0:
            raise ValueError("pilot sigma must be positive")
        return cls(delta0=0.0, delta1=(mu1 - mu0) / sigma_pilot, reference=mu0,
                   alpha=alpha, beta=beta, n_min=n_min, n_max=n_max)


class BernoulliSPRT(SPRT):
    """SPRT on a per-run pass/fail rate.

    The right test when the requirement is "no more than 5 % of runs may exceed
    the limit" rather than "the mean shall be below the limit". Observations are
    1 for a failing run and 0 for a passing one.

    It throws away the magnitude of each run's error, so it needs more runs than
    the Gaussian test for the same confidence - but it makes no distributional
    assumption at all, which is the right trade when a metric is visibly
    non-normal or when the specification really is about a rate.
    """

    def __init__(self, p0: float, p1: float, alpha: float = 0.05, beta: float = 0.10,
                 n_min: int = 3, n_max: int = 60):
        super().__init__(alpha, beta, n_min, n_max)
        if not (0.0 < p0 < 1.0) or not (0.0 < p1 < 1.0):
            raise ValueError("p0 and p1 must be strictly between 0 and 1")
        if math.isclose(p0, p1):
            raise ValueError("p0 and p1 must differ")
        self.p0 = float(p0)
        self.p1 = float(p1)

    @property
    def name(self) -> str:
        return f"bernoulli-sprt(p0={self.p0:g}, p1={self.p1:g})"

    def _log_likelihood_ratio(self) -> float:
        x = np.asarray(self.observations, dtype=float)
        failures = float(np.sum(x > 0.5))
        successes = float(len(x)) - failures
        return (failures * math.log(self.p1 / self.p0)
                + successes * math.log((1.0 - self.p1) / (1.0 - self.p0)))

    def _detail(self) -> Dict[str, float]:
        x = np.asarray(self.observations, dtype=float)
        return {"p0": self.p0, "p1": self.p1,
                "failures": float(np.sum(x > 0.5)),
                "observed_rate": float(np.mean(x > 0.5)) if x.size else float("nan")}


def make_sprt(kind: str, conservative: bool = False, **kwargs) -> SPRT:
    """Construct a test by name, optionally with conservative truncation."""
    classes = {"gaussian": GaussianSPRT, "t": SequentialTTest,
               "sequential-t": SequentialTTest, "bernoulli": BernoulliSPRT}
    key = str(kind).strip().lower()
    if key not in classes:
        raise ValueError(f"unknown SPRT kind {kind!r}; known: {sorted(classes)}")
    base = classes[key]
    if conservative:
        base = type(f"Conservative{base.__name__}", (ConservativeTruncationMixin, base), {})
    return base(**kwargs)
