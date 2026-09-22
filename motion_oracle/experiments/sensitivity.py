"""Study 2 - what is the smallest regression this suite can detect?

Sensitivity is the property that decides whether a test suite is worth running.
A gate that only catches a 10 % wheel-radius error will pass every regression
anyone is likely to introduce by accident.

Method
------
For each magnitude of an injected fault, execute a batch of real runs and record
the metric distribution. Then, for each candidate metric, estimate the
probability that the acceptance procedure would *reject* a build with that
fault, by Monte Carlo over bootstrap resamples of the measured runs. Finally,
interpolate the fault magnitude at which detection probability reaches the
target power.

Two things this deliberately does not do:

*   It does not assume the metric is normally distributed. Resampling the
    measured runs keeps whatever shape they have, which matters because an RMS
    error is bounded below and right-skewed.
*   It does not report sensitivity for one metric and call it the suite's
    sensitivity. Each metric is scored separately and the best one wins, because
    the suite detects a fault if *any* gate fires - and which gate fires is
    itself a useful diagnostic. A wheel-radius error should be caught by the
    odometry-versus-oracle distance metric, and if it is instead caught only by
    a general trajectory-error metric, the suite is working by luck.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import AcceptanceConfig, Config, MetricLimit
from ..maneuvers.library import get_maneuver
from ..metrics.trajectory import METRIC_UNITS
from ..stats.acceptance import make_metric_test
from .common import RunBatch, pooled_sd, run_batch

#: The regressions the study can sweep, with the units they are reported in.
FAULT_SWEEPS: Dict[str, Dict[str, object]] = {
    "wheel_radius": {
        "parameter": "wheel_radius_scale",
        "label": "wheel radius error",
        "unit": "%",
        "to_value": lambda pct: 1.0 + pct / 100.0,
        "magnitudes": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
        "description": "the classic kinematic-calibration regression: the "
                       "firmware's wheel radius no longer matches the wheels",
    },
    "wheel_imbalance": {
        "parameter": "wheel_radius_imbalance",
        "label": "left/right wheel mismatch",
        "unit": "%",
        "to_value": lambda pct: pct / 100.0,
        "magnitudes": (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0),
        "description": "one wheel slightly larger than the other, which makes "
                       "a nominally straight line curve",
    },
    "track_width": {
        "parameter": "track_width_scale",
        "label": "track width error",
        "unit": "%",
        "to_value": lambda pct: 1.0 + pct / 100.0,
        "magnitudes": (0.0, 0.5, 1.0, 2.0, 3.0, 4.0),
        "description": "the firmware's assumed wheel separation is wrong, so "
                       "every commanded rotation is scaled",
    },
    "pid_gain": {
        "parameter": "ki_scale",
        "label": "integral gain detuning",
        "unit": "x nominal",
        "to_value": lambda scale: scale,
        "magnitudes": (1.0, 0.9, 0.8, 0.7, 0.5, 0.3),
        "description": "the velocity loop is detuned, so the robot no longer "
                       "settles or stops the way it was tuned to",
    },
    "command_latency": {
        "parameter": "command_latency_s",
        "label": "added command latency",
        "unit": "ms",
        "to_value": lambda ms: ms / 1000.0,
        "magnitudes": (0.0, 10.0, 20.0, 40.0, 60.0, 100.0),
        "description": "a scheduling or transport regression that delays every "
                       "velocity command",
    },
}


@dataclass
class MetricSensitivity:
    """Detection performance of one metric against one swept fault."""

    metric: str
    unit: str
    magnitudes: List[float] = field(default_factory=list)
    detection: List[float] = field(default_factory=list)
    means: List[float] = field(default_factory=list)
    sds: List[float] = field(default_factory=list)
    smallest_detectable: float = float("nan")
    target_power: float = 0.90
    false_reject_rate: float = float("nan")

    def summary(self, fault_unit: str = "") -> str:
        sd = (f"{self.smallest_detectable:.3g}{fault_unit}"
              if math.isfinite(self.smallest_detectable) else "not detected in range")
        return (f"{self.metric:<32} smallest detectable at "
                f"{100 * self.target_power:.0f}% power: {sd}"
                f"   (false-reject rate {self.false_reject_rate:.3f})")

    def to_dict(self) -> Dict[str, object]:
        return {"metric": self.metric, "unit": self.unit,
                "magnitudes": self.magnitudes, "detection": self.detection,
                "means": self.means, "sds": self.sds,
                "smallest_detectable": self.smallest_detectable,
                "target_power": self.target_power,
                "false_reject_rate": self.false_reject_rate}


@dataclass
class SensitivityReport:
    """Everything the sensitivity study produced."""

    fault: str
    fault_label: str
    fault_unit: str
    maneuver: str
    runs_per_point: int
    metrics: List[MetricSensitivity] = field(default_factory=list)
    batches: List[Dict[str, object]] = field(default_factory=list)
    target_power: float = 0.90
    notes: List[str] = field(default_factory=list)

    @property
    def best(self) -> Optional[MetricSensitivity]:
        """The metric that detects the smallest regression."""
        usable = [m for m in self.metrics if math.isfinite(m.smallest_detectable)]
        if not usable:
            return None
        return min(usable, key=lambda m: abs(m.smallest_detectable))

    def summary(self) -> str:
        lines = [f"Sensitivity to {self.fault_label} on {self.maneuver}",
                 "=" * 72,
                 f"{self.runs_per_point} runs per magnitude, "
                 f"target power {100 * self.target_power:.0f}%", ""]
        for m in sorted(self.metrics,
                        key=lambda m: (not math.isfinite(m.smallest_detectable),
                                       abs(m.smallest_detectable))):
            lines.append("  " + m.summary(self.fault_unit))
        best = self.best
        if best is not None:
            lines += ["", f"Most sensitive metric: {best.metric} - detects "
                          f"{abs(best.smallest_detectable):.3g}{self.fault_unit}"]
        lines += [""] + [f"note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        return {"fault": self.fault, "fault_label": self.fault_label,
                "fault_unit": self.fault_unit, "maneuver": self.maneuver,
                "runs_per_point": self.runs_per_point,
                "target_power": self.target_power, "notes": self.notes,
                "metrics": [m.to_dict() for m in self.metrics],
                "batches": self.batches}


def detection_probability(values: Sequence[float], limit: MetricLimit,
                          cfg: AcceptanceConfig, sigma: float,
                          n_trials: int = 600, seed: int = 99,
                          alpha: Optional[float] = None) -> float:
    """P(the acceptance procedure rejects) given a measured metric distribution.

    Monte Carlo over bootstrap resamples of the runs actually observed, so the
    answer carries the real distribution's shape, not a normal approximation
    of it.
    """
    a = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if a.size < 2 or not math.isfinite(sigma) or sigma <= 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    signed = -a if limit.direction == "lower" else a
    rejects = 0
    for _ in range(n_trials):
        draw = rng.choice(signed, size=cfg.n_max, replace=True)
        test = make_metric_test(limit, sigma, alpha or cfg.alpha, cfg.beta,
                                cfg.n_min, cfg.n_max)
        if test.run(draw).rejected:
            rejects += 1
    return rejects / n_trials


def _interpolate_threshold(magnitudes: Sequence[float], detection: Sequence[float],
                           target: float) -> float:
    """Smallest magnitude whose detection probability reaches ``target``.

    Linear interpolation between the bracketing points. Returns NaN if the
    sweep never reaches the target, which is the honest answer: the study did
    not establish a detection threshold inside the range it examined.
    """
    mags = np.asarray(magnitudes, dtype=float)
    det = np.asarray(detection, dtype=float)
    ok = np.isfinite(mags) & np.isfinite(det)
    mags, det = mags[ok], det[ok]
    if mags.size < 2:
        return float("nan")
    order = np.argsort(np.abs(mags))
    mags, det = mags[order], det[order]
    for i in range(1, len(mags)):
        if det[i] >= target:
            if det[i - 1] >= target:
                return float(mags[i - 1])
            span = det[i] - det[i - 1]
            if abs(span) < 1e-12:
                return float(mags[i])
            frac = (target - det[i - 1]) / span
            return float(mags[i - 1] + frac * (mags[i] - mags[i - 1]))
    return float("nan")


def run_sensitivity(config: Config, fault: str = "wheel_radius",
                    maneuver: str = "straight_1m", runs_per_point: int = 8,
                    magnitudes: Optional[Sequence[float]] = None,
                    metrics: Optional[Sequence[str]] = None,
                    target_power: float = 0.90, n_trials: int = 600,
                    seed: int = 1234, log=None) -> SensitivityReport:
    """Sweep a fault and find the smallest magnitude the suite reliably catches."""
    log = log or (lambda msg: None)
    if fault not in FAULT_SWEEPS:
        raise ValueError(f"unknown fault {fault!r}; known: {sorted(FAULT_SWEEPS)}")
    spec = FAULT_SWEEPS[fault]
    mags = list(magnitudes if magnitudes is not None else spec["magnitudes"])
    man = get_maneuver(maneuver)

    # Score the metrics this maneuver is actually gated on, not the global
    # fallback set - otherwise the study reports the sensitivity of gates that
    # the release never applies to this maneuver.
    gated = list(metrics or config.acceptance.limits_for(man.name).keys())
    report = SensitivityReport(
        fault=fault, fault_label=str(spec["label"]), fault_unit=str(spec["unit"]),
        maneuver=man.name, runs_per_point=runs_per_point, target_power=target_power)
    report.notes.append(str(spec["description"]))
    report.notes.append(
        f"detection probability is estimated by bootstrap resampling the "
        f"{runs_per_point} measured runs at each magnitude and applying the full "
        f"sequential acceptance procedure {n_trials} times")

    # ---- execute the real runs at each magnitude ------------------------
    batches: List[Tuple[float, RunBatch]] = []
    for i, magnitude in enumerate(mags):
        value = spec["to_value"](magnitude)
        cfg = config.with_fault(**{str(spec["parameter"]): value})
        label = f"{fault}={magnitude:g}{spec['unit']}"
        log(f"  [{i + 1}/{len(mags)}] {label}: {runs_per_point} runs")
        batch = run_batch(cfg, man, runs_per_point, label=label,
                          seed0=seed + 1000 * i, metrics=gated)
        batches.append((magnitude, batch))
        report.batches.append({"magnitude": magnitude, **batch.to_dict()})

    # ---- score each metric ----------------------------------------------
    baseline = batches[0][1] if batches else None
    limits = config.acceptance.limits_for(man.name)
    for metric in gated:
        limit = limits.get(metric) or config.acceptance.limits.get(metric)
        if limit is None:
            continue
        # One pooled sigma across the whole sweep, matching how a real gate is
        # configured: the test is designed once and then applied to every build.
        sigma = pooled_sd(*[b.series(metric) for _, b in batches])
        if not math.isfinite(sigma) or sigma <= 0:
            continue

        sens = MetricSensitivity(metric=metric, unit=METRIC_UNITS.get(metric, ""),
                                 target_power=target_power)
        for magnitude, batch in batches:
            values = batch.series(metric)
            sens.magnitudes.append(float(magnitude))
            sens.means.append(batch.mean(metric))
            sens.sds.append(batch.sd(metric))
            sens.detection.append(detection_probability(
                values, limit, config.acceptance, sigma, n_trials=n_trials,
                seed=seed + int(abs(magnitude) * 1000)))
        sens.smallest_detectable = _interpolate_threshold(
            sens.magnitudes, sens.detection, target_power)
        # Detection probability at zero fault is the false-reject rate: a metric
        # that "detects" a golden build is not sensitive, it is broken.
        if baseline is not None and sens.detection:
            sens.false_reject_rate = float(sens.detection[0])
        report.metrics.append(sens)

    return report
