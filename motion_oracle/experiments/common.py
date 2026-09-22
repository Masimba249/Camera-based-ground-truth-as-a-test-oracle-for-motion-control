"""Shared plumbing for the evaluation studies.

The studies all need the same thing: execute N runs of a maneuver under some
configuration and collect the resulting metric values. Doing it in one place
keeps the studies about their own question rather than about wiring.

A note on how the studies get their statistics
----------------------------------------------
The sensitivity and sequential-test studies need thousands of *decisions*, and a
decision needs several runs. Executing a hundred thousand physical (or rendered)
runs is neither necessary nor sensible: what the decision procedure consumes is
draws from the run-to-run distribution of a metric. So the studies execute a
modest number of real runs per condition - enough to characterise that
distribution - and then Monte Carlo the *decision procedure* over bootstrap
resamples of those real runs.

This matters for honesty as well as speed. Bootstrap resampling of measured runs
assumes no distributional form at all, whereas a parametric normal model would
quietly smooth over the skew that metrics like an RMS error actually have.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..config import Config
from ..maneuvers.library import get_maneuver
from ..robot import make_backend
from ..runner.session import TestRunner
from ..vision.ground_plane import GroundPlane
from ..vision.oracle import OverheadOracle


@dataclass
class RunBatch:
    """Metric values from a set of runs executed under one configuration."""

    label: str
    maneuver: str
    values: Dict[str, np.ndarray] = field(default_factory=dict)
    n_requested: int = 0
    n_valid: int = 0
    n_void: int = 0
    fault: str = ""
    void_reasons: List[str] = field(default_factory=list)

    def series(self, metric: str) -> np.ndarray:
        a = self.values.get(metric)
        if a is None:
            return np.empty(0)
        return a[np.isfinite(a)]

    def mean(self, metric: str) -> float:
        a = self.series(metric)
        return float(a.mean()) if a.size else float("nan")

    def sd(self, metric: str) -> float:
        a = self.series(metric)
        return float(a.std(ddof=1)) if a.size > 1 else float("nan")

    def summary(self, metric: str, unit: str = "") -> str:
        a = self.series(metric)
        if a.size == 0:
            return f"{self.label}: no data for {metric}"
        u = f" {unit}" if unit else ""
        return (f"{self.label}: {metric} = {a.mean():.4g} +/- "
                f"{(a.std(ddof=1) if a.size > 1 else float('nan')):.3g}{u} (n={a.size})")

    def to_dict(self) -> Dict[str, object]:
        return {"label": self.label, "maneuver": self.maneuver, "fault": self.fault,
                "n_requested": self.n_requested, "n_valid": self.n_valid,
                "n_void": self.n_void,
                "values": {k: v.tolist() for k, v in self.values.items()},
                "void_reasons": self.void_reasons[:10]}


def run_batch(config: Config, maneuver, n: int, label: str = "",
              seed0: int = 1000, metrics: Optional[Sequence[str]] = None,
              ground_plane: Optional[GroundPlane] = None,
              oracle_plane: Optional[GroundPlane] = None,
              progress: Optional[Callable[[int, int], None]] = None,
              render_camera: bool = True) -> RunBatch:
    """Execute ``n`` simulated runs of ``maneuver`` and collect their metrics.

    ``ground_plane`` is the *true* camera pose used to render frames and
    ``oracle_plane`` the one the oracle believes in. Passing two different
    objects is how the calibration-error study is done: the renderer and the
    measurement disagree in exactly the way a real mis-calibration would.
    """
    man = get_maneuver(maneuver) if isinstance(maneuver, str) else maneuver
    truth_plane = ground_plane or GroundPlane.from_config(config.camera)
    believed_plane = oracle_plane or GroundPlane.from_config(config.camera)

    collected: Dict[str, List[float]] = {}
    batch = RunBatch(label=label or config.build_id, maneuver=man.name,
                     n_requested=int(n), fault=config.fault.describe())

    for i in range(int(n)):
        backend = make_backend("sim", config, seed=seed0 + i,
                               render_camera=render_camera,
                               true_ground_plane=truth_plane)
        backend.connect()
        oracle = OverheadOracle(believed_plane, config.marker, config.oracle,
                                config.camera)
        outcome = TestRunner(config, backend, oracle).run(man, f"{label or 'run'}-{i:04d}")
        backend.close()

        if not outcome.valid:
            batch.n_void += 1
            reason = outcome.void_reason or "; ".join(outcome.metrics.invalid_reasons)
            batch.void_reasons.append(reason)
        else:
            batch.n_valid += 1
            for key, value in outcome.metrics.values.items():
                if metrics is not None and key not in metrics:
                    continue
                collected.setdefault(key, []).append(float(value))
        if progress:
            progress(i + 1, int(n))

    batch.values = {k: np.asarray(v, dtype=float) for k, v in collected.items()}
    return batch


def batch_from_store(store, maneuver: Optional[str] = None,
                     label: str = "recorded") -> RunBatch:
    """Build a batch from an existing results directory - the hardware path.

    Lets every study run against real runs recorded on the rig with exactly the
    same code that processes simulated ones.
    """
    rows = [r for r in store.rows
            if (maneuver is None or r.get("maneuver") == maneuver)]
    valid = [r for r in rows if r.get("valid")]
    collected: Dict[str, List[float]] = {}
    for row in valid:
        for key, value in row.items():
            if key in ("run_id", "maneuver", "build_id", "backend", "oracle",
                       "started_at", "notes", "valid"):
                continue
            try:
                f = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                collected.setdefault(key, []).append(f)
    return RunBatch(label=label, maneuver=maneuver or "mixed",
                    values={k: np.asarray(v, dtype=float) for k, v in collected.items()},
                    n_requested=len(rows), n_valid=len(valid),
                    n_void=len(rows) - len(valid))


def bootstrap_sampler(values: Sequence[float], shift: float = 0.0):
    """A sampler for the Monte Carlo studies that resamples measured runs.

    Returns ``sampler(rng, mu, n)`` compatible with
    :func:`motion_oracle.stats.power.operating_characteristic`. The observed
    values are recentred onto the requested mean, preserving their shape and
    spread while sweeping the location - which is what an operating
    characteristic needs, without assuming the shape is normal.
    """
    base = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if base.size == 0:
        raise ValueError("cannot build a bootstrap sampler from an empty sample")
    centred = base - base.mean() + shift

    def sampler(rng: np.random.Generator, mu: float, n: int) -> np.ndarray:
        return rng.choice(centred, size=int(n), replace=True) + float(mu)

    return sampler


def pooled_sd(*samples: Sequence[float]) -> float:
    """Pooled within-group standard deviation across several conditions.

    The right sigma for a sequential test that must work whatever the build
    turns out to be: estimating it from the golden runs alone would understate
    the spread a regressed build shows.
    """
    num = 0.0
    den = 0
    for s in samples:
        a = np.asarray([v for v in s if math.isfinite(v)], dtype=float)
        if a.size > 1:
            num += float(np.var(a, ddof=1)) * (a.size - 1)
            den += a.size - 1
    return math.sqrt(num / den) if den > 0 else float("nan")
