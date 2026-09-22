"""Putting two trajectories into the same frame and onto the same clock.

Two separate nuisance parameters stand between a pair of recordings and a
meaningful error number, and conflating them is the classic way to produce a
trajectory metric that measures the wrong thing:

**Frame offset.** The camera's floor frame and the robot's odometry frame have
different origins and orientations. That offset is not an error, it is a
coordinate choice, and it must be removed - but *only* the rigid part. Fitting a
scale as well would absorb a wheel-radius error, which is the fault we are
hunting.

**Clock offset.** Camera frames and odometry samples are stamped by different
subsystems. At 30 cm/s a 30 ms skew is 0.9 cm of pure fiction, right in the
middle of the tolerance band. :func:`estimate_time_offset` recovers the skew
from the data by correlating the two speed profiles, so it does not have to be
measured by hand and does not have to be trusted to stay constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from ..geometry import angle_diff, se2_inverse, umeyama_se2
from ..types import Trajectory


@dataclass
class AlignmentResult:
    """A resampled, co-registered pair of trajectories plus how they got there."""

    times: np.ndarray
    reference: Trajectory
    measured: Trajectory
    transform: Tuple[float, float, float]
    time_offset_s: float
    scale: float = 1.0
    mode: str = "rigid"
    overlap_s: float = 0.0
    n_samples: int = 0

    def to_dict(self) -> Dict[str, float]:
        return {"align_dx_cm": self.transform[0], "align_dy_cm": self.transform[1],
                "align_dtheta_deg": math.degrees(self.transform[2]),
                "align_time_offset_s": self.time_offset_s,
                "align_scale": self.scale, "align_mode": self.mode,
                "align_overlap_s": self.overlap_s, "align_samples": self.n_samples}


def common_time_grid(a: Trajectory, b: Trajectory, rate_hz: float = 50.0,
                     offset_s: float = 0.0) -> np.ndarray:
    """Uniform timestamps covering the overlap of ``a`` and ``b`` (with ``b`` shifted)."""
    if len(a) == 0 or len(b) == 0:
        return np.empty(0)
    t0 = max(float(a.t[0]), float(b.t[0]) + offset_s)
    t1 = min(float(a.t[-1]), float(b.t[-1]) + offset_s)
    if t1 <= t0:
        return np.empty(0)
    n = max(2, int(round((t1 - t0) * rate_hz)) + 1)
    return np.linspace(t0, t1, n)


def estimate_time_offset(a: Trajectory, b: Trajectory, max_offset_s: float = 0.30,
                         step_s: float = 0.002, rate_hz: float = 100.0) -> float:
    """Clock offset that best aligns ``b`` to ``a``, from their speed profiles.

    Speed is used rather than position because it is invariant to the unknown
    frame offset between the two trajectories - no chicken-and-egg with the
    spatial alignment. The search is a direct scan rather than an FFT
    cross-correlation: the range is small, the cost is negligible, and a scan
    cannot silently wrap around.

    Returns the offset to *add* to ``b``'s timestamps.
    """
    if len(a) < 8 or len(b) < 8:
        return 0.0
    lo = max(float(a.t[0]), float(b.t[0])) + max_offset_s
    hi = min(float(a.t[-1]), float(b.t[-1])) - max_offset_s
    if hi - lo < 0.5:
        return 0.0
    grid = np.arange(lo, hi, 1.0 / rate_hz)
    if len(grid) < 8:
        return 0.0

    sa = _speed_on(a, grid)
    if not np.any(np.isfinite(sa)) or float(np.std(sa)) < 1e-6:
        return 0.0
    sa = (sa - sa.mean()) / (sa.std() + 1e-12)

    best_offset, best_score = 0.0, -np.inf
    for offset in np.arange(-max_offset_s, max_offset_s + 1e-9, step_s):
        sb = _speed_on(b, grid - offset)
        sd = float(np.std(sb))
        if sd < 1e-9:
            continue
        sb = (sb - sb.mean()) / (sd + 1e-12)
        score = float(np.mean(sa * sb))
        if score > best_score:
            best_score, best_offset = score, float(offset)
    return best_offset


def _speed_on(traj: Trajectory, times: np.ndarray) -> np.ndarray:
    """Ground speed of ``traj`` sampled on ``times`` (0 outside its support)."""
    inside = (times >= traj.t[0]) & (times <= traj.t[-1])
    out = np.zeros(len(times))
    if not np.any(inside):
        return out
    r = traj.resample(np.clip(times, traj.t[0], traj.t[-1]))
    dt = np.gradient(times)
    dt[dt <= 0] = np.nan
    speed = np.hypot(np.gradient(r.x), np.gradient(r.y)) / dt
    speed = np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)
    out[inside] = speed[inside]
    return out


def align_trajectories(reference: Trajectory, measured: Trajectory,
                       mode: str = "rigid", rate_hz: float = 50.0,
                       sync_clocks: bool = True, max_offset_s: float = 0.30,
                       time_offset_s: Optional[float] = None) -> AlignmentResult:
    """Resample both trajectories onto a shared clock and co-register them.

    ``mode`` selects how the frame offset is removed:

    ``rigid``   least-squares SE(2) fit over the whole overlap (standard ATE).
    ``start``   align the first samples exactly - no fitting at all, so nothing
                about the motion can be absorbed into the transform. This is the
                honest choice when the robot's start pose is known, and it is
                what the acceptance metrics use by default.
    ``none``    assume the trajectories are already in the same frame.
    ``sim3``    rigid plus a fitted scale - diagnostic only, since it would hide
                exactly the wheel-radius error we test for.
    """
    if len(reference) < 2 or len(measured) < 2:
        raise ValueError("both trajectories need at least two samples to align")

    offset = (float(time_offset_s) if time_offset_s is not None
              else (estimate_time_offset(reference, measured, max_offset_s)
                    if sync_clocks else 0.0))

    grid = common_time_grid(reference, measured, rate_hz=rate_hz, offset_s=offset)
    if len(grid) < 2:
        raise ValueError("reference and measured trajectories do not overlap in time")

    ref = reference.resample(grid)
    mea = measured.time_shift(offset).resample(grid)

    if mode == "none":
        transform, scale = (0.0, 0.0, 0.0), 1.0
    elif mode == "start":
        # Map the measured start pose onto the reference start pose exactly.
        inv = se2_inverse(mea.x[0], mea.y[0], mea.theta[0])
        from ..geometry import se2_compose
        transform = se2_compose((ref.x[0], ref.y[0], ref.theta[0]), inv)
        scale = 1.0
    elif mode in ("rigid", "sim3"):
        transform, scale = umeyama_se2(mea.xy, ref.xy, with_scale=(mode == "sim3"))
    else:
        raise ValueError(f"unknown alignment mode {mode!r}")

    aligned = mea.transformed(transform)
    if mode == "sim3" and abs(scale - 1.0) > 1e-12:
        aligned = Trajectory(aligned.t, aligned.x * scale, aligned.y * scale,
                             aligned.theta, aligned.quality, aligned.source,
                             aligned.frame, dict(aligned.meta))

    return AlignmentResult(
        times=grid, reference=ref, measured=aligned, transform=transform,
        time_offset_s=offset, scale=scale, mode=mode,
        overlap_s=float(grid[-1] - grid[0]), n_samples=int(len(grid)))


def position_errors(result: AlignmentResult) -> np.ndarray:
    """Per-sample Euclidean position error, in cm."""
    return np.hypot(result.measured.x - result.reference.x,
                    result.measured.y - result.reference.y)


def heading_errors(result: AlignmentResult) -> np.ndarray:
    """Per-sample wrapped heading error, in rad."""
    return angle_diff(result.measured.theta, result.reference.theta)


def path_deviation(measured: Trajectory, reference: Trajectory) -> np.ndarray:
    """Distance from each measured point to the nearest point on the reference *path*.

    Timing-independent: a robot that follows the right path slowly scores well
    here and badly on ATE, and being able to tell those two failures apart is
    worth the extra metric. Computed against densely resampled reference
    segments, so it is a true point-to-polyline distance rather than
    point-to-vertex.
    """
    if len(reference) < 2 or len(measured) == 0:
        return np.full(len(measured), np.nan)
    a = reference.xy[:-1]
    b = reference.xy[1:]
    seg = b - a
    denom = np.sum(seg * seg, axis=1)
    denom[denom < 1e-12] = 1e-12

    out = np.empty(len(measured))
    pts = measured.xy
    # Chunked to keep the (n_points x n_segments) intermediate bounded.
    chunk = max(1, int(2_000_000 // max(1, len(a))))
    for start in range(0, len(pts), chunk):
        p = pts[start:start + chunk][:, None, :]          # (k, 1, 2)
        t = np.sum((p - a[None]) * seg[None], axis=2) / denom[None]
        t = np.clip(t, 0.0, 1.0)
        proj = a[None] + t[:, :, None] * seg[None]        # (k, nseg, 2)
        d = np.linalg.norm(p - proj, axis=2)
        out[start:start + chunk] = d.min(axis=1)
    return out
