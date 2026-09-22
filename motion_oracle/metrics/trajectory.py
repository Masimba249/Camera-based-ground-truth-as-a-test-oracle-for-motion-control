"""Trajectory metrics: the numbers an acceptance decision is made from.

Three comparisons are computed, and keeping them apart is the whole value of
having an external oracle:

**camera vs commanded** - did the robot do what it was told? This is the
customer-facing question and it is what the acceptance limits are written
against.

**camera vs odometry** - does the robot know what it did? This is the
comparison no self-contained test can make. A 3 % wheel-radius error leaves
"camera vs commanded" and "camera vs odometry" both elevated while every
internal consistency check on the robot passes.

**camera vs truth** - is the oracle itself right? Only available in simulation,
where the true pose is known. On hardware this is replaced by the tape-measure
study in ``experiments/oracle_accuracy.py``.

Reference construction
----------------------
The commanded trajectory is regenerated from the *measured* start pose rather
than from the maneuver's nominal start pose. The question a test should ask is
"given where the robot actually began, did it go where it was told?" - not "was
the robot placed on its mark?". Those are two different faults and the operator
can only fix one of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..geometry import angle_diff, cross_track_error
from ..types import Pose2D, RunRecord, Trajectory
from .alignment import (align_trajectories, heading_errors, path_deviation,
                        position_errors)

#: Units for reporting. A metric missing from here is still computed, it just
#: prints without a unit.
METRIC_UNITS: Dict[str, str] = {
    "ate_rmse_cm": "cm",
    "ate_max_cm": "cm",
    "path_deviation_rmse_cm": "cm",
    "path_deviation_max_cm": "cm",
    "final_position_error_cm": "cm",
    "final_heading_error_deg": "deg",
    "heading_rmse_deg": "deg",
    "heading_max_deg": "deg",
    "lateral_deviation_max_cm": "cm",
    "lateral_deviation_rmse_cm": "cm",
    "heading_drift_deg_per_m": "deg/m",
    "loop_closure_error_cm": "cm",
    "position_drift_cm": "cm",
    "distance_error_pct": "%",
    "rotation_error_pct": "%",
    "stopping_distance_cm": "cm",
    "stopping_time_s": "s",
    "odom_vs_camera_ate_cm": "cm",
    "odom_vs_camera_final_cm": "cm",
    "odometry_distance_error_pct": "%",
    "odometry_distance_error_abs_pct": "%",
    "odometry_rotation_error_pct": "%",
    "odometry_rotation_error_abs_pct": "%",
    "rotation_error_abs_pct": "%",
    "distance_error_abs_pct": "%",
    "odometry_heading_error_deg": "deg",
    "oracle_error_rmse_cm": "cm",
    "oracle_error_max_cm": "cm",
    "oracle_heading_rmse_deg": "deg",
    "oracle_yield": "fraction",
    "oracle_max_gap_s": "s",
    "measured_distance_cm": "cm",
    "measured_rotation_deg": "deg",
    "duration_s": "s",
}

_DESCRIPTIONS: Dict[str, str] = {
    "ate_rmse_cm": "RMS absolute trajectory error, camera vs commanded",
    "ate_max_cm": "Worst instantaneous position error, camera vs commanded",
    "path_deviation_rmse_cm": "RMS distance from the commanded path (timing independent)",
    "final_position_error_cm": "Distance from the commanded end point",
    "final_heading_error_deg": "Heading error at the end of the maneuver",
    "heading_rmse_deg": "RMS heading error over the whole maneuver",
    "lateral_deviation_max_cm": "Worst sideways deviation from a straight commanded line",
    "heading_drift_deg_per_m": "Heading error accumulated per metre travelled",
    "loop_closure_error_cm": "Gap between start and end of a closed maneuver",
    "position_drift_cm": "How far the robot wandered while rotating in place",
    "distance_error_pct": "Measured path length vs commanded, per cent",
    "rotation_error_pct": "Measured total rotation vs commanded, per cent",
    "stopping_distance_cm": "Distance travelled after the stop command",
    "stopping_time_s": "Time to come to rest after the stop command",
    "odom_vs_camera_ate_cm": "RMS disagreement between odometry and the oracle",
    "odometry_distance_error_pct": "Distance the robot really went vs what it reported",
    "odometry_distance_error_abs_pct": "Magnitude of the odometry distance discrepancy",
    "odometry_rotation_error_pct": "Rotation the robot really turned vs what it reported",
    "odometry_rotation_error_abs_pct": "Magnitude of the odometry rotation discrepancy",
    "rotation_error_abs_pct": "Magnitude of the rotation error against the command",
    "distance_error_abs_pct": "Magnitude of the distance error against the command",
    "odometry_heading_error_deg": "Final heading disagreement, odometry vs oracle",
    "oracle_error_rmse_cm": "Oracle error against simulated truth (validation only)",
    "oracle_yield": "Fraction of camera frames that produced a valid measurement",
    "oracle_max_gap_s": "Longest interval with no valid oracle measurement",
}


#: Below these the corresponding percentage metrics are meaningless and are
#: reported as NaN rather than as a huge number with huge variance.
_MIN_ROTATION_RAD = 0.2      # about 11 deg
_MIN_DISTANCE_CM = 10.0


def describe_metric(name: str) -> str:
    return _DESCRIPTIONS.get(name, name.replace("_", " "))


@dataclass
class MetricSet:
    """Metrics for one run, plus the diagnostics needed to defend them."""

    values: Dict[str, float] = field(default_factory=dict)
    diagnostics: Dict[str, object] = field(default_factory=dict)
    valid: bool = True
    invalid_reasons: List[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> float:
        return self.values[key]

    def get(self, key: str, default: float = float("nan")) -> float:
        return self.values.get(key, default)

    def invalidate(self, reason: str) -> None:
        self.valid = False
        if reason not in self.invalid_reasons:
            self.invalid_reasons.append(reason)

    def table(self, only: Optional[Sequence[str]] = None) -> str:
        keys = [k for k in (only or sorted(self.values)) if k in self.values]
        width = max((len(k) for k in keys), default=0)
        lines = []
        for k in keys:
            v = self.values[k]
            unit = METRIC_UNITS.get(k, "")
            shown = "   n/a" if not math.isfinite(v) else f"{v:9.4f}"
            lines.append(f"  {k:<{width}}  {shown} {unit}")
        return "\n".join(lines)


def _rms(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float("nan")


def _safe_max(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else float("nan")


def _pct_error(measured: float, nominal: float, min_denominator: float = 1e-9) -> float:
    """Relative error in per cent, or NaN when the denominator is too small.

    The guard is not cosmetic. Asking for the percentage rotation error of a
    straight-line run divides by a near-zero angle and produces numbers in the
    thousands with enormous variance - which would then be fed to a statistical
    test as if it meant something.
    """
    if not math.isfinite(measured) or not math.isfinite(nominal):
        return float("nan")
    if abs(nominal) < max(min_denominator, 1e-9):
        return float("nan")
    return 100.0 * (measured - nominal) / abs(nominal)


def compute_metrics(record: RunRecord, maneuver, *, config=None,
                    min_oracle_yield: float = 0.75,
                    max_oracle_gap_s: float = 1.0) -> MetricSet:
    """Compute every metric for one run record.

    Metrics that do not apply to a maneuver come back as NaN rather than being
    omitted, so a results table has the same columns for every run and the
    acceptance layer can simply skip the NaNs.
    """
    ms = MetricSet()
    camera = record.camera.drop_invalid() if record.camera is not None else None
    odom = record.odometry.drop_invalid() if record.odometry is not None else None
    truth = record.truth.drop_invalid() if record.truth is not None else None

    if camera is None or len(camera) < 4:
        ms.invalidate("oracle produced too few samples")
        return ms

    # ---------------------------------------------------- oracle health
    meta = camera.meta or {}
    yield_fraction = float(meta.get("yield_fraction", float("nan")))
    ms.values["oracle_yield"] = yield_fraction
    gaps = np.diff(camera.t)
    max_gap = float(np.max(gaps)) if gaps.size else float("nan")
    ms.values["oracle_max_gap_s"] = max_gap
    if math.isfinite(yield_fraction) and yield_fraction < min_oracle_yield:
        ms.invalidate(f"oracle yield {yield_fraction:.2f} below {min_oracle_yield:.2f}")
    if math.isfinite(max_gap) and max_gap > max_oracle_gap_s:
        ms.invalidate(f"oracle lost the marker for {max_gap:.2f} s")

    ms.values["duration_s"] = float(camera.duration)

    # ------------------------------------- reference from the true start
    motion_start = float(record.config.get("motion_start_t", camera.t[0]))
    stop_command_t = record.config.get("stop_command_t")
    start_pose = _pose_at(camera, motion_start)
    reference = maneuver.reference_trajectory(dt=0.02, start_pose=start_pose.as_tuple())
    reference = reference.time_shift(motion_start)
    record.commanded = reference

    # ------------------------------------------- camera vs commanded
    try:
        # The two are already in the same frame and on the same clock: the
        # reference was *built* from the measured start pose. Fitting anything
        # further would quietly absorb real error.
        align = align_trajectories(reference, camera, mode="none", rate_hz=50.0,
                                   sync_clocks=False)
    except ValueError as exc:
        ms.invalidate(f"cannot align camera to commanded: {exc}")
        return ms

    perr = position_errors(align)
    herr = heading_errors(align)
    ms.values["ate_rmse_cm"] = _rms(perr)
    ms.values["ate_max_cm"] = _safe_max(perr)
    # Heading error over the whole run, not just at the end: a robot that
    # wanders off heading and recovers has a clean final heading and a dirty
    # trajectory, and only this metric can tell the two apart.
    ms.values["heading_rmse_deg"] = float(math.degrees(_rms(herr)))
    ms.values["heading_max_deg"] = float(math.degrees(_safe_max(herr)))
    ms.diagnostics["alignment"] = align.to_dict()

    dev = path_deviation(align.measured, reference)
    ms.values["path_deviation_rmse_cm"] = _rms(dev)
    ms.values["path_deviation_max_cm"] = _safe_max(dev)

    ref_end = reference.end
    cam_end = _pose_at(camera, min(float(camera.t[-1]), float(reference.t[-1])))
    ms.values["final_position_error_cm"] = float(
        math.hypot(cam_end.x - ref_end.x, cam_end.y - ref_end.y))
    ms.values["final_heading_error_deg"] = float(
        math.degrees(abs(angle_diff(cam_end.theta, ref_end.theta))))

    # ------------------------------------------------ motion summary
    motion = camera.clip(motion_start, None)
    measured_distance = motion.measured_path_length()
    measured_rotation = motion.total_rotation()
    ms.values["measured_distance_cm"] = measured_distance
    ms.values["measured_rotation_deg"] = math.degrees(measured_rotation)
    ms.values["distance_error_pct"] = _pct_error(measured_distance,
                                                 maneuver.nominal_path_length_cm())
    ms.values["rotation_error_pct"] = _pct_error(measured_rotation,
                                                 maneuver.nominal_rotation_rad(),
                                                 min_denominator=_MIN_ROTATION_RAD)

    # Heading drift per metre only means something once the robot has actually
    # gone somewhere; below 20 cm the denominator dominates the number.
    if measured_distance > 20.0:
        ms.values["heading_drift_deg_per_m"] = (
            ms.values["final_heading_error_deg"] / (measured_distance / 100.0))
    else:
        ms.values["heading_drift_deg_per_m"] = float("nan")

    # --------------------------------------------- maneuver-specific
    nominal_rot = abs(maneuver.nominal_rotation_rad())
    nominal_len = maneuver.nominal_path_length_cm()

    if nominal_rot < math.radians(5.0) and nominal_len > 10.0:
        lat = cross_track_error(align.measured.x, align.measured.y,
                                (reference.x[0], reference.y[0]),
                                (ref_end.x, ref_end.y))
        ms.values["lateral_deviation_max_cm"] = _safe_max(lat)
        ms.values["lateral_deviation_rmse_cm"] = _rms(lat)
    else:
        ms.values["lateral_deviation_max_cm"] = float("nan")
        ms.values["lateral_deviation_rmse_cm"] = float("nan")

    closes = (nominal_len > 10.0
              and math.hypot(reference.x[-1] - reference.x[0],
                             reference.y[-1] - reference.y[0]) < 5.0)
    ms.values["loop_closure_error_cm"] = (
        float(math.hypot(cam_end.x - start_pose.x, cam_end.y - start_pose.y))
        if closes else float("nan"))

    if nominal_len < 10.0:
        # Rotate in place: the interesting number is how far the centre wandered.
        drift = np.hypot(motion.x - start_pose.x, motion.y - start_pose.y)
        ms.values["position_drift_cm"] = _safe_max(drift)
    else:
        ms.values["position_drift_cm"] = float("nan")

    # ------------------------------------------------ stopping distance
    stop_t = float(stop_command_t) if stop_command_t is not None else float("nan")
    stop_distance, stop_time = _stopping(camera, stop_t)
    ms.values["stopping_distance_cm"] = stop_distance
    ms.values["stopping_time_s"] = stop_time

    # -------------------------------------------- camera vs odometry
    if odom is not None and len(odom) >= 4:
        _odometry_metrics(ms, camera, odom, motion_start)
    else:
        for key in ("odom_vs_camera_ate_cm", "odom_vs_camera_final_cm",
                    "odometry_distance_error_pct", "odometry_rotation_error_pct",
                    "odometry_heading_error_deg"):
            ms.values[key] = float("nan")

    _add_absolute_variants(ms)

    # ------------------------------------------- oracle self-validation
    if truth is not None and len(truth) >= 4:
        _oracle_error_metrics(ms, camera, truth)
    else:
        for key in ("oracle_error_rmse_cm", "oracle_error_max_cm",
                    "oracle_heading_rmse_deg"):
            ms.values[key] = float("nan")

    return ms


#: Signed metrics that also get an absolute-value companion.
_SIGNED_METRICS = ("odometry_distance_error_pct", "odometry_rotation_error_pct",
                   "rotation_error_pct", "distance_error_pct")


def _add_absolute_variants(ms: MetricSet) -> None:
    """Add ``|x|`` companions for the signed percentage metrics.

    The sign carries diagnostic information - a track width that is too large
    makes the robot under-rotate, too small makes it over-rotate - so the signed
    value is kept. But an acceptance limit has to be two-sided, and a track-width
    regression that shows up as -2.9 % would sail straight through an upper
    bound. Gating on the magnitude fixes that without needing two-sided
    machinery in the sequential test.
    """
    for name in _SIGNED_METRICS:
        value = ms.values.get(name, float("nan"))
        ms.values[name.replace("_pct", "_abs_pct")] = (
            abs(value) if math.isfinite(value) else float("nan"))


def _pose_at(traj: Trajectory, t: float) -> Pose2D:
    """Pose of ``traj`` at time ``t``, clamped to its support."""
    t = float(np.clip(t, traj.t[0], traj.t[-1]))
    s = traj.resample([t])
    return Pose2D(float(s.x[0]), float(s.y[0]), float(s.theta[0]))


def _stopping(camera: Trajectory, stop_t: float,
              rest_speed_cm_s: float = 1.5, rest_hold_s: float = 0.25):
    """Path length and time from the stop command until the robot is at rest.

    "At rest" is a speed below ``rest_speed_cm_s`` sustained for
    ``rest_hold_s`` - a single slow sample is not a stop, it is noise, and a
    momentary dip would otherwise truncate the measurement early.
    """
    if not math.isfinite(stop_t) or len(camera) < 4:
        return float("nan"), float("nan")
    tail = camera.clip(stop_t, None)
    if len(tail) < 3:
        return float("nan"), float("nan")

    grid = np.arange(float(tail.t[0]), float(tail.t[-1]), 0.01)
    if len(grid) < 3:
        return float("nan"), float("nan")
    r = tail.resample(grid)
    step = np.hypot(np.diff(r.x), np.diff(r.y))
    speed = step / np.diff(grid)

    below = speed < rest_speed_cm_s
    need = max(1, int(rest_hold_s / 0.01))
    rest_idx = None
    run = 0
    for i, flag in enumerate(below):
        run = run + 1 if flag else 0
        if run >= need:
            rest_idx = i - need + 1
            break
    if rest_idx is None:
        rest_idx = len(step)          # never came to rest inside the record

    return float(np.sum(step[:rest_idx])), float(grid[min(rest_idx, len(grid) - 1)] - grid[0])


def _odometry_metrics(ms: MetricSet, camera: Trajectory, odom: Trajectory,
                      motion_start: float) -> None:
    """Compare what the robot believes against what the oracle measured."""
    # Both are expressed in their own start frames, so the comparison needs no
    # fitted transform - only the clock skew is estimated from the data.
    cam0 = camera.clip(motion_start, None).to_origin()
    odo0 = odom.clip(motion_start, None).to_origin()
    if len(cam0) < 4 or len(odo0) < 4:
        return
    try:
        align = align_trajectories(cam0, odo0, mode="none", rate_hz=50.0,
                                   sync_clocks=True, max_offset_s=0.25)
    except ValueError:
        return

    perr = position_errors(align)
    ms.values["odom_vs_camera_ate_cm"] = _rms(perr)
    ms.values["odom_vs_camera_final_cm"] = float(perr[-1]) if perr.size else float("nan")
    ms.diagnostics["odom_alignment"] = align.to_dict()

    # Both lengths are noise-corrected. Odometry is far less noisy than the
    # camera, but correcting only one side would bias the comparison.
    cam_len = cam0.measured_path_length()
    odo_len = odo0.measured_path_length()
    # Positive means the robot travelled further than it reported - the
    # signature of an over-large true wheel radius.
    ms.values["odometry_distance_error_pct"] = _pct_error(
        cam_len, odo_len, min_denominator=_MIN_DISTANCE_CM)

    cam_rot = cam0.total_rotation()
    odo_rot = odo0.total_rotation()
    ms.values["odometry_rotation_error_pct"] = _pct_error(
        cam_rot, odo_rot, min_denominator=_MIN_ROTATION_RAD)
    ms.values["odometry_heading_error_deg"] = float(
        math.degrees(abs(angle_diff(cam0.end.theta, odo0.end.theta))))


def _oracle_error_metrics(ms: MetricSet, camera: Trajectory, truth: Trajectory) -> None:
    """Oracle error against simulated ground truth - validates the oracle itself."""
    try:
        align = align_trajectories(truth, camera, mode="none", rate_hz=30.0,
                                   sync_clocks=False)
    except ValueError:
        return
    perr = position_errors(align)
    herr = heading_errors(align)
    ms.values["oracle_error_rmse_cm"] = _rms(perr)
    ms.values["oracle_error_max_cm"] = _safe_max(perr)
    ms.values["oracle_heading_rmse_deg"] = float(math.degrees(_rms(herr)))
