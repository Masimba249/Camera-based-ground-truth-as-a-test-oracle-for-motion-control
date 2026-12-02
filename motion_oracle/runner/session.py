"""The automated test runner: command, record, measure, repeat.

One run is: place the robot, wait for it to settle, zero its odometry, execute
the maneuver's segments while recording all three tracks, let it coast, then
compute metrics. The runner owns the parts that are easy to get subtly wrong:

*   **Pre-flight.** The maneuver's spatial extent is checked against the camera
    footprint and the marker is confirmed visible *before* the robot moves. A
    run that leaves the field of view is void, not failed, and the difference
    matters: a void run must not enter the statistics at all.

*   **Termination.** Segments end on the robot's own odometry (see
    ``maneuvers.library``), with a hard timeout so a stalled robot cannot hang
    the suite.

*   **Abort conditions.** Losing the marker for longer than
    ``runner.abort_on_marker_loss_s`` voids the run immediately rather than
    producing a trajectory with a hole in it.

*   **Provenance.** Every run records the build id, the backend description,
    the injected fault, the oracle description, the seed and the full config.
    A number in a release report that cannot be traced back to the conditions
    that produced it is not evidence.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config
from ..maneuvers.library import Maneuver
from ..metrics.trajectory import MetricSet, compute_metrics
from ..robot.interface import BackendError, RobotBackend
from ..robot.simulated import SimulatedBackend
from ..types import RunRecord, TimedPose, Trajectory
from ..vision.oracle import OracleSample, OverheadOracle


@dataclass
class RunOutcome:
    """One completed (or voided) run."""

    record: RunRecord
    metrics: MetricSet
    duration_s: float
    void_reason: str = ""

    @property
    def valid(self) -> bool:
        return self.record.valid and self.metrics.valid and not self.void_reason


class TestRunner:
    """Executes maneuvers against a backend and measures them with the oracle."""

    #: pytest collects any class named Test*; this one is production code.
    __test__ = False

    #: A frame source yields ``(timestamp, image)`` on the backend's clock.
    FrameSource = Callable[[], Tuple[Optional[float], Optional[np.ndarray]]]

    def __init__(self, config: Config, backend: RobotBackend, oracle: OverheadOracle,
                 frame_source: Optional["TestRunner.FrameSource"] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.cfg = config
        self.backend = backend
        self.oracle = oracle
        self.log = log or (lambda msg: None)
        self._frame_source = frame_source
        if self._frame_source is None:
            if not backend.owns_camera():
                raise ValueError(
                    "no frame source: either the backend must own the camera or a "
                    "frame_source callable must be supplied")
            self._frame_source = backend.grab_frame
        self._last_frame_t: Optional[float] = None
        self._last_odom_t: Optional[float] = None

    # ------------------------------------------------------------ preflight

    def camera_footprint_cm(self) -> Tuple[float, float, float, float]:
        """Arena bounding box visible to the oracle, at the marker's height."""
        cam = self.cfg.camera
        corners = np.array([[0, 0], [cam.width - 1, 0],
                            [cam.width - 1, cam.height - 1], [0, cam.height - 1]],
                           dtype=float)
        pts = self.oracle.plane.pixel_to_plane(corners, z_cm=self.cfg.marker.height_cm)
        xy = pts[np.isfinite(pts).all(axis=1)][:, :2]
        if len(xy) < 3:
            return (-math.inf, -math.inf, math.inf, math.inf)
        return (float(xy[:, 0].min()), float(xy[:, 1].min()),
                float(xy[:, 0].max()), float(xy[:, 1].max()))

    def check_workspace(self, maneuver: Maneuver,
                        start_pose: Optional[Tuple[float, float, float]] = None
                        ) -> Optional[str]:
        """Return a reason string if the maneuver would leave the camera's view.

        Called twice per run: once against the nominal mark before touching the
        robot, and again against the pose the oracle actually measures once the
        robot has settled. The second check is the one that catches a robot
        placed off its mark - and it is the same check on hardware and in
        simulation.
        """
        fx0, fy0, fx1, fy1 = self.camera_footprint_cm()
        ex0, ey0, ex1, ey1 = maneuver.extent_cm(start_pose=start_pose)
        if ex0 < fx0 or ey0 < fy0 or ex1 > fx1 or ey1 > fy1:
            where = "" if start_pose is None else (
                f" from ({start_pose[0]:.0f}, {start_pose[1]:.0f}) cm")
            return (f"{maneuver.name}{where} needs x[{ex0:.0f},{ex1:.0f}] "
                    f"y[{ey0:.0f},{ey1:.0f}] cm but the camera only covers "
                    f"x[{fx0:.0f},{fx1:.0f}] y[{fy0:.0f},{fy1:.0f}]")
        return None

    # ------------------------------------------------------------------ run

    def run(self, maneuver: Maneuver, run_id: str, build_id: Optional[str] = None,
            seed: Optional[int] = None) -> RunOutcome:
        """Execute one run of one maneuver and return its record and metrics."""
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        wall0 = time.monotonic()
        record = RunRecord(
            run_id=run_id, maneuver=maneuver.name, started_at=started,
            build_id=build_id or self.cfg.build_id,
            backend=self.backend.name, oracle=self.oracle.description,
        )
        record.config = {
            "maneuver": maneuver.name,
            "fault": self.cfg.fault.describe(),
            "seed": seed,
            "backend": self.backend.describe(),
            "nominal_duration_s": maneuver.nominal_duration(),
            "nominal_distance_cm": maneuver.nominal_path_length_cm(),
            "nominal_rotation_deg": math.degrees(maneuver.nominal_rotation_rad()),
        }

        problem = self.check_workspace(maneuver)
        if problem:
            record.valid = False
            record.notes.append(f"void: {problem}")
            return RunOutcome(record, MetricSet(valid=False, invalid_reasons=[problem]),
                              time.monotonic() - wall0, void_reason=problem)

        self.oracle.reset()
        # Reset the de-duplication state for the hardware frame path.
        self._last_frame_t: Optional[float] = None
        self._last_odom_t: Optional[float] = None
        samples: List[OracleSample] = []
        odom_samples: List[TimedPose] = []
        truth_samples: List[TimedPose] = []

        try:
            void = self._execute(maneuver, record, samples, odom_samples, truth_samples)
        except BackendError as exc:
            self.backend.stop()
            record.valid = False
            record.notes.append(f"void: backend error: {exc}")
            return RunOutcome(record, MetricSet(valid=False, invalid_reasons=[str(exc)]),
                              time.monotonic() - wall0, void_reason=str(exc))

        record.camera = self.oracle.to_trajectory(samples, meta={"maneuver": maneuver.name})
        record.odometry = Trajectory.from_timed_poses(odom_samples, source="odometry")
        if truth_samples:
            record.truth = Trajectory.from_timed_poses(truth_samples, source="truth")
        record.notes.append(self.oracle.stats.summary())

        if void:
            record.valid = False
            record.notes.append(f"void: {void}")
            return RunOutcome(record, MetricSet(valid=False, invalid_reasons=[void]),
                              time.monotonic() - wall0, void_reason=void)

        metrics = compute_metrics(record, maneuver, config=self.cfg,
                                  max_oracle_gap_s=self.cfg.runner.abort_on_marker_loss_s)
        record.metrics = dict(metrics.values)
        record.valid = metrics.valid
        if not metrics.valid:
            record.notes.extend(metrics.invalid_reasons)
        return RunOutcome(record, metrics, time.monotonic() - wall0)

    # ------------------------------------------------------------ internals

    def _execute(self, maneuver: Maneuver, record: RunRecord,
                 samples: List[OracleSample], odom: List[TimedPose],
                 truth: List[TimedPose]) -> str:
        """Drive the maneuver, collecting all three tracks. Returns a void reason or ""."""
        cfg = self.cfg.runner

        # --- place the robot on its mark -----------------------------------
        # The simulator can teleport; hardware cannot, and reports so. Either
        # way the next step measures where the robot really ended up.
        placed = self.backend.place(maneuver.start_pose)
        record.config["placed_by_backend"] = bool(placed)

        # --- settle: stand still, confirm the marker is visible -----------
        self.backend.stop()
        self._collect(cfg.settle_time_s, samples, odom, truth)
        valid_settle = [s for s in samples if s.valid]
        if not valid_settle:
            return "marker not visible at the start of the run"

        # --- verify the maneuver still fits from where the robot actually is
        measured_start = valid_settle[-1].pose
        start_tuple = measured_start.as_tuple()
        record.config["measured_start_pose"] = [round(v, 3) for v in start_tuple]
        offset = math.hypot(start_tuple[0] - maneuver.start_pose[0],
                            start_tuple[1] - maneuver.start_pose[1])
        record.config["placement_offset_cm"] = offset
        if offset > cfg.placement_tolerance_cm:
            record.notes.append(
                f"robot is {offset:.1f} cm off its mark "
                f"(tolerance {cfg.placement_tolerance_cm:.0f} cm)")
        problem = self.check_workspace(maneuver, start_pose=start_tuple)
        if problem:
            return problem

        self.backend.reset_odometry()
        motion_start = self.backend.now()
        record.config["motion_start_t"] = motion_start

        # --- segments ------------------------------------------------------
        deadline = motion_start + cfg.max_run_duration_s
        for index, segment in enumerate(maneuver.segments):
            self.backend.send_twist(segment.v_cm_s, segment.w_rad_s)
            t_seg = self.backend.now()
            seg_deadline = min(deadline, t_seg + segment.terminator.timeout_s)
            snap0 = self.backend.snapshot()
            d0 = _finite(snap0.odom_distance_cm)
            r0 = _finite(snap0.odom_rotation_rad)

            while True:
                self._collect(1.0 / self.cfg.camera.rate_hz, samples, odom, truth)
                now = self.backend.now()
                snap = self.backend.snapshot()
                reached = segment.terminator.reached(
                    now - t_seg,
                    _finite(snap.odom_distance_cm) - d0,
                    _finite(snap.odom_rotation_rad) - r0)
                if reached:
                    break
                if now > seg_deadline:
                    self.backend.stop()
                    return (f"segment {index + 1} ({segment.label or 'unnamed'}) "
                            f"timed out after {now - t_seg:.1f} s")
                gap = self._marker_gap(samples, now)
                if gap > cfg.abort_on_marker_loss_s:
                    self.backend.stop()
                    return f"marker lost for {gap:.2f} s during segment {index + 1}"

            if segment.hold_s > 0:
                self.backend.send_twist(0.0, 0.0)
                self._collect(segment.hold_s, samples, odom, truth)

        # --- stop and coast: this window contains the stopping distance ----
        record.config["stop_command_t"] = self.backend.now()
        self.backend.stop()
        self._collect(maneuver.coast_s + cfg.post_run_hold_s, samples, odom, truth)
        return ""

    def _collect(self, duration_s: float, samples: List[OracleSample],
                 odom: List[TimedPose], truth: List[TimedPose]) -> None:
        """Advance time by ``duration_s``, measuring every frame that arrives.

        The simulator hands over every frame it generated in one go. Hardware
        cannot: the frame source offers only the latest frame, so a long window
        has to be walked in frame-period slices. Getting this wrong is easy and
        expensive - a single grab across the whole coast window would reduce the
        stopping-distance measurement to one sample.
        """
        if duration_s <= 0:
            return

        if isinstance(self.backend, SimulatedBackend):
            self.backend.spin(duration_s)
            for t, frame in self.backend.drain_frames():
                samples.append(self.oracle.measure(frame, t))
            odom.extend(self.backend.drain_odometry())
            truth.extend(self.backend.drain_truth())
            return

        period = 1.0 / max(1e-3, float(self.cfg.camera.rate_hz))
        end = self.backend.now() + duration_s
        # Bounded so that a backend whose clock stops cannot hang the suite.
        for _ in range(int(duration_s / period) + 2):
            remaining = end - self.backend.now()
            if remaining <= 1e-9:
                break
            self.backend.spin(min(period, remaining))
            self._grab_one(samples)
            self._drain_odometry(odom)
            self._drain_truth(truth)
        self._grab_one(samples)
        self._drain_odometry(odom)
        self._drain_truth(truth)

    def _drain_truth(self, truth: List[TimedPose]) -> None:
        """Collect ground truth from a backend that has it (Gazebo does)."""
        if not self.backend.provides_truth:
            return
        drain = getattr(self.backend, "drain_truth", None)
        if callable(drain):
            truth.extend(drain())

    def _grab_one(self, samples: List[OracleSample]) -> None:
        """Measure the latest frame, skipping one already seen.

        A frame source that keeps returning its most recent frame would
        otherwise inject duplicate samples whenever the loop outruns the camera,
        which would understate the measured gaps and flatter the oracle's yield.
        """
        t, frame = self._frame_source()
        if frame is None or t is None:
            return
        if self._last_frame_t is not None and abs(t - self._last_frame_t) < 1e-9:
            return
        self._last_frame_t = t
        samples.append(self.oracle.measure(frame, t))

    def _drain_odometry(self, odom: List[TimedPose]) -> None:
        drain = getattr(self.backend, "drain_odometry", None)
        if callable(drain):
            odom.extend(drain())
            return
        snap = self.backend.snapshot()
        if self._last_odom_t is None or snap.t > self._last_odom_t:
            self._last_odom_t = snap.t
            odom.append(TimedPose(snap.t, snap.odom))

    @staticmethod
    def _marker_gap(samples: Sequence[OracleSample], now: float) -> float:
        """Seconds since the last valid oracle measurement."""
        for s in reversed(samples):
            if s.valid:
                return max(0.0, now - s.t)
        return float("inf") if samples else 0.0


class RunSession:
    """Repeats maneuvers, stores the results and reports progress.

    The session is deliberately dumb about *how many* runs to do; it exposes a
    ``stop_after`` callback so the sequential test in ``motion_oracle.stats``
    can end the session the moment it has enough evidence. That inversion is
    the whole point of the sequential approach: the statistics decide when to
    stop, not a number typed into a job file.
    """

    def __init__(self, runner: TestRunner, store, build_id: Optional[str] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.runner = runner
        self.store = store
        self.build_id = build_id or runner.cfg.build_id
        self.log = log or (lambda msg: None)
        self.outcomes: List[RunOutcome] = []

    def run_many(self, maneuver: Maneuver, n: int,
                 stop_after: Optional[Callable[[List[RunOutcome]], bool]] = None,
                 seed0: Optional[int] = None,
                 max_void_fraction: float = 0.5) -> List[RunOutcome]:
        """Run ``maneuver`` up to ``n`` times, stopping early if asked to.

        Void runs are repeated rather than counted: they carry no information
        about the build, and silently letting them shrink the sample size would
        quietly weaken the test.
        """
        results: List[RunOutcome] = []
        attempts = 0
        max_attempts = int(math.ceil(n / max(1e-9, 1.0 - max_void_fraction))) + 3

        while len(results) < n and attempts < max_attempts:
            attempts += 1
            seed = None if seed0 is None else seed0 + attempts
            run_id = self.store.next_run_id(maneuver.name)
            outcome = self.runner.run(maneuver, run_id, build_id=self.build_id, seed=seed)
            self.store.save(outcome.record)
            self.outcomes.append(outcome)

            if not outcome.valid:
                reason = (outcome.void_reason
                          or "; ".join(outcome.metrics.invalid_reasons))
                self.log(f"  {run_id}: VOID - {reason}")
                continue

            results.append(outcome)
            self.log(f"  {run_id}: {_one_line(outcome, maneuver)}")
            if stop_after is not None and stop_after(results):
                break

        if attempts >= max_attempts and len(results) < n:
            self.log(f"  gave up after {attempts} attempts with {len(results)}/{n} valid runs")
        return results


def _finite(value: float) -> float:
    return float(value) if value is not None and math.isfinite(value) else 0.0


def _one_line(outcome: RunOutcome, maneuver: Maneuver) -> str:
    keys = [k for k in maneuver.primary_metrics if k in outcome.metrics.values][:3]
    from ..metrics.trajectory import METRIC_UNITS
    parts = []
    for k in keys:
        v = outcome.metrics.values[k]
        if math.isfinite(v):
            parts.append(f"{k}={v:.3f}{METRIC_UNITS.get(k, '')}")
    return ", ".join(parts) if parts else "no primary metrics"
