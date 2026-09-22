"""The test oracle: an overhead frame in, an independent robot pose out.

This is the component whose whole purpose is to *not* trust the robot. Nothing
here reads odometry, and nothing here is fitted to odometry. The only inputs are
the camera calibration, the ground-plane extrinsics and the known marker
geometry - all established before the robot moves.

Two measurement modes are provided. They are genuinely different computations,
not two spellings of the same one, and they fail differently - which is what
makes running both on the same frames a useful cross-check.

``homography`` (default) - *plane-constrained*
    Back-project the four corners onto the horizontal plane at the marker's
    known height, then read position and heading off the projected square.
    This injects a fact we actually know - the marker rides at a fixed height
    on a robot on a flat floor - instead of re-estimating it every frame.

``pnp`` - *free 6-DoF*
    Solve the full marker pose from its four corners with
    ``SOLVEPNP_IPPE_SQUARE``, then transform into the floor frame. Assumes
    nothing about height or levelness.

Measured on rendered frames across the arena, the plane-constrained mode is
about an order of magnitude more accurate (sub-millimetre against ~5 mm): a
small, nearly fronto-parallel square is poorly conditioned for out-of-plane
rotation, and that tilt error leaks straight into the translation estimate. The
price is a dependence on the marker-height and levelness assumptions, so
``experiments/oracle_accuracy.py`` sweeps both - a height error of 1 cm and a
chassis tilt of a few degrees - and reports the resulting bias rather than
asserting the trade-off.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..geometry import se2_compose, se2_inverse, wrap_angle
from ..types import Pose2D, TimedPose, Trajectory
from .ground_plane import GroundPlane
from .markers import MarkerDetection, MarkerDetector


@dataclass
class OracleSample:
    """One oracle measurement, valid or not, with its reason attached."""

    t: float
    pose: Optional[Pose2D]
    valid: bool
    reason: str = ""
    reprojection_px: float = float("nan")
    sharpness: float = float("nan")
    height_residual_cm: float = float("nan")
    sigma_cm: float = float("nan")
    detection: Optional[MarkerDetection] = None

    def as_timed_pose(self) -> Optional[TimedPose]:
        if not self.valid or self.pose is None:
            return None
        quality = 1.0
        if math.isfinite(self.reprojection_px):
            # Map reprojection error onto a 0..1 quality so downstream code can
            # weight or threshold without knowing the units.
            quality = float(np.clip(1.0 - self.reprojection_px / 5.0, 0.05, 1.0))
        return TimedPose(t=self.t, pose=self.pose, quality=quality)


@dataclass
class OracleStats:
    """Frame accounting for one recording - the oracle's own health report."""

    frames: int = 0
    valid: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    @property
    def yield_fraction(self) -> float:
        return (self.valid / self.frames) if self.frames else 0.0

    def summary(self) -> str:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(self.rejected.items()))
        return (f"oracle: {self.valid}/{self.frames} frames valid "
                f"({100.0 * self.yield_fraction:.1f}%)"
                + (f" [rejected: {detail}]" if detail else ""))

    def to_dict(self) -> Dict:
        return {"frames": self.frames, "valid": self.valid,
                "yield_fraction": self.yield_fraction, "rejected": dict(self.rejected)}


class OverheadOracle:
    """Turns overhead camera frames into floor-frame robot poses."""

    def __init__(self, ground_plane: GroundPlane, marker_cfg, oracle_cfg,
                 camera_cfg=None):
        self.plane = ground_plane
        self.marker_cfg = marker_cfg
        self.cfg = oracle_cfg
        self.camera_cfg = camera_cfg
        self.detector = MarkerDetector(
            intrinsics=ground_plane.intrinsics,
            dictionary=marker_cfg.dictionary,
            marker_size_cm=marker_cfg.size_cm,
            corner_refine=oracle_cfg.corner_refine,
            accept_ids=[marker_cfg.marker_id] if oracle_cfg.require_marker_id else None,
        )
        # Marker pose expressed in the robot frame; inverting it takes a marker
        # measurement back to the robot's wheel-axle centre.
        self.mount = (float(marker_cfg.offset_x_cm), float(marker_cfg.offset_y_cm),
                      math.radians(float(marker_cfg.yaw_offset_deg)))
        self._latency = float(getattr(camera_cfg, "latency_s", 0.0) or 0.0)
        self.stats = OracleStats()
        self._window: Deque[Tuple[float, float, float]] = deque(
            maxlen=max(1, int(oracle_cfg.smoothing_window)))
        self._scale_cm_per_px = self.plane.scale_cm_per_pixel(
            z_cm=float(marker_cfg.height_cm))
        # Tracking window: four marker widths around the last detection is
        # generous even for a robot crossing the frame at full speed.
        self._track_hint: Optional[np.ndarray] = None
        self._track_window_px = 4.0 * max(
            32.0, float(marker_cfg.size_cm) / max(self._scale_cm_per_px, 1e-6))

    # ------------------------------------------------------------ describe

    @property
    def description(self) -> str:
        return (f"overhead-aruco-{self.cfg.mode}"
                f"@{self.plane.height_cm:.0f}cm/id{self.marker_cfg.marker_id}")

    def reset(self) -> None:
        self.stats = OracleStats()
        self._window.clear()
        self._track_hint = None

    # ------------------------------------------------------------- measure

    def measure(self, frame: np.ndarray, timestamp: float) -> OracleSample:
        """Measure the robot pose in one frame.

        ``timestamp`` is when the frame was *received*. If latency compensation
        is enabled the sample is stamped at the estimated exposure time instead,
        because a 35 ms pipeline delay at 30 cm/s is a 1 cm along-track bias -
        comparable to the tolerance being tested, and entirely systematic.
        """
        self.stats.frames += 1
        t = timestamp - (self._latency if self.cfg.compensate_latency else 0.0)

        det = self.detector.detect_tracked(
            frame, hint_px=self._track_hint, window_px=self._track_window_px,
            marker_id=self.marker_cfg.marker_id if self.cfg.require_marker_id else None,
            with_pose=(self.cfg.mode == "pnp"))
        if det is None:
            self._track_hint = None
            self.stats.reject("no_marker")
            return OracleSample(t=t, pose=None, valid=False, reason="no_marker")
        self._track_hint = det.centre_px

        if (self.cfg.min_corner_sharpness > 0 and math.isfinite(det.sharpness)
                and det.sharpness < self.cfg.min_corner_sharpness):
            self.stats.reject("blurred")
            return OracleSample(t=t, pose=None, valid=False, reason="blurred",
                                sharpness=det.sharpness, detection=det)

        if self.cfg.mode == "pnp":
            sample = self._measure_pnp(t, det)
        elif self.cfg.mode == "homography":
            sample = self._measure_homography(t, det)
        else:
            raise ValueError(f"unknown oracle mode {self.cfg.mode!r}")

        if sample.valid and self._window.maxlen and self._window.maxlen > 1:
            sample = self._smooth(sample)
        if sample.valid:
            self.stats.valid += 1
        else:
            self.stats.reject(sample.reason or "invalid")
        return sample

    def _measure_pnp(self, t: float, det: MarkerDetection) -> OracleSample:
        if not det.has_pose:
            return OracleSample(t=t, pose=None, valid=False, reason="pnp_failed",
                                detection=det)
        if (math.isfinite(det.reprojection_px)
                and det.reprojection_px > self.cfg.max_reprojection_px):
            return OracleSample(t=t, pose=None, valid=False, reason="high_reprojection",
                                reprojection_px=det.reprojection_px, detection=det)

        R_fm, t_fm = self.plane.marker_pose_to_floor(det.rvec, det.tvec)
        # The marker's x-axis projected onto the floor gives the heading. If the
        # marker is tilted the projection shortens but the direction is right,
        # which is the behaviour we want on a robot whose chassis rocks.
        theta = math.atan2(float(R_fm[1, 0]), float(R_fm[0, 0]))
        marker_pose = (float(t_fm[0]), float(t_fm[1]), wrap_angle(theta))
        height_residual = float(t_fm[2]) - float(self.marker_cfg.height_cm)

        robot = se2_compose(marker_pose, se2_inverse(*self.mount))
        return OracleSample(
            t=t, pose=Pose2D(*robot), valid=True,
            reprojection_px=det.reprojection_px, sharpness=det.sharpness,
            height_residual_cm=height_residual,
            sigma_cm=self._sigma_estimate(det), detection=det)

    def _measure_homography(self, t: float, det: MarkerDetection) -> OracleSample:
        z = float(self.marker_cfg.height_cm)
        pts = self.plane.pixel_to_plane(det.corners, z_cm=z)
        if not np.all(np.isfinite(pts)):
            return OracleSample(t=t, pose=None, valid=False, reason="ray_miss",
                                detection=det)
        centre = pts[:, :2].mean(axis=0)
        # Corner order is (top-left, top-right, bottom-right, bottom-left) in the
        # marker frame, so the +x axis runs from the left edge midpoint to the
        # right edge midpoint.
        x_axis = ((pts[1, :2] + pts[2, :2]) - (pts[0, :2] + pts[3, :2])) / 2.0
        theta = math.atan2(float(x_axis[1]), float(x_axis[0]))

        # Side-length consistency doubles as a self-check on the height
        # assumption: if the projected square is the wrong size, the assumed
        # marker height (or the calibration) is wrong.
        sides = np.linalg.norm(pts[:, :2] - np.roll(pts[:, :2], -1, axis=0), axis=1)
        side_err = float(np.mean(sides)) - float(self.marker_cfg.size_cm)
        if abs(side_err) > 0.25 * self.marker_cfg.size_cm:
            return OracleSample(t=t, pose=None, valid=False, reason="bad_scale",
                                detection=det)

        marker_pose = (float(centre[0]), float(centre[1]), wrap_angle(theta))
        robot = se2_compose(marker_pose, se2_inverse(*self.mount))
        return OracleSample(
            t=t, pose=Pose2D(*robot), valid=True,
            reprojection_px=det.reprojection_px, sharpness=det.sharpness,
            height_residual_cm=side_err, sigma_cm=self._sigma_estimate(det),
            detection=det)

    def _sigma_estimate(self, det: MarkerDetection) -> float:
        """Rough 1-sigma position uncertainty in cm from corner-localisation error.

        Corner noise of ``e`` pixels averaged over four corners gives roughly
        ``e / 2`` pixels of centroid noise; scaling by the metric resolution at
        the marker plane converts that to centimetres. Approximate, but it puts
        the right order of magnitude next to every sample and makes an
        unreasonable measurement obvious.
        """
        e_px = det.reprojection_px if math.isfinite(det.reprojection_px) else 0.3
        return float(max(e_px, 0.1) * 0.5 * self._scale_cm_per_px)

    def _smooth(self, sample: OracleSample) -> OracleSample:
        assert sample.pose is not None
        self._window.append(sample.pose.as_tuple())
        arr = np.asarray(self._window, dtype=float)
        x = float(arr[:, 0].mean())
        y = float(arr[:, 1].mean())
        # Circular mean so a window straddling +/- pi does not average to zero.
        th = float(math.atan2(float(np.sin(arr[:, 2]).mean()),
                              float(np.cos(arr[:, 2]).mean())))
        sample.pose = Pose2D(x, y, wrap_angle(th))
        return sample

    # -------------------------------------------------------------- stream

    def process(self, frames: Iterable[Tuple[float, np.ndarray]]) -> List[OracleSample]:
        """Measure a sequence of ``(timestamp, frame)`` pairs."""
        return [self.measure(frame, t) for t, frame in frames]

    def to_trajectory(self, samples: Sequence[OracleSample],
                      meta: Optional[Dict] = None) -> Trajectory:
        """Collect valid samples into a trajectory, dropping rejected frames.

        Rejected frames are *dropped*, never interpolated over silently. A gap
        in the oracle record is information: the metrics layer checks coverage
        and invalidates a run whose oracle lost the marker for too long.
        """
        timed = [s.as_timed_pose() for s in samples]
        timed = [s for s in timed if s is not None]
        info = dict(meta or {})
        info.update(self.stats.to_dict())
        info["mode"] = self.cfg.mode
        return Trajectory.from_timed_poses(timed, source="camera", frame="floor",
                                           meta=info)

    def largest_gap_s(self, samples: Sequence[OracleSample]) -> float:
        """Longest interval with no valid measurement - the marker-loss metric."""
        ts = [s.t for s in samples if s.valid]
        if len(ts) < 2:
            return float("inf") if len(ts) < 1 else 0.0
        return float(np.max(np.diff(np.asarray(ts, dtype=float))))
