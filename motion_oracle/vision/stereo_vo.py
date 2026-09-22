"""Stereo visual odometry: a second, independent measurement source.

The overhead oracle is independent of the robot's wheels but it is a single
instrument, and a single instrument cannot detect its own systematic error. A
stereo camera carried *by the robot* provides a second opinion that shares
nothing with the first: different optics, different mounting, different failure
modes, and an error that accumulates along the path rather than being fixed in
the room.

What it is good for, and what it is not
---------------------------------------
Stereo VO drifts - error grows with distance travelled, because each frame-to-
frame pose is composed onto the last. It will never beat a calibrated overhead
camera for absolute position. That is fine, because it is not being used for
absolute position. It is used for two things the overhead camera cannot do
alone:

*   **Cross-validation.** Over a short window, VO gives an independent estimate
    of *incremental* motion. If the overhead oracle and the stereo VO agree on
    how far the robot moved between two instants, a systematic error in the
    overhead calibration would have to be matched by an unrelated error in the
    stereo rig. Agreement is therefore real evidence.
*   **Coverage outside the arena.** A maneuver that leaves the overhead camera's
    footprint is void as far as the oracle is concerned. VO keeps measuring.

Pipeline
--------
ORB features in the left image, matched across the stereo pair to get 3-D points
by triangulation, then matched to the next frame's left image and solved with
``solvePnPRansac``. Scale comes from the stereo baseline, so there is no scale
ambiguity - the single most useful property of stereo over monocular VO for a
metrology application.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..geometry import se2_compose, wrap_angle
from ..types import Pose2D, TimedPose, Trajectory


@dataclass
class StereoFrame:
    """A rectified stereo pair with a timestamp."""

    t: float
    left: np.ndarray
    right: np.ndarray


@dataclass
class VoStep:
    """One frame-to-frame motion estimate."""

    t: float
    dx_cm: float
    dy_cm: float
    dtheta_rad: float
    inliers: int
    matches: int
    ok: bool
    reason: str = ""


@dataclass
class VoStats:
    """Health of a visual-odometry run - reported, never silently ignored."""

    frames: int = 0
    tracked: int = 0
    failed: Dict[str, int] = field(default_factory=dict)
    mean_inliers: float = 0.0

    def fail(self, reason: str) -> None:
        self.failed[reason] = self.failed.get(reason, 0) + 1

    @property
    def track_fraction(self) -> float:
        return self.tracked / self.frames if self.frames else 0.0

    def summary(self) -> str:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(self.failed.items()))
        return (f"stereo VO: tracked {self.tracked}/{self.frames} frames "
                f"({100 * self.track_fraction:.1f}%), "
                f"mean {self.mean_inliers:.0f} inliers"
                + (f" [lost: {detail}]" if detail else ""))

    def to_dict(self) -> Dict:
        return {"frames": self.frames, "tracked": self.tracked,
                "track_fraction": self.track_fraction,
                "mean_inliers": self.mean_inliers, "failed": dict(self.failed)}


class StereoVisualOdometry:
    """Frame-to-frame stereo VO, reported as a planar trajectory."""

    def __init__(self, config, start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.cfg = config
        self.K = np.array([[config.fx, 0.0, config.cx],
                           [0.0, config.fy, config.cy],
                           [0.0, 0.0, 1.0]], dtype=np.float64)
        self.baseline_cm = float(config.baseline_cm)
        self.pose = tuple(start_pose)
        self.stats = VoStats()
        self.steps: List[VoStep] = []
        self._samples: List[TimedPose] = [TimedPose(0.0, Pose2D(*start_pose))]
        self._prev: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

        self._orb = cv2.ORB_create(nfeatures=int(config.max_features),
                                   scaleFactor=1.2, nlevels=8, edgeThreshold=21)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._inlier_counts: List[int] = []

    # ------------------------------------------------------------- stereo

    def _triangulate(self, left: np.ndarray, right: np.ndarray):
        """Keypoints in the left image with their 3-D positions in the camera frame.

        Matching is restricted to the same image row within a tolerance, which is
        what rectification buys: a match off the epipolar line is wrong by
        construction and is cheaper to reject than to triangulate.
        """
        kp_l, des_l = self._orb.detectAndCompute(left, None)
        kp_r, des_r = self._orb.detectAndCompute(right, None)
        if des_l is None or des_r is None or len(kp_l) < 8 or len(kp_r) < 8:
            return None, None, None

        matches = self._matcher.match(des_l, des_r)
        pts_l, pts_3d, keep = [], [], []
        fx, fy = self.cfg.fx, self.cfg.fy
        cx, cy = self.cfg.cx, self.cfg.cy
        for m in matches:
            p_l = kp_l[m.queryIdx].pt
            p_r = kp_r[m.trainIdx].pt
            if abs(p_l[1] - p_r[1]) > 2.0:           # off the epipolar line
                continue
            disparity = p_l[0] - p_r[0]
            if disparity < 1.0:                       # too far away to trust
                continue
            z = fx * self.baseline_cm / disparity
            if not (5.0 < z < 600.0):                 # outside a plausible range
                continue
            x = (p_l[0] - cx) * z / fx
            y = (p_l[1] - cy) * z / fy
            pts_l.append(p_l)
            pts_3d.append((x, y, z))
            keep.append(m.queryIdx)
        if len(pts_3d) < 8:
            return None, None, None
        return (np.asarray(pts_l, dtype=np.float64),
                np.asarray(pts_3d, dtype=np.float64),
                des_l[np.asarray(keep, dtype=int)])

    # -------------------------------------------------------------- update

    def update(self, frame: StereoFrame) -> VoStep:
        """Process one stereo pair and extend the trajectory."""
        self.stats.frames += 1
        pts_l, pts_3d, des = self._triangulate(frame.left, frame.right)
        if pts_3d is None:
            self.stats.fail("no_stereo_points")
            step = VoStep(frame.t, 0.0, 0.0, 0.0, 0, 0, False, "no_stereo_points")
            self.steps.append(step)
            self._prev = None
            return step

        if self._prev is None:
            self._prev = (pts_l, pts_3d, des)
            self.stats.fail("first_frame")
            step = VoStep(frame.t, 0.0, 0.0, 0.0, 0, len(pts_3d), False, "first_frame")
            self.steps.append(step)
            return step

        prev_l, prev_3d, prev_des = self._prev
        matches = self._matcher.match(prev_des, des)
        if len(matches) < self.cfg.min_inliers:
            self.stats.fail("too_few_matches")
            self._prev = (pts_l, pts_3d, des)
            step = VoStep(frame.t, 0.0, 0.0, 0.0, 0, len(matches), False,
                          "too_few_matches")
            self.steps.append(step)
            return step

        object_points = np.asarray([prev_3d[m.queryIdx] for m in matches],
                                   dtype=np.float64)
        image_points = np.asarray([pts_l[m.trainIdx] for m in matches],
                                  dtype=np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points.reshape(-1, 1, 3), image_points.reshape(-1, 1, 2),
            self.K, None, reprojectionError=float(self.cfg.ransac_reproj_px),
            iterationsCount=200, flags=cv2.SOLVEPNP_ITERATIVE)
        n_in = 0 if inliers is None else int(len(inliers))
        if not ok or n_in < self.cfg.min_inliers:
            self.stats.fail("ransac_failed")
            self._prev = (pts_l, pts_3d, des)
            step = VoStep(frame.t, 0.0, 0.0, 0.0, n_in, len(matches), False,
                          "ransac_failed")
            self.steps.append(step)
            return step

        dx, dy, dtheta = self._to_planar(rvec, tvec)
        self.pose = se2_compose(self.pose, (dx, dy, dtheta))
        self._samples.append(TimedPose(frame.t, Pose2D(*self.pose)))
        self._prev = (pts_l, pts_3d, des)
        self.stats.tracked += 1
        self._inlier_counts.append(n_in)
        self.stats.mean_inliers = float(np.mean(self._inlier_counts))
        step = VoStep(frame.t, dx, dy, dtheta, n_in, len(matches), True)
        self.steps.append(step)
        return step

    def _to_planar(self, rvec, tvec) -> Tuple[float, float, float]:
        """Project a 6-DoF camera motion onto the floor plane.

        The camera looks forward with OpenCV axes (x right, y down, z forward),
        and ``solvePnP`` returns the transform taking *previous* camera points
        into the *current* camera frame - which is the inverse of the motion.
        Robot forward is camera +z and robot left is camera -x, and the yaw the
        robot performed is a rotation about the camera's y axis.
        """
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
        t = np.asarray(tvec, dtype=float).reshape(3)
        # Invert: motion of the camera, expressed in the previous camera frame.
        motion = -R.T @ t
        forward = float(motion[2])
        left = float(-motion[0])
        yaw = float(math.atan2(R[0, 2], R[2, 2]))
        return forward, left, wrap_angle(yaw)

    # ------------------------------------------------------------- output

    def trajectory(self) -> Trajectory:
        return Trajectory.from_timed_poses(
            self._samples, source="stereo_vo", frame="robot_start",
            meta=self.stats.to_dict())

    def distance_travelled_cm(self) -> float:
        return float(sum(math.hypot(s.dx_cm, s.dy_cm) for s in self.steps if s.ok))

    def rotation_rad(self) -> float:
        return float(sum(s.dtheta_rad for s in self.steps if s.ok))


def cross_validate(overhead: Trajectory, stereo: Trajectory,
                   window_s: float = 1.0) -> Dict[str, float]:
    """Compare incremental motion between the two independent sources.

    Both are reduced to displacement over fixed time windows and compared. The
    comparison is deliberately *incremental*: stereo VO drifts, so comparing
    absolute positions would simply measure that drift. What is being tested
    here is whether the two instruments agree about how far the robot moved
    between two instants, which is what would expose a scale error in either.
    """
    if len(overhead) < 4 or len(stereo) < 4:
        return {"n_windows": 0}
    t0 = max(float(overhead.t[0]), float(stereo.t[0]))
    t1 = min(float(overhead.t[-1]), float(stereo.t[-1]))
    if t1 - t0 < 2 * window_s:
        return {"n_windows": 0}

    edges = np.arange(t0, t1, window_s)
    d_over, d_stereo, d_yaw_over, d_yaw_stereo = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        o = overhead.resample([a, b])
        s = stereo.resample([a, b])
        d_over.append(math.hypot(o.x[1] - o.x[0], o.y[1] - o.y[0]))
        d_stereo.append(math.hypot(s.x[1] - s.x[0], s.y[1] - s.y[0]))
        d_yaw_over.append(float(wrap_angle(o.theta[1] - o.theta[0])))
        d_yaw_stereo.append(float(wrap_angle(s.theta[1] - s.theta[0])))

    a = np.asarray(d_over)
    b = np.asarray(d_stereo)
    moving = a > 1.0                      # windows where the robot actually moved
    out: Dict[str, float] = {"n_windows": int(len(a)), "n_moving": int(moving.sum())}
    if moving.sum() >= 2:
        diff = b[moving] - a[moving]
        out["displacement_bias_cm"] = float(diff.mean())
        out["displacement_rms_cm"] = float(np.sqrt(np.mean(diff ** 2)))
        # A consistent ratio away from 1.0 is a scale error in one of the two
        # instruments, which is exactly what a single instrument cannot detect.
        out["scale_ratio"] = float(np.sum(b[moving]) / np.sum(a[moving]))
    yaw_diff = np.degrees(np.asarray(d_yaw_stereo) - np.asarray(d_yaw_over))
    out["yaw_bias_deg"] = float(yaw_diff.mean())
    out["yaw_rms_deg"] = float(np.sqrt(np.mean(yaw_diff ** 2)))
    return out
