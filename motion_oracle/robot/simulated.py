"""Simulated backend: the differential-drive plant plus a synthetic camera.

Runs in virtual time, so a 12-second maneuver completes in well under a second
and a 500-run study is a coffee break rather than a weekend. The plant is
stepped at ``robot.sim_rate_hz`` and odometry and camera samples are emitted at
their own configured rates, exactly as they would arrive over a real transport.

This backend is also the only one that can report ``true_pose()``. That makes it
the reference against which the *camera oracle itself* is validated: on hardware
the oracle is the best truth available, but here we know the answer exactly, so
the oracle's own error can be measured rather than assumed.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import Config
from ..sim.diffdrive import DifferentialDriveRobot
from ..sim.synthetic_camera import SyntheticOverheadCamera
from ..types import Pose2D, TimedPose
from ..vision.ground_plane import GroundPlane
from .interface import RobotBackend, RobotSnapshot


class SimulatedBackend(RobotBackend):
    """In-process simulator with synthetic overhead frames."""

    name = "sim"
    provides_truth = True

    def __init__(self, config: Config, seed: Optional[int] = None,
                 render_camera: bool = True,
                 true_ground_plane: Optional[GroundPlane] = None,
                 start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.cfg = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.render_camera = bool(render_camera)
        self.start_pose = tuple(start_pose)
        self.robot = DifferentialDriveRobot(config, self.rng, start_pose=self.start_pose)
        self.camera: Optional[SyntheticOverheadCamera] = None
        if self.render_camera:
            self.camera = SyntheticOverheadCamera(
                config.camera, config.marker,
                ground_plane=true_ground_plane, rng=self.rng)

        self._odom_period = 1.0 / float(config.odometry.rate_hz)
        self._cam_period = 1.0 / float(config.camera.rate_hz)
        self._next_odom = 0.0
        self._next_cam = 0.0
        self._odom_log: List[TimedPose] = []
        self._truth_log: List[TimedPose] = []
        self._frames: List[Tuple[float, np.ndarray]] = []
        self._pending_frame: Tuple[Optional[float], Optional[np.ndarray]] = (None, None)
        self._cmd = (0.0, 0.0)
        self._connected = False

    # ---------------------------------------------------------- lifecycle

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    # ------------------------------------------------------------- clock

    def now(self) -> float:
        return float(self.robot.state.t)

    def spin(self, duration_s: float) -> None:
        """Step the plant for ``duration_s`` of virtual time, emitting samples."""
        if duration_s <= 0:
            return
        end = self.robot.state.t + float(duration_s)
        dt = self.robot.dt
        while self.robot.state.t < end - 1e-12:
            step = min(dt, end - self.robot.state.t)
            self.robot.step(step)
            t = self.robot.state.t
            if t >= self._next_odom - 1e-12:
                self._emit_odometry(t)
                self._next_odom = t + self._odom_period
            if t >= self._next_cam - 1e-12:
                self._emit_frame(t)
                self._next_cam = t + self._cam_period

    def _emit_odometry(self, t: float) -> None:
        s = self.robot.state
        # Odometry arrives one publish latency after the state it describes.
        self._odom_log.append(TimedPose(t + self.cfg.odometry.publish_latency_s,
                                        s.odom_pose()))
        self._truth_log.append(TimedPose(t, s.true_pose()))

    def _emit_frame(self, t: float) -> None:
        if self.camera is None:
            return
        s = self.robot.state
        # Body twist at this instant, for the motion-blur model.
        v = 0.5 * (s.omega_l * self.robot.r_left_cm + s.omega_r * self.robot.r_right_cm)
        w = ((s.omega_r * self.robot.r_right_cm - s.omega_l * self.robot.r_left_cm)
             / self.robot.track_cm)
        stamp, frame = self.camera.render((s.x, s.y, s.theta), t, body_twist=(v, w))
        if stamp is None or frame is None:
            return
        self._frames.append((stamp, frame))
        self._pending_frame = (stamp, frame)

    # ------------------------------------------------------------ control

    def send_twist(self, v_cm_s: float, w_rad_s: float) -> None:
        self._cmd = (float(v_cm_s), float(w_rad_s))
        self.robot.command(v_cm_s, w_rad_s)

    # ------------------------------------------------------------ sensing

    def snapshot(self) -> RobotSnapshot:
        s = self.robot.state
        v = 0.5 * (s.omega_l + s.omega_r) * self.robot.r_nom_cm
        w = ((s.omega_r - s.omega_l) * self.robot.r_nom_cm) / self.robot.track_nom_cm
        return RobotSnapshot(t=s.t, odom=s.odom_pose(), v=v, w=w,
                             odom_distance_cm=self.robot.odom_distance_cm,
                             odom_rotation_rad=self.robot.odom_rotation_rad)

    def reset_odometry(self) -> None:
        self.robot.reset_odometry_counters()

    def true_pose(self) -> Optional[Pose2D]:
        return self.robot.state.true_pose()

    def place(self, pose: Tuple[float, float, float]) -> bool:
        """Teleport to ``pose`` and clear the transient state.

        Equivalent to an operator lifting the robot onto its mark between runs.
        Wheel speeds, controller integrators and odometry are all zeroed, so a
        run never inherits momentum from the one before it - which on real
        hardware is what the settle period is for.
        """
        s = self.robot.state
        s.x, s.y, s.theta = float(pose[0]), float(pose[1]), float(pose[2])
        s.omega_l = s.omega_r = 0.0
        s.odom_x = s.odom_y = s.odom_theta = 0.0
        self.robot._i_l = self.robot._i_r = 0.0
        self.robot._e_l_prev = self.robot._e_r_prev = 0.0
        self.robot._u_l = self.robot._u_r = 0.0
        self.robot.reset_odometry_counters()
        self.send_twist(0.0, 0.0)
        self.clear_logs()
        return True

    # ------------------------------------------------------------- camera

    def owns_camera(self) -> bool:
        return self.camera is not None

    def grab_frame(self):
        frame = self._pending_frame
        self._pending_frame = (None, None)
        return frame

    def drain_frames(self) -> List[Tuple[float, np.ndarray]]:
        """Take every frame captured since the last drain."""
        out = self._frames
        self._frames = []
        return out

    # -------------------------------------------------------------- logs

    def drain_odometry(self) -> List[TimedPose]:
        out = self._odom_log
        self._odom_log = []
        return out

    def drain_truth(self) -> List[TimedPose]:
        out = self._truth_log
        self._truth_log = []
        return out

    def clear_logs(self) -> None:
        self._odom_log = []
        self._truth_log = []
        self._frames = []
        self._pending_frame = (None, None)

    # ------------------------------------------------------------ metadata

    def describe(self) -> Dict[str, object]:
        info = super().describe()
        info.update(self.robot.describe())
        info["seed"] = self.seed
        info["fault"] = self.cfg.fault.describe()
        info["render_camera"] = self.render_camera
        return info
