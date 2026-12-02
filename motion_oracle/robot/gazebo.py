"""Gazebo backend: the ROS 2 backend plus what only a simulator can do.

Gazebo talks to the robot over exactly the same ``/cmd_vel`` and ``/odom``
topics as hardware does, so this is a thin subclass of
:class:`~motion_oracle.robot.ros2.Ros2Backend`. It adds three things:

* **Simulation time.** Every stamp coming out of Gazebo is simulation time, and
  Gazebo with a rendering camera often runs slower than real time. Waiting on
  the wall clock would let the runner's timing drift away from the data, so
  this backend waits on ``/clock`` instead.
* **Placement.** Between runs the robot is teleported onto the maneuver's
  start mark through the world's ``set_pose`` service, which is what an
  operator does by hand on the bench.
* **Ground truth.** Gazebo knows where the robot really is, published on
  ``/ground_truth/odom``. That is the reference the camera oracle itself is
  checked against - the "camera vs truth" track that hardware can only
  approximate with a tape measure.

Floor frame == Gazebo world frame, in metres; the conversion to centimetres
happens here, as it does in the parent class.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple

from ..types import Pose2D, TimedPose
from .interface import BackendError
from .ros2 import CM_PER_M, Ros2Backend


class GazeboBackend(Ros2Backend):
    """Drives the simulated UGV in Gazebo (gz sim, Harmonic or later)."""

    name = "gazebo"
    provides_truth = True

    def __init__(self, config, world_name: str = "oracle_arena", model_name: str = "ugv",
                 truth_topic: str = "/ground_truth/odom", spawn_height_m: float = 0.002,
                 placement_settle_s: float = 0.5, **kwargs):
        kwargs.setdefault("use_sim_time", True)
        kwargs.setdefault("node_name", "motion_oracle_gazebo_runner")
        super().__init__(config, **kwargs)
        self.world_name = world_name
        self.model_name = model_name
        self.truth_topic = truth_topic
        self.spawn_height_m = float(spawn_height_m)
        self.placement_settle_s = float(placement_settle_s)
        self._truth_sub = None
        self._truth_log: List[TimedPose] = []
        self._truth_latest: Optional[Pose2D] = None

    # ---------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if shutil.which("gz") is None:
            raise BackendError("the gazebo backend needs the 'gz' command (Gazebo Harmonic)")
        super().connect()
        from nav_msgs.msg import Odometry
        self._truth_sub = self._node.create_subscription(
            Odometry, self.truth_topic, self._on_truth, self.qos_depth)

    # ------------------------------------------------------------- clock

    def spin(self, duration_s: float) -> None:
        """Wait ``duration_s`` of *simulation* time.

        Capped in wall time so a paused or crashed simulator cannot hang the
        suite; the runner re-reads :meth:`now` and copes with a short wait.
        """
        if duration_s <= 0:
            return
        target = self.now() + float(duration_s)
        wall_deadline = time.monotonic() + max(5.0, 20.0 * float(duration_s))
        while self.now() < target and time.monotonic() < wall_deadline:
            time.sleep(min(0.005, float(duration_s)))

    # ---------------------------------------------------------- placement

    def place(self, pose: Tuple[float, float, float]) -> bool:
        """Teleport the robot onto ``pose`` (cm, cm, rad in the floor frame)."""
        self.stop()
        x_m, y_m = float(pose[0]) / CM_PER_M, float(pose[1]) / CM_PER_M
        half = 0.5 * float(pose[2])
        request = (f'name: "{self.model_name}", '
                   f"position: {{x: {x_m:.6f}, y: {y_m:.6f}, z: {self.spawn_height_m:.6f}}}, "
                   f"orientation: {{x: 0, y: 0, z: {math.sin(half):.9f}, "
                   f"w: {math.cos(half):.9f}}}")
        cmd = ["gz", "service", "-s", f"/world/{self.world_name}/set_pose",
               "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
               "--timeout", "3000", "--req", request]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if out.returncode != 0 or "data: true" not in out.stdout:
            return False
        self.stop()
        self.spin(self.placement_settle_s)
        # The service returns before the pose is applied and bridged back, so
        # truth received until now can still show the previous run's end.
        with self._lock:
            self._truth_log = []
        return True

    # ------------------------------------------------------------- truth

    def _on_truth(self, msg) -> None:
        stamp = msg.header.stamp
        t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        if t <= 0.0:
            t = self.now()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                           1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        pose = Pose2D(p.x * CM_PER_M, p.y * CM_PER_M, theta)
        with self._lock:
            self._truth_latest = pose
            self._truth_log.append(TimedPose(t, pose))

    def true_pose(self) -> Optional[Pose2D]:
        with self._lock:
            return self._truth_latest

    def drain_truth(self) -> List[TimedPose]:
        with self._lock:
            out = self._truth_log
            self._truth_log = []
            return out

    def reset_odometry(self) -> None:
        super().reset_odometry()
        with self._lock:
            self._truth_log = []

    # ------------------------------------------------------------ metadata

    def describe(self) -> Dict[str, object]:
        info = super().describe()
        info.update({"world": self.world_name, "model": self.model_name,
                     "truth_topic": self.truth_topic})
        return info
