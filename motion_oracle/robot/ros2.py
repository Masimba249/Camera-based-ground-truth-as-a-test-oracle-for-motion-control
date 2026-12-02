"""ROS 2 backend: ``geometry_msgs/Twist`` out, ``nav_msgs/Odometry`` in.

Imports of ``rclpy`` are deferred to :meth:`connect` so that the rest of the
package - and the whole test suite - works on a machine with no ROS 2 at all.
That is deliberate: the statistics and the oracle are not ROS problems, and
making them depend on a sourced workspace would put them out of reach of CI.

Unit boundary
-------------
ROS is metres and this project is centimetres. The conversion happens here and
nowhere else.

Clock
-----
Timestamps come from the ROS clock (``use_sim_time`` honoured automatically),
and the message header stamp is used in preference to arrival time, because
arrival time folds the transport delay into the measurement.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, List, Optional, Tuple

from ..types import Pose2D, TimedPose
from .interface import BackendError, RobotBackend, RobotSnapshot

CM_PER_M = 100.0


class Ros2Backend(RobotBackend):
    """Drives a ROS 2 robot over ``/cmd_vel`` and listens on ``/odom``."""

    name = "ros2"
    provides_truth = False

    def __init__(self, config, cmd_topic: str = "/cmd_vel", odom_topic: str = "/odom",
                 node_name: str = "motion_oracle_runner", connect_timeout_s: float = 10.0,
                 qos_depth: int = 10, use_sim_time: bool = False):
        self.cfg = config
        self.cmd_topic = cmd_topic
        self.odom_topic = odom_topic
        self.node_name = node_name
        self.connect_timeout_s = float(connect_timeout_s)
        self.qos_depth = int(qos_depth)
        self.use_sim_time = bool(use_sim_time)

        self._rclpy = None
        self._node = None
        self._pub = None
        self._sub = None
        self._executor = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: Optional[RobotSnapshot] = None
        self._odom_log: List[TimedPose] = []
        self._origin: Optional[Tuple[float, float, float]] = None
        self._distance_cm = 0.0
        self._rotation_rad = 0.0
        self._last_xy: Optional[Tuple[float, float]] = None
        self._last_theta: Optional[float] = None

    # ---------------------------------------------------------- lifecycle

    def connect(self) -> None:
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from geometry_msgs.msg import Twist
            from nav_msgs.msg import Odometry
        except ImportError as exc:  # pragma: no cover - needs a ROS 2 install
            raise BackendError(
                "the ros2 backend needs rclpy, geometry_msgs and nav_msgs. "
                "Source your ROS 2 workspace, or use --backend sim."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        overrides = []
        if self.use_sim_time:
            from rclpy.parameter import Parameter
            overrides.append(Parameter("use_sim_time", Parameter.Type.BOOL, True))
        self._node = rclpy.create_node(self.node_name, parameter_overrides=overrides)
        self._pub = self._node.create_publisher(Twist, self.cmd_topic, self.qos_depth)
        self._sub = self._node.create_subscription(
            Odometry, self.odom_topic, self._on_odom, self.qos_depth)

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

        # Wall time on purpose: under use_sim_time the ROS clock reads zero
        # until /clock arrives, and a timeout measured on it would never fire.
        deadline = time.monotonic() + self.connect_timeout_s
        while self._latest is None:
            if time.monotonic() > deadline:
                raise BackendError(
                    f"no message on {self.odom_topic} within {self.connect_timeout_s:.0f} s; "
                    "is the robot running and the topic name right?")
            self.spin(0.05)

    def close(self) -> None:
        try:
            if self._pub is not None:
                self.stop()
        finally:
            if self._executor is not None:
                self._executor.shutdown()
            if self._node is not None:
                self._node.destroy_node()
            if self._rclpy is not None and self._rclpy.ok():
                self._rclpy.shutdown()
            self._node = self._pub = self._sub = self._executor = None

    # ------------------------------------------------------------- clock

    def now(self) -> float:
        if self._node is None:
            raise BackendError("backend is not connected")
        return float(self._node.get_clock().now().nanoseconds) * 1e-9

    def spin(self, duration_s: float) -> None:
        """Wait in real time; the executor thread services callbacks meanwhile."""
        if duration_s > 0:
            time.sleep(float(duration_s))

    # ------------------------------------------------------------ control

    def send_twist(self, v_cm_s: float, w_rad_s: float) -> None:
        if self._pub is None:
            raise BackendError("backend is not connected")
        from geometry_msgs.msg import Twist
        msg = Twist()
        msg.linear.x = float(v_cm_s) / CM_PER_M
        msg.angular.z = float(w_rad_s)
        self._pub.publish(msg)

    # ------------------------------------------------------------ sensing

    def _on_odom(self, msg) -> None:
        stamp = msg.header.stamp
        t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        if t <= 0.0:                      # some drivers leave the stamp empty
            t = self.now()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                           1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        x_cm, y_cm = p.x * CM_PER_M, p.y * CM_PER_M

        with self._lock:
            if self._origin is None:
                self._origin = (x_cm, y_cm, theta)
            # Re-express in the epoch frame set by the last reset_odometry().
            ox, oy, oth = self._origin
            c, s = math.cos(-oth), math.sin(-oth)
            dx, dy = x_cm - ox, y_cm - oy
            rx, ry = c * dx - s * dy, s * dx + c * dy
            rtheta = math.atan2(math.sin(theta - oth), math.cos(theta - oth))

            if self._last_xy is not None:
                self._distance_cm += math.hypot(rx - self._last_xy[0], ry - self._last_xy[1])
            if self._last_theta is not None:
                self._rotation_rad += math.atan2(math.sin(rtheta - self._last_theta),
                                                 math.cos(rtheta - self._last_theta))
            self._last_xy = (rx, ry)
            self._last_theta = rtheta

            snap = RobotSnapshot(
                t=t, odom=Pose2D(rx, ry, rtheta),
                v=float(msg.twist.twist.linear.x) * CM_PER_M,
                w=float(msg.twist.twist.angular.z),
                odom_distance_cm=self._distance_cm,
                odom_rotation_rad=self._rotation_rad)
            self._latest = snap
            self._odom_log.append(TimedPose(t, snap.odom))

    def snapshot(self) -> RobotSnapshot:
        with self._lock:
            if self._latest is None:
                raise BackendError(f"no odometry received yet on {self.odom_topic}")
            return self._latest

    def reset_odometry(self) -> None:
        """Start a new odometry epoch at the current pose.

        Deliberately *not* a call to a robot-side reset service: those are
        vendor specific, and re-zeroing on our side keeps the backend portable
        and keeps the robot's own state untouched between runs.
        """
        with self._lock:
            self._origin = None
            self._last_xy = None
            self._last_theta = None
            self._distance_cm = 0.0
            self._rotation_rad = 0.0
            self._latest = None
            self._odom_log = []
        # The runner asks for a snapshot straight after this call. Wait for
        # the first message of the new epoch rather than letting that race the
        # next odometry message (a 50 Hz topic leaves a 20 ms window).
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest is not None:
                    return
            time.sleep(0.002)
        raise BackendError(f"no odometry on {self.odom_topic} within 2 s of a reset")

    def drain_odometry(self) -> List[TimedPose]:
        with self._lock:
            out = self._odom_log
            self._odom_log = []
            return out

    # ------------------------------------------------------------ metadata

    def describe(self) -> Dict[str, object]:
        info = super().describe()
        info.update({"cmd_topic": self.cmd_topic, "odom_topic": self.odom_topic,
                     "node": self.node_name, "use_sim_time": self.use_sim_time})
        return info
