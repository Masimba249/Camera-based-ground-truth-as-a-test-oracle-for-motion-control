"""Publish overhead-camera ground truth as a ROS 2 topic.

Subscribes to a camera image, measures the robot's marker with the same
:class:`~motion_oracle.vision.oracle.OverheadOracle` used everywhere else, and
publishes the result on ``/ground_truth/pose`` and ``/ground_truth/odom``.

Why publish it at all, when the acceptance suite measures directly? Because it
makes the oracle available to everything else in the system: rviz overlays for a
human watching a run, rosbag recordings for post-hoc analysis, and localisation
or controller development that wants a reference it can trust. The suite does
not need this node; people do.

The published pose is *not* fed back to the robot. Nothing in this package closes
a loop around the oracle - a reference that the controller can use is no longer
an independent measurement of that controller.
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Quaternion
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32

CM_PER_M = 100.0


def _yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(0.5 * yaw)
    q.w = math.cos(0.5 * yaw)
    return q


class OracleNode(Node):
    """Turns camera frames into a ground-truth pose topic."""

    def __init__(self):
        super().__init__("motion_oracle")

        self.declare_parameter("image_topic", "/overhead/image_raw")
        self.declare_parameter("config", "")
        self.declare_parameter("ground_plane", "")
        self.declare_parameter("frame_id", "floor")
        self.declare_parameter("child_frame_id", "base_link")
        self.declare_parameter("publish_tf", False)
        self.declare_parameter("use_header_stamp", True)

        image_topic = self.get_parameter("image_topic").value
        config_path = self.get_parameter("config").value or None
        plane_path = self.get_parameter("ground_plane").value or None
        self.frame_id = self.get_parameter("frame_id").value
        self.child_frame_id = self.get_parameter("child_frame_id").value
        self.use_header_stamp = bool(self.get_parameter("use_header_stamp").value)

        try:
            from motion_oracle.config import Config
            from motion_oracle.vision.ground_plane import GroundPlane
            from motion_oracle.vision.oracle import OverheadOracle
        except ImportError as exc:
            self.get_logger().fatal(
                f"cannot import motion_oracle ({exc}). Install it with "
                "'pip install -e .' from the repository root, or add the "
                "repository to PYTHONPATH.")
            raise

        self.cfg = Config.load(config_path)
        if plane_path:
            self.plane = GroundPlane.load(plane_path)
            self.get_logger().info(f"ground plane loaded from {plane_path}")
        else:
            self.plane = GroundPlane.from_config(self.cfg.camera)
            self.get_logger().warning(
                "no ground_plane parameter given, so the nominal mounting "
                "geometry from the config is being used. On real hardware this "
                "is almost certainly wrong - run calibrate-ground-plane. A "
                "0.5 deg tilt error costs about 2 cm of position error.")

        self.oracle = OverheadOracle(self.plane, self.cfg.marker, self.cfg.oracle,
                                     self.cfg.camera)

        try:
            from cv_bridge import CvBridge
            self.bridge = CvBridge()
        except ImportError:
            self.bridge = None
            self.get_logger().warning(
                "cv_bridge is unavailable; falling back to a manual image "
                "decoder that handles mono8, bgr8 and rgb8 only.")

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST, depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE)
        self.sub = self.create_subscription(Image, image_topic, self._on_image, qos)
        self.pose_pub = self.create_publisher(PoseStamped, "~/pose", 10)
        self.odom_pub = self.create_publisher(Odometry, "~/odom", 10)
        self.quality_pub = self.create_publisher(Float32, "~/sigma_cm", 10)

        self.tf_broadcaster = None
        if self.get_parameter("publish_tf").value:
            from tf2_ros import TransformBroadcaster
            self.tf_broadcaster = TransformBroadcaster(self)

        self._frames = 0
        self._valid = 0
        self.create_timer(5.0, self._report_health)
        self.get_logger().info(
            f"oracle ready: {self.oracle.description}, listening on {image_topic}")

    # ----------------------------------------------------------- callback

    def _on_image(self, msg: Image) -> None:
        frame = self._to_gray(msg)
        if frame is None:
            return
        stamp = msg.header.stamp
        t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        if not self.use_header_stamp or t <= 0.0:
            t = self.get_clock().now().nanoseconds * 1e-9

        self._frames += 1
        sample = self.oracle.measure(frame, t)
        if not sample.valid or sample.pose is None:
            return
        self._valid += 1

        # The oracle works in centimetres; ROS expects metres.
        header_stamp = self.get_clock().now().to_msg()
        pose = PoseStamped()
        pose.header.stamp = header_stamp
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = sample.pose.x / CM_PER_M
        pose.pose.position.y = sample.pose.y / CM_PER_M
        pose.pose.orientation = _yaw_to_quaternion(sample.pose.theta)
        self.pose_pub.publish(pose)

        odom = Odometry()
        odom.header = pose.header
        odom.child_frame_id = self.child_frame_id
        odom.pose.pose = pose.pose
        # Report the oracle's own uncertainty rather than leaving it zero: a
        # consumer that fuses this should know how much to trust it.
        sigma_m = (sample.sigma_cm / CM_PER_M) if math.isfinite(sample.sigma_cm) else 0.01
        var = sigma_m ** 2
        odom.pose.covariance[0] = var
        odom.pose.covariance[7] = var
        odom.pose.covariance[35] = math.radians(0.4) ** 2
        self.odom_pub.publish(odom)

        self.quality_pub.publish(Float32(data=float(sample.sigma_cm)))

        if self.tf_broadcaster is not None:
            from geometry_msgs.msg import TransformStamped
            tf = TransformStamped()
            tf.header = pose.header
            tf.child_frame_id = self.child_frame_id
            tf.transform.translation.x = pose.pose.position.x
            tf.transform.translation.y = pose.pose.position.y
            tf.transform.rotation = pose.pose.orientation
            self.tf_broadcaster.sendTransform(tf)

    def _to_gray(self, msg: Image) -> Optional[np.ndarray]:
        if self.bridge is not None:
            try:
                return self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
            except Exception as exc:
                self.get_logger().warning(f"cv_bridge failed: {exc}")
                return None
        import cv2
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding == "mono8":
            return buf.reshape(msg.height, msg.width)
        if msg.encoding in ("bgr8", "rgb8"):
            image = buf.reshape(msg.height, msg.width, 3)
            code = cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY
            return cv2.cvtColor(image, code)
        self.get_logger().warning(f"unsupported image encoding {msg.encoding!r}")
        return None

    def _report_health(self) -> None:
        """Say so when the marker cannot be seen, rather than going quiet."""
        if self._frames == 0:
            self.get_logger().warning("no camera frames received yet")
            return
        rate = self._valid / self._frames
        message = (f"{self._valid}/{self._frames} frames measured "
                   f"({100 * rate:.0f}%)")
        if rate < 0.8:
            self.get_logger().warning(
                message + " - " + self.oracle.stats.summary())
        else:
            self.get_logger().info(message)
        self._frames = self._valid = 0


def main(argv=None) -> int:
    rclpy.init(args=argv)
    node = None
    try:
        node = OracleNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
