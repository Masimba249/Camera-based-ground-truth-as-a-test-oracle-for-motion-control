"""Firmware stand-in for the simulated Waveshare UGV Beast (tracked).

On the real Beast an ESP32 does this: it takes a body twist, splits it into left
and right track speeds using the track geometry it *believes*, drives the
motors, and integrates odometry from the sprocket encoders using the same
belief. This node plays that role for Gazebo, where each track is a
``TrackController`` whose belt surface speed is set directly:

    /cmd_vel (Twist) --> [this node] --> /ugv/track_twist (Twist) --> TrackedVehicle
                               |
                               +--> /odom (Odometry), odom -> base_link TF

Gazebo's TrackedVehicle system turns a body twist into belt speeds for the two
TrackController links, using the *physical* track separation. Its own odometry
is not used: it is computed from the same speeds it commands, so the robot would
agree with itself in a way no fault could break. Here the split is explicit:

* ``nominal_*`` parameters are the firmware's belief, used for both the split
  and the odometry - exactly as on the robot;
* ``sprocket_scale`` is the physical truth the firmware does not know: a
  sprocket 3 % larger than believed moves the belt 3 % faster than the encoders
  report. That is the ``wheel_radius`` regression the project studies.

Motor dynamics are modelled as a first-order lag on each track speed, which is
what the project's own drivetrain model uses.

Skid steering scrubs the tracks sideways when turning, so the robot turns less
than the ideal ``(v_r - v_l) / separation``. Real firmware is calibrated with an
*effective* separation wider than the physical one; ``nominal_track_separation``
is that calibrated value.
"""

from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class UgvFirmware(Node):
    def __init__(self):
        super().__init__("ugv_firmware")
        self.declare_parameter("nominal_track_separation", 0.25)   # m, calibrated
        self.declare_parameter("sprocket_scale", 1.0)              # physical / believed
        self.declare_parameter("motor_time_constant_s", 0.075)
        self.declare_parameter("max_track_speed", 1.0)             # m/s
        self.declare_parameter("rate_hz", 100.0)
        self.declare_parameter("odom_rate_hz", 50.0)
        # 0 disables the watchdog: the test runner sends one command per
        # maneuver segment, not a stream, so a short timeout would stop it.
        self.declare_parameter("cmd_timeout_s", 0.0)
        self.declare_parameter("physical_track_separation", 0.1439)  # m, the real tracks
        self.declare_parameter("drive_topic", "/ugv/track_twist")
        self.declare_parameter("publish_tf", True)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.sep = float(g("nominal_track_separation"))
        self.scale = float(g("sprocket_scale"))
        self.tau = max(1e-3, float(g("motor_time_constant_s")))
        self.vmax = float(g("max_track_speed"))
        self.dt = 1.0 / float(g("rate_hz"))
        self.odom_period = 1.0 / float(g("odom_rate_hz"))
        self.cmd_timeout = float(g("cmd_timeout_s"))

        self.sep_phys = float(g("physical_track_separation"))
        self.pub_drive = self.create_publisher(Twist, g("drive_topic"), 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 20)
        self.tf = TransformBroadcaster(self) if g("publish_tf") else None
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)

        self.target = (0.0, 0.0)          # believed track speeds, m/s
        self.speed = [0.0, 0.0]           # actual track speeds after the motor lag
        self.x = self.y = self.th = 0.0
        self.last_cmd_t = None
        self.last_t = None
        self.last_odom_t = None
        self.create_timer(self.dt, self._tick)
        self.get_logger().info(
            f"tracked UGV firmware: separation {self.sep:.4f} m (believed), "
            f"real {self.sep_phys:.4f} m; sprocket scale {self.scale:.4f} (physical/believed)")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd(self, msg: Twist) -> None:
        v, w = float(msg.linear.x), float(msg.angular.z)
        half = 0.5 * w * self.sep
        clamp = lambda s: max(-self.vmax, min(self.vmax, s))  # noqa: E731
        self.target = (clamp(v - half), clamp(v + half))
        self.last_cmd_t = self._now()

    def _tick(self) -> None:
        t = self._now()
        if t <= 0.0:                      # waiting for /clock
            return
        if self.last_t is None or t < self.last_t:
            self.last_t = t
            return
        dt = t - self.last_t
        if dt <= 0.0:
            return
        self.last_t = t

        target = self.target
        if self.last_cmd_t is None or (
                self.cmd_timeout > 0 and t - self.last_cmd_t > self.cmd_timeout):
            target = (0.0, 0.0)           # watchdog, as on the robot
        a = 1.0 - math.exp(-dt / self.tau)
        for i in (0, 1):
            self.speed[i] += a * (target[i] - self.speed[i])

        # The belts move at what the motors really produce, through the real
        # sprockets; TrackedVehicle takes that as a body twist on the real
        # track geometry and splits it back into the same two belt speeds.
        bl, br = self.speed[0] * self.scale, self.speed[1] * self.scale
        drive = Twist()
        drive.linear.x = 0.5 * (bl + br)
        drive.angular.z = (br - bl) / self.sep_phys
        self.pub_drive.publish(drive)

        # ...the encoders, through the believed sprocket, report this.
        vl, vr = self.speed
        v = 0.5 * (vl + vr)
        w = (vr - vl) / self.sep
        self.th += w * dt
        self.x += v * math.cos(self.th - 0.5 * w * dt) * dt
        self.y += v * math.sin(self.th - 0.5 * w * dt) * dt

        if self.last_odom_t is None or t - self.last_odom_t >= self.odom_period - 1e-6:
            self.last_odom_t = t
            self._publish_odom(v, w)

    def _publish_odom(self, v: float, w: float) -> None:
        stamp = self.get_clock().now().to_msg()
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x = self.x
        msg.pose.pose.position.y = self.y
        msg.pose.pose.orientation.z = math.sin(0.5 * self.th)
        msg.pose.pose.orientation.w = math.cos(0.5 * self.th)
        msg.twist.twist.linear.x = v
        msg.twist.twist.angular.z = w
        self.pub_odom.publish(msg)
        if self.tf is not None:
            tf = TransformStamped()
            tf.header = msg.header
            tf.child_frame_id = "base_link"
            tf.transform.translation.x = self.x
            tf.transform.translation.y = self.y
            tf.transform.rotation = msg.pose.pose.orientation
            self.tf.sendTransform(tf)


def main(argv=None) -> None:
    rclpy.init(args=argv)
    node = UgvFirmware()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
