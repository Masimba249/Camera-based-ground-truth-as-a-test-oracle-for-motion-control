"""Run the acceptance suite against a live ROS 2 robot, then exit with a verdict.

This is the hardware-in-the-loop entry point. It drives the real robot through
the maneuver suite, measures every run with the overhead camera, applies the
sequential acceptance statistics, writes the HTML report and the JUnit XML, and
returns a process exit code a CI job can act on.

    0  accepted      1  rejected      2  rig or tooling error      3  inconclusive

It is a thin wrapper. All of the logic lives in :mod:`motion_oracle`, which is
deliberate: the acceptance decision must be identical whether it was reached on
the simulator in CI or on the bench, and the only way to guarantee that is for
both to call the same code.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.node import Node


class AcceptanceNode(Node):
    """Owns the parameters and the camera subscription; delegates the rest."""

    def __init__(self):
        super().__init__("motion_oracle_acceptance")

        self.declare_parameter("image_topic", "/overhead/image_raw")
        self.declare_parameter("cmd_topic", "/cmd_vel")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("config", "")
        self.declare_parameter("ground_plane", "")
        self.declare_parameter("build_id", "hardware")
        self.declare_parameter("maneuvers", ["default"])
        self.declare_parameter("runs", 20)
        self.declare_parameter("sequential", True)
        self.declare_parameter("results_dir", "results")
        self.declare_parameter("report_dir", "")
        # "ros2" for hardware; "gazebo" adds sim time, teleport placement and
        # ground truth (see motion_oracle.robot.gazebo).
        self.declare_parameter("backend", "ros2")
        self.declare_parameter("world_name", "oracle_arena")

        self._latest_frame = None
        self._latest_stamp = None
        self._subscribe_to_camera()

    def _subscribe_to_camera(self) -> None:
        from rclpy.qos import (QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile,
                               QoSReliabilityPolicy)
        from sensor_msgs.msg import Image
        try:
            from cv_bridge import CvBridge
            self._bridge = CvBridge()
        except ImportError:
            self._bridge = None

        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         durability=QoSDurabilityPolicy.VOLATILE)
        topic = self.get_parameter("image_topic").value
        self.create_subscription(Image, topic, self._on_image, qos)
        self.get_logger().info(f"subscribed to {topic}")

    def _on_image(self, msg) -> None:
        from .image_decode import to_gray
        frame, error = to_gray(msg, self._bridge)
        if error is not None:
            self.get_logger().warning(error, throttle_duration_sec=5.0)
            return
        stamp = msg.header.stamp
        t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        self._latest_stamp = t if t > 0 else self.get_clock().now().nanoseconds * 1e-9
        self._latest_frame = frame

    def grab_frame(self):
        """Frame source handed to the runner. Consumes the frame so gaps show."""
        frame, stamp = self._latest_frame, self._latest_stamp
        self._latest_frame = None
        return stamp, frame

    # ------------------------------------------------------------- execute

    def execute(self) -> int:
        from motion_oracle.cli import EXIT_ERROR, EXIT_FAIL, EXIT_INCONCLUSIVE, EXIT_OK
        from motion_oracle.config import Config
        from motion_oracle.maneuvers.library import resolve_suite
        from motion_oracle.robot import make_backend
        from motion_oracle.robot.interface import BackendError
        from motion_oracle.runner import ResultStore, RunSession, TestRunner
        from motion_oracle.stats import evaluate_suite
        from motion_oracle.vision.ground_plane import GroundPlane
        from motion_oracle.vision.oracle import OverheadOracle

        get = lambda name: self.get_parameter(name).value  # noqa: E731
        config = Config.load(get("config") or None,
                             [f"build_id={get('build_id')}"])
        plane = (GroundPlane.load(get("ground_plane")) if get("ground_plane")
                 else GroundPlane.from_config(config.camera))
        if not get("ground_plane"):
            self.get_logger().warning(
                "no ground_plane given - using nominal mounting geometry, which "
                "on real hardware is almost certainly wrong")

        oracle = OverheadOracle(plane, config.marker, config.oracle, config.camera)
        backend_name = str(get("backend")).strip().lower()
        backend_kwargs = {"cmd_topic": get("cmd_topic"), "odom_topic": get("odom_topic")}
        if backend_name in ("gazebo", "gz"):
            backend_kwargs["world_name"] = get("world_name")
        try:
            backend = make_backend(backend_name, config, **backend_kwargs)
            backend.connect()
        except BackendError as exc:
            self.get_logger().fatal(str(exc))
            return EXIT_ERROR

        log = self.get_logger().info
        store = ResultStore(get("results_dir"))
        store.write_session(config, config.build_id)
        log(f"session: {store.path}")

        runner = TestRunner(config, backend, oracle,
                            frame_source=self.grab_frame, log=log)
        session = RunSession(runner, store, config.build_id, log=log)

        from motion_oracle.cli import _runs_by_maneuver, _sequential_stopper, _suite_series
        try:
            for maneuver in resolve_suite(get("maneuvers")):
                log(maneuver.summary())
                stopper = (_sequential_stopper(
                    config, maneuver, config.acceptance.limits_for(maneuver.name))
                    if get("sequential") else None)
                session.run_many(maneuver, int(get("runs")), stop_after=stopper)
        finally:
            backend.stop()
            backend.close()

        store.write_index()
        verdict = evaluate_suite(_suite_series(store, config), config.acceptance,
                                 config.build_id,
                                 runs_by_maneuver=_runs_by_maneuver(store))
        for line in verdict.summary().splitlines():
            log(line)

        from motion_oracle.cli import _write_reports
        out_dir = Path(get("report_dir") or (store.path / "report"))
        _write_reports(config, store, verdict, out_dir, log=log)

        return {"accept": EXIT_OK, "reject": EXIT_FAIL,
                "inconclusive": EXIT_INCONCLUSIVE}[verdict.decision]


def main(argv=None) -> int:
    rclpy.init(args=argv)
    node = None
    code = 2
    executor = None
    try:
        node = AcceptanceNode()
        # The camera subscription has to keep being serviced while the suite
        # runs in this thread, or the runner only ever sees the first frame.
        from rclpy.executors import SingleThreadedExecutor
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        # Let a few frames arrive before the robot is asked to move.
        for _ in range(100):
            if node._latest_frame is not None:
                break
            time.sleep(0.1)
        if node._latest_frame is None:
            node.get_logger().fatal(
                "no camera frames arrived; check the image topic and that the "
                "camera driver is running")
            return 2
        code = node.execute()
    except KeyboardInterrupt:
        node and node.get_logger().warning("interrupted")
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
