"""Save photos from the overhead camera topic, for calibration.

    # 15 photos of the ChArUco board, one every 4 s - move the board between them
    ros2 run motion_oracle_ros capture_frames --out calib --count 15 --interval 4

    # one photo of the board lying flat on the floor
    ros2 run motion_oracle_ros capture_frames --out . --name floor.jpg

    # one photo with the robot (and its marker) in view
    ros2 run motion_oracle_ros capture_frames --out . --name frame.jpg

Frames come from ``--topic`` (default /overhead/image_raw), so the photos are
taken by the same camera, at the same resolution, that the oracle will use -
which is the whole point of calibrating.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image

from .image_decode import to_gray


class Capture(Node):
    def __init__(self, topic: str):
        super().__init__("capture_frames")
        self.frame = None
        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, topic, self._on_image, qos)

    def _on_image(self, msg: Image) -> None:
        frame, error = to_gray(msg)
        if error is None:
            self.frame = frame

    def wait_frame(self, timeout_s: float):
        self.frame = None
        end = time.monotonic() + timeout_s
        while self.frame is None and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.frame


def main(argv=None) -> int:
    args_in = rclpy.utilities.remove_ros_args(sys.argv if argv is None else argv)[1:]
    ap = argparse.ArgumentParser(description="Save overhead-camera photos for calibration")
    ap.add_argument("--topic", default="/overhead/image_raw")
    ap.add_argument("--out", default="calib", help="folder to save into")
    ap.add_argument("--name", default=None, help="single photo with this file name")
    ap.add_argument("--count", type=int, default=15, help="photos in a series")
    ap.add_argument("--interval", type=float, default=4.0, help="seconds between photos")
    args = ap.parse_args(args_in)

    rclpy.init(args=argv)
    node = Capture(args.topic)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    code = 0
    try:
        print(f"waiting for the camera on {args.topic} ...", flush=True)
        if node.wait_frame(10.0) is None:
            print(f"no image on {args.topic} within 10 s - is the camera driver running "
                  f"and on the same ROS_DOMAIN_ID?", file=sys.stderr)
            return 2
        names = [args.name] if args.name else [f"calib_{i:02d}.jpg" for i in range(args.count)]
        for i, name in enumerate(names):
            if len(names) > 1:
                for s in range(int(round(args.interval)), 0, -1):
                    print(f"  photo {i + 1}/{len(names)} in {s} s - hold the board still",
                          end="\r", flush=True)
                    time.sleep(1.0)
            frame = node.wait_frame(5.0)
            if frame is None:
                print(f"\nlost the camera before {name}", file=sys.stderr)
                code = 2
                break
            cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"\nsaved {out / name}  ({frame.shape[1]}x{frame.shape[0]})"
                  + ("  - now move the board" if i + 1 < len(names) else ""), flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        code = 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
