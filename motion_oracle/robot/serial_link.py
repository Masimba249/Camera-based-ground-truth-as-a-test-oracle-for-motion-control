"""Serial backend for a microcontroller-based robot with no ROS on board.

Line protocol, ASCII, newline terminated - chosen so it can be driven from a
terminal while bringing a board up:

    host -> robot   ``V <v_cm_s> <w_rad_s>\\n``     set body twist
    host -> robot   ``R\\n``                        reset odometry
    host -> robot   ``?\\n``                        request one odometry line
    robot -> host   ``O <t_s> <x_cm> <y_cm> <theta_rad> <v> <w>\\n``

The robot is expected to stream ``O`` lines continuously at its odometry rate;
``?`` exists for bring-up and for recovering after a dropped line. Anything the
robot sends that does not start with ``O`` is captured as a log line and stored
with the run - firmware assertions and warnings are evidence too.

``pyserial`` is imported lazily so the package installs and tests without it.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, List, Optional

from ..types import Pose2D, TimedPose
from .interface import BackendError, RobotBackend, RobotSnapshot


class SerialBackend(RobotBackend):
    """Talks to a microcontroller robot over a serial line."""

    name = "serial"
    provides_truth = False

    def __init__(self, config, port: str, baud: int = 115200,
                 connect_timeout_s: float = 5.0, use_host_clock: bool = False):
        self.cfg = config
        self.port = port
        self.baud = int(baud)
        self.connect_timeout_s = float(connect_timeout_s)
        # The robot's own clock is preferred; set this when the firmware has no
        # usable time base and the host must stamp on arrival instead.
        self.use_host_clock = bool(use_host_clock)

        self._serial = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[RobotSnapshot] = None
        self._odom_log: List[TimedPose] = []
        self._device_log: List[str] = []
        self._t0 = 0.0
        self._distance_cm = 0.0
        self._rotation_rad = 0.0
        self._last: Optional[Pose2D] = None

    # ---------------------------------------------------------- lifecycle

    def connect(self) -> None:
        try:
            import serial
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise BackendError(
                "the serial backend needs pyserial ('pip install pyserial'), "
                "or use --backend sim."
            ) from exc
        try:
            self._serial = serial.Serial(self.port, self.baud, timeout=0.2)
        except Exception as exc:
            raise BackendError(f"cannot open {self.port}: {exc}") from exc

        self._t0 = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        deadline = time.monotonic() + self.connect_timeout_s
        self._write("?")
        while self._latest is None:
            if time.monotonic() > deadline:
                raise BackendError(
                    f"no odometry line from {self.port} within "
                    f"{self.connect_timeout_s:.0f} s; check the baud rate and the protocol")
            time.sleep(0.05)

    def close(self) -> None:
        try:
            if self._serial is not None:
                self.stop()
        except Exception:
            pass
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    # -------------------------------------------------------------- io

    def _write(self, line: str) -> None:
        if self._serial is None:
            raise BackendError("backend is not connected")
        self._serial.write((line.strip() + "\n").encode("ascii"))

    def _reader(self) -> None:
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self._serial.read(256)
            except Exception:
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                self._handle_line(raw.decode("ascii", errors="replace").strip())

    def _handle_line(self, line: str) -> None:
        if not line:
            return
        if not line.startswith("O "):
            with self._lock:
                self._device_log.append(line)
            return
        parts = line.split()
        if len(parts) < 5:
            with self._lock:
                self._device_log.append(f"malformed odometry: {line}")
            return
        try:
            t = time.monotonic() - self._t0 if self.use_host_clock else float(parts[1])
            x, y, th = float(parts[2]), float(parts[3]), float(parts[4])
            v = float(parts[5]) if len(parts) > 5 else 0.0
            w = float(parts[6]) if len(parts) > 6 else 0.0
        except ValueError:
            with self._lock:
                self._device_log.append(f"unparseable odometry: {line}")
            return

        pose = Pose2D(x, y, th)
        with self._lock:
            if self._last is not None:
                self._distance_cm += math.hypot(x - self._last.x, y - self._last.y)
                self._rotation_rad += math.atan2(math.sin(th - self._last.theta),
                                                 math.cos(th - self._last.theta))
            self._last = pose
            self._latest = RobotSnapshot(t=t, odom=pose, v=v, w=w,
                                         odom_distance_cm=self._distance_cm,
                                         odom_rotation_rad=self._rotation_rad)
            self._odom_log.append(TimedPose(t, pose))

    # ------------------------------------------------------------- clock

    def now(self) -> float:
        with self._lock:
            if self._latest is not None and not self.use_host_clock:
                return self._latest.t
        return time.monotonic() - self._t0

    def spin(self, duration_s: float) -> None:
        if duration_s > 0:
            time.sleep(float(duration_s))

    # ------------------------------------------------------------ control

    def send_twist(self, v_cm_s: float, w_rad_s: float) -> None:
        self._write(f"V {float(v_cm_s):.3f} {float(w_rad_s):.5f}")

    # ------------------------------------------------------------ sensing

    def snapshot(self) -> RobotSnapshot:
        with self._lock:
            if self._latest is None:
                raise BackendError("no odometry received yet")
            return self._latest

    def reset_odometry(self) -> None:
        self._write("R")
        with self._lock:
            self._distance_cm = 0.0
            self._rotation_rad = 0.0
            self._last = None
            self._odom_log = []

    def drain_odometry(self) -> List[TimedPose]:
        with self._lock:
            out = self._odom_log
            self._odom_log = []
            return out

    def drain_device_log(self) -> List[str]:
        with self._lock:
            out = self._device_log
            self._device_log = []
            return out

    # ------------------------------------------------------------ metadata

    def describe(self) -> Dict[str, object]:
        info = super().describe()
        info.update({"port": self.port, "baud": self.baud,
                     "clock": "host" if self.use_host_clock else "device"})
        return info
