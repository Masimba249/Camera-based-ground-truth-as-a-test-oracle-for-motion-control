"""The device-under-test interface.

Everything the runner needs from a robot is here, and nothing else. Keeping the
surface this small is what makes the ROS 2 and serial backends thin enough to
trust: a bug in a backend should be a bug in twenty lines of glue, not
somewhere inside the test logic.

Timing contract
---------------
``now()`` is the backend's clock, and every timestamp the backend produces -
odometry samples, camera frames - must come from the same clock. On hardware
that means the frame grabber and the odometry subscriber share a time source;
if they cannot, the backend is responsible for converting. Metrics that compare
two trajectories are meaningless if their clocks are unrelated, and a 30 ms
skew at 30 cm/s is a full centimetre of fake error.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from ..types import Pose2D


class BackendError(RuntimeError):
    """Raised when a backend cannot be reached or a command cannot be delivered."""


@dataclass
class RobotSnapshot:
    """What the robot says about itself at one instant."""

    t: float
    odom: Pose2D
    v: float = 0.0            # cm/s, reported body velocity
    w: float = 0.0            # rad/s, reported yaw rate
    odom_distance_cm: float = float("nan")
    odom_rotation_rad: float = float("nan")
    extra: Dict[str, float] = field(default_factory=dict)


class RobotBackend(abc.ABC):
    """Abstract device under test."""

    #: Short name used in run records and reports.
    name: str = "abstract"

    #: Whether this backend can provide independent ground truth. Only the
    #: simulator can; on hardware the camera oracle is the only ground truth,
    #: which is precisely why the project exists.
    provides_truth: bool = False

    # ---------------------------------------------------------- lifecycle

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the connection and block until the robot is responsive."""

    @abc.abstractmethod
    def close(self) -> None:
        """Stop the robot and release the connection."""

    def __enter__(self) -> "RobotBackend":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.stop()
        finally:
            self.close()

    # ------------------------------------------------------------- clock

    @abc.abstractmethod
    def now(self) -> float:
        """Current time on the backend's clock, in seconds."""

    @abc.abstractmethod
    def spin(self, duration_s: float) -> None:
        """Let time advance by ``duration_s``, servicing the robot.

        For hardware this sleeps while callbacks fire. For the simulator it
        steps the plant. Having the runner advance time through the backend
        rather than calling ``time.sleep`` itself is what lets a simulated suite
        run faster than real time without changing a line of the test logic.
        """

    # ------------------------------------------------------------ control

    @abc.abstractmethod
    def send_twist(self, v_cm_s: float, w_rad_s: float) -> None:
        """Command a body twist."""

    def stop(self) -> None:
        """Command zero velocity. Backends may override to use a brake."""
        self.send_twist(0.0, 0.0)

    # ------------------------------------------------------------ sensing

    @abc.abstractmethod
    def snapshot(self) -> RobotSnapshot:
        """Latest odometry state."""

    @abc.abstractmethod
    def reset_odometry(self) -> None:
        """Zero the robot's odometry, or start a new integration epoch."""

    def true_pose(self) -> Optional[Pose2D]:
        """Ground truth, if the backend has any. Hardware backends return ``None``."""
        return None

    def place(self, pose: Tuple[float, float, float]) -> bool:
        """Put the robot at ``pose`` in the floor frame, if the backend can.

        Only the simulator can. Hardware returns ``False``, and the runner then
        measures where the robot actually is with the oracle and decides whether
        the maneuver still fits in frame from there - which is the check that
        actually matters, and which works identically for both.
        """
        return False

    # -------------------------------------------------------------- camera

    def grab_frame(self) -> Tuple[Optional[float], Optional[np.ndarray]]:
        """Latest overhead frame as ``(timestamp, image)``.

        Backends that do not own the camera return ``(None, None)`` and the
        runner uses a separate frame source.
        """
        return None, None

    def owns_camera(self) -> bool:
        return False

    # ------------------------------------------------------------ metadata

    def describe(self) -> Dict[str, object]:
        """Backend metadata recorded with every run, for traceability."""
        return {"backend": self.name, "provides_truth": self.provides_truth}
