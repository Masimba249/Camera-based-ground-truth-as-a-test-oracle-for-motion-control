"""Robot backends: how the runner talks to a device under test.

One interface, three implementations. The runner, the maneuvers, the metrics and
the statistics never learn which one is in use, so a suite developed against the
simulator runs unchanged against hardware - which is the point of a HIL harness.
"""

from __future__ import annotations

from .interface import BackendError, RobotBackend, RobotSnapshot
from .simulated import SimulatedBackend
from .factory import available_backends, make_backend

__all__ = [
    "RobotBackend",
    "RobotSnapshot",
    "BackendError",
    "SimulatedBackend",
    "make_backend",
    "available_backends",
]
