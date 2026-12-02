"""Backend selection by name, with honest availability reporting.

``make_backend`` fails loudly and specifically. A test harness that silently
falls back to a simulator when the hardware is unreachable is how a "passing"
release report gets produced from a robot that was switched off.
"""

from __future__ import annotations

from typing import Dict

from .interface import BackendError, RobotBackend
from .simulated import SimulatedBackend

_HARDWARE_HINT = {
    "ros2": "needs rclpy on the PYTHONPATH (source your ROS 2 workspace)",
    "gazebo": "needs rclpy and the 'gz' command (Gazebo Harmonic + ros_gz)",
    "serial": "needs pyserial and a --port argument",
}


def available_backends() -> Dict[str, bool]:
    """Which backends can actually be constructed in this environment."""
    out = {"sim": True}
    try:
        import rclpy  # noqa: F401
        out["ros2"] = True
    except Exception:
        out["ros2"] = False
    import shutil
    out["gazebo"] = out["ros2"] and shutil.which("gz") is not None
    try:
        import serial  # noqa: F401
        out["serial"] = True
    except Exception:
        out["serial"] = False
    return out


def make_backend(name: str, config, **kwargs) -> RobotBackend:
    """Construct a backend by name.

    Extra keyword arguments are passed through, so hardware-specific options
    (``port``, ``cmd_topic``, ...) stay out of the shared config schema.
    """
    key = (name or "sim").strip().lower()

    if key in ("sim", "simulated", "simulation"):
        return SimulatedBackend(config, **kwargs)

    if key in ("ros2", "ros"):
        from .ros2 import Ros2Backend
        return Ros2Backend(config, **kwargs)

    if key in ("gazebo", "gz"):
        from .gazebo import GazeboBackend
        return GazeboBackend(config, **kwargs)
    if key in ("serial", "uart"):
        from .serial_link import SerialBackend
        if "port" not in kwargs:
            raise BackendError("the serial backend requires --port, e.g. --port COM5")
        return SerialBackend(config, **kwargs)

    known = ", ".join(sorted(available_backends()))
    raise BackendError(f"unknown backend {name!r}; known backends: {known}")
