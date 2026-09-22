"""Simulation: a differential-drive plant and a synthetic overhead camera.

The simulator exists so the *entire* pipeline - vision, runner, metrics,
statistics - can be exercised, tested and demonstrated without the rig, and so
that studies needing hundreds of runs (operating characteristics, ASN curves)
are practical at all.

It is not a stand-in for the vision code: the synthetic camera renders real
ArUco markers into a real image with real lens distortion, and the oracle then
runs on those pixels unchanged. The only thing that differs between a simulated
run and a hardware run is where the frames and the wheel commands come from.
"""

from __future__ import annotations

from .diffdrive import DifferentialDriveRobot, DriveState
from .synthetic_camera import SyntheticOverheadCamera

__all__ = ["DifferentialDriveRobot", "DriveState", "SyntheticOverheadCamera"]
