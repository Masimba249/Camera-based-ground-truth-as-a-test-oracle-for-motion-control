"""Camera-side machinery: calibration, ground-plane geometry, the oracle.

Import order matters a little here: :mod:`calibration` and :mod:`ground_plane`
are pure geometry with no dependency on the rest of the package, which is what
lets the calibration tooling be used standalone on a laptop.
"""

from __future__ import annotations

from .calibration import (
    CameraIntrinsics,
    CalibrationResult,
    calibrate_intrinsics,
    detect_charuco,
    make_charuco_board,
)
from .ground_plane import GroundPlane, PlaneFitReport
from .markers import MarkerDetection, MarkerDetector, aruco_dictionary, generate_marker
from .oracle import OracleSample, OverheadOracle

__all__ = [
    "CameraIntrinsics",
    "CalibrationResult",
    "calibrate_intrinsics",
    "detect_charuco",
    "make_charuco_board",
    "GroundPlane",
    "PlaneFitReport",
    "MarkerDetection",
    "MarkerDetector",
    "aruco_dictionary",
    "generate_marker",
    "OracleSample",
    "OverheadOracle",
]
