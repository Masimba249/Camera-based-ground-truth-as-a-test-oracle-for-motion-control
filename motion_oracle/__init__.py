"""Camera-based ground truth as a test oracle for motion control.

An independent overhead-camera oracle measures where a mobile robot *actually*
went, a test runner drives standard maneuvers and records commanded / odometry /
camera trajectories, and a sequential statistical layer decides pass or fail on
a software release with the minimum number of physical runs.

The package is deliberately split so that nothing in the oracle, the metrics or
the statistics depends on hardware being present:

``motion_oracle.vision``      camera calibration, ArUco detection, the oracle
``motion_oracle.sim``         differential-drive plant + synthetic camera
``motion_oracle.robot``       backends (simulator, ROS 2, serial)
``motion_oracle.maneuvers``   the standard maneuver library
``motion_oracle.runner``      automated test runner and on-disk record format
``motion_oracle.metrics``     ATE, heading drift, stopping distance, ...
``motion_oracle.stats``       confidence intervals, TOST, SPRT, power/ASN
``motion_oracle.experiments`` the three evaluation studies
``motion_oracle.report``      plots, HTML report, JUnit XML
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Masimba Collins"
__license__ = "GPL-3.0-or-later"

__all__ = ["__version__", "__author__", "__license__"]
