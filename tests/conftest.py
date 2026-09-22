"""Shared fixtures.

The suite runs entirely on the simulator, so it needs no hardware and no ROS
installation. That is a deliberate property: the oracle, the metrics and the
statistics are the parts most likely to break silently, and they must be
testable in CI on every commit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from motion_oracle.config import Config                       # noqa: E402
from motion_oracle.vision.ground_plane import GroundPlane     # noqa: E402
from motion_oracle.vision.oracle import OverheadOracle        # noqa: E402


@pytest.fixture(scope="session")
def config() -> Config:
    """The default rig configuration."""
    return Config.load()


@pytest.fixture(scope="session")
def quiet_config() -> Config:
    """A noise-free rig, for tests that assert on exact geometry.

    Sensor noise and slip are what make the statistical machinery necessary, but
    they make a geometry assertion flaky. Tests that check *correctness* use
    this; tests that check *statistics* use the noisy default.
    """
    cfg = Config.load()
    cfg.camera.pixel_noise_std = 0.0
    cfg.camera.dropout_rate = 0.0
    cfg.camera.timestamp_jitter_s = 0.0
    cfg.robot.wheel_slip_std = 0.0
    cfg.robot.heading_disturbance_std = 0.0
    cfg.odometry.encoder_noise_counts = 0.0
    return cfg


@pytest.fixture(scope="session")
def ground_plane(config) -> GroundPlane:
    return GroundPlane.from_config(config.camera)


@pytest.fixture
def oracle(config, ground_plane) -> OverheadOracle:
    return OverheadOracle(ground_plane, config.marker, config.oracle, config.camera)


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded generator, so a failure can be reproduced from the test name."""
    return np.random.default_rng(20260921)
