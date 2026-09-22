"""A differential-drive plant with separable truth, firmware belief and faults.

The simulation is structured to reproduce the exact situation the project is
about, so it has three distinct parameter sets:

*truth*      the wheels that are actually fitted (``RobotConfig`` x ``FaultConfig``)
*belief*     what the firmware assumes when it converts a body twist into wheel
             setpoints and when it integrates encoder counts (``OdometryConfig``)
*measurement* what the overhead camera sees (handled elsewhere)

A 3 % wheel-radius regression is implemented by scaling only the *truth*. The
firmware still commands ``omega = v / r_nominal`` and still integrates
``distance = counts * r_nominal``, so its odometry is perfectly self-consistent
and perfectly wrong. No amount of introspection by the robot can detect it.
That is the test-oracle problem in one parameter.

Signal path per control tick
----------------------------
1. A body twist ``(v, w)`` arrives, optionally delayed by ``command_latency_s``.
2. Firmware kinematics turn it into wheel setpoints using *nominal* geometry.
3. A per-wheel PI loop drives a first-order motor model (the loop measures the
   true wheel speed through an encoder, so it cannot see a radius error either).
4. The motors turn, slip is applied, and the pose is integrated on the exact
   arc the wheels describe - using *true* geometry.
5. Encoders accumulate quantised counts; odometry integrates them with
   *nominal* geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from collections import deque

import numpy as np

from ..geometry import wrap_angle
from ..types import Pose2D

TAU = 2.0 * math.pi


@dataclass
class DriveState:
    """Complete simulator state at one instant."""

    t: float = 0.0
    x: float = 0.0            # cm, true
    y: float = 0.0            # cm, true
    theta: float = 0.0        # rad, true
    omega_l: float = 0.0      # rad/s, true left wheel speed
    omega_r: float = 0.0      # rad/s, true right wheel speed
    odom_x: float = 0.0       # cm, as believed by the firmware
    odom_y: float = 0.0
    odom_theta: float = 0.0

    def true_pose(self) -> Pose2D:
        return Pose2D(self.x, self.y, self.theta)

    def odom_pose(self) -> Pose2D:
        return Pose2D(self.odom_x, self.odom_y, self.odom_theta)


class DifferentialDriveRobot:
    """Differential-drive plant, velocity controller, encoders and odometry."""

    def __init__(self, config, rng: Optional[np.random.Generator] = None,
                 start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.cfg = config
        self.rng = rng if rng is not None else np.random.default_rng()

        robot = config.robot
        fault = config.fault
        odo = config.odometry

        # ---- truth: the wheels that are really fitted -------------------
        base_r = robot.wheel_radius_cm * fault.wheel_radius_scale
        half = 0.5 * fault.wheel_radius_imbalance
        self.r_left_cm = base_r * (1.0 + half)
        self.r_right_cm = base_r * (1.0 - half)
        self.track_cm = robot.track_width_cm * fault.track_width_scale

        # ---- belief: what the firmware thinks the wheels are ------------
        self.r_nom_cm = odo.nominal_wheel_radius_cm
        self.track_nom_cm = odo.nominal_track_width_cm

        # ---- controller -------------------------------------------------
        self.kp = robot.pid.kp * fault.kp_scale
        self.ki = robot.pid.ki * fault.ki_scale
        self.kd = robot.pid.kd
        self.i_limit = robot.pid.i_limit
        self.tau = max(1e-4, robot.motor_time_constant_s)
        self.max_wheel = robot.max_wheel_speed_rad_s

        self.dt = 1.0 / float(robot.sim_rate_hz)
        self.control_period = 1.0 / float(robot.control_rate_hz)

        self.slip_std = robot.wheel_slip_std + fault.extra_slip
        self.yaw_noise_std = robot.heading_disturbance_std
        self.yaw_bias = fault.systematic_yaw_bias_rad_s
        self.friction_cm_s = robot.static_friction_cm_s

        self.counts_per_rev = int(odo.encoder_counts_per_rev)
        self.encoder_noise = float(odo.encoder_noise_counts)

        # ---- runtime state ----------------------------------------------
        self.state = DriveState(x=start_pose[0], y=start_pose[1], theta=start_pose[2])
        self._i_l = 0.0
        self._i_r = 0.0
        self._e_l_prev = 0.0
        self._e_r_prev = 0.0
        self._sp_l = 0.0
        self._sp_r = 0.0
        self._since_control = 0.0
        self._cmd = (0.0, 0.0)
        self._cmd_queue: Deque[Tuple[float, float, float]] = deque()
        self._latency = max(0.0, float(fault.command_latency_s))
        # Encoder accumulators, in true wheel radians and in integer counts.
        self._angle_l = 0.0
        self._angle_r = 0.0
        self._counts_l = 0
        self._counts_r = 0
        self._last_counts = (0, 0)
        self._odom_distance_cm = 0.0
        self._odom_rotation_rad = 0.0

    # -------------------------------------------------------------- input

    def command(self, v_cm_s: float, w_rad_s: float) -> None:
        """Queue a body-twist command, honouring any injected command latency."""
        if self._latency > 0.0:
            self._cmd_queue.append((self.state.t + self._latency, v_cm_s, w_rad_s))
        else:
            self._cmd = (float(v_cm_s), float(w_rad_s))

    def _drain_commands(self) -> None:
        while self._cmd_queue and self._cmd_queue[0][0] <= self.state.t:
            _, v, w = self._cmd_queue.popleft()
            self._cmd = (float(v), float(w))

    # ------------------------------------------------------- odometry view

    @property
    def odom_distance_cm(self) -> float:
        """Path length the firmware believes it has travelled since reset."""
        return self._odom_distance_cm

    @property
    def odom_rotation_rad(self) -> float:
        """Total rotation the firmware believes it has turned since reset."""
        return self._odom_rotation_rad

    def reset_odometry_counters(self) -> None:
        self._odom_distance_cm = 0.0
        self._odom_rotation_rad = 0.0

    # --------------------------------------------------------------- step

    def step(self, dt: Optional[float] = None) -> DriveState:
        """Advance the simulation by one integration step."""
        h = float(dt if dt is not None else self.dt)
        self._drain_commands()

        self._since_control += h
        if self._since_control >= self.control_period - 1e-12:
            self._update_controller(self._since_control)
            self._since_control = 0.0

        self._integrate_motors(h)
        self._integrate_pose(h)
        self._integrate_odometry()
        self.state.t += h
        return self.state

    def _update_controller(self, dt: float) -> None:
        """Firmware velocity loop. Note it uses *nominal* geometry throughout."""
        v_cmd, w_cmd = self._cmd
        # Inverse kinematics as the firmware computes it.
        v_l = v_cmd - 0.5 * w_cmd * self.track_nom_cm
        v_r = v_cmd + 0.5 * w_cmd * self.track_nom_cm
        self._sp_l = v_l / self.r_nom_cm
        self._sp_r = v_r / self.r_nom_cm

        # The encoder-derived speed the loop actually sees.
        meas_l = self.state.omega_l
        meas_r = self.state.omega_r
        if self.encoder_noise > 0:
            scale = TAU / self.counts_per_rev / max(dt, 1e-6)
            meas_l += float(self.rng.normal(0.0, self.encoder_noise * scale))
            meas_r += float(self.rng.normal(0.0, self.encoder_noise * scale))

        e_l = self._sp_l - meas_l
        e_r = self._sp_r - meas_r
        self._i_l = float(np.clip(self._i_l + e_l * dt, -self.i_limit, self.i_limit))
        self._i_r = float(np.clip(self._i_r + e_r * dt, -self.i_limit, self.i_limit))
        d_l = (e_l - self._e_l_prev) / dt if dt > 0 else 0.0
        d_r = (e_r - self._e_r_prev) / dt if dt > 0 else 0.0
        self._e_l_prev, self._e_r_prev = e_l, e_r

        self._u_l = self.kp * e_l + self.ki * self._i_l + self.kd * d_l
        self._u_r = self.kp * e_r + self.ki * self._i_r + self.kd * d_r
        self._u_l = float(np.clip(self._u_l, -self.max_wheel, self.max_wheel))
        self._u_r = float(np.clip(self._u_r, -self.max_wheel, self.max_wheel))

    def _integrate_motors(self, h: float) -> None:
        """First-order motor response toward the controller effort."""
        u_l = getattr(self, "_u_l", 0.0)
        u_r = getattr(self, "_u_r", 0.0)
        alpha = h / self.tau
        s = self.state
        s.omega_l += alpha * (u_l - s.omega_l)
        s.omega_r += alpha * (u_r - s.omega_r)
        s.omega_l = float(np.clip(s.omega_l, -self.max_wheel, self.max_wheel))
        s.omega_r = float(np.clip(s.omega_r, -self.max_wheel, self.max_wheel))

    def _integrate_pose(self, h: float) -> None:
        """Exact arc integration of the true pose, with slip and disturbance."""
        s = self.state
        # Encoders see the wheel turn whether or not the wheel grips, so slip is
        # applied to the ground displacement only - which is precisely why a
        # slipping robot's odometry over-reports distance.
        d_l = s.omega_l * h * self.r_left_cm
        d_r = s.omega_r * h * self.r_right_cm
        if self.slip_std > 0:
            d_l *= 1.0 + float(self.rng.normal(0.0, self.slip_std))
            d_r *= 1.0 + float(self.rng.normal(0.0, self.slip_std))

        # Static friction deadband: a tiny commanded motion does not break loose.
        if abs(d_l) / max(h, 1e-9) < self.friction_cm_s and abs(s.omega_l) < 1e-6:
            d_l = 0.0
        if abs(d_r) / max(h, 1e-9) < self.friction_cm_s and abs(s.omega_r) < 1e-6:
            d_r = 0.0

        d = 0.5 * (d_l + d_r)
        dtheta = (d_r - d_l) / self.track_cm
        dtheta += self.yaw_bias * h
        if self.yaw_noise_std > 0:
            dtheta += float(self.rng.normal(0.0, self.yaw_noise_std * math.sqrt(h)))

        # Exact arc rather than Euler: at 400 Hz the difference is small, but it
        # is a systematic error and this plant is the reference for everything.
        if abs(dtheta) < 1e-9:
            s.x += d * math.cos(s.theta)
            s.y += d * math.sin(s.theta)
        else:
            radius = d / dtheta
            s.x += radius * (math.sin(s.theta + dtheta) - math.sin(s.theta))
            s.y += radius * (math.cos(s.theta) - math.cos(s.theta + dtheta))
        s.theta = wrap_angle(s.theta + dtheta)

        # Encoders accumulate true wheel rotation.
        self._angle_l += s.omega_l * h
        self._angle_r += s.omega_r * h
        self._counts_l = int(round(self._angle_l * self.counts_per_rev / TAU))
        self._counts_r = int(round(self._angle_r * self.counts_per_rev / TAU))

    def _integrate_odometry(self) -> None:
        """Firmware dead reckoning from quantised encoder counts."""
        dc_l = self._counts_l - self._last_counts[0]
        dc_r = self._counts_r - self._last_counts[1]
        if dc_l == 0 and dc_r == 0:
            return
        self._last_counts = (self._counts_l, self._counts_r)

        rad_per_count = TAU / self.counts_per_rev
        d_l = dc_l * rad_per_count * self.r_nom_cm
        d_r = dc_r * rad_per_count * self.r_nom_cm
        d = 0.5 * (d_l + d_r)
        dtheta = (d_r - d_l) / self.track_nom_cm

        s = self.state
        if abs(dtheta) < 1e-9:
            s.odom_x += d * math.cos(s.odom_theta)
            s.odom_y += d * math.sin(s.odom_theta)
        else:
            radius = d / dtheta
            s.odom_x += radius * (math.sin(s.odom_theta + dtheta) - math.sin(s.odom_theta))
            s.odom_y += radius * (math.cos(s.odom_theta) - math.cos(s.odom_theta + dtheta))
        s.odom_theta = wrap_angle(s.odom_theta + dtheta)

        self._odom_distance_cm += abs(d)
        self._odom_rotation_rad += dtheta

    # ---------------------------------------------------------- reporting

    def describe(self) -> Dict[str, float]:
        """Truth-vs-belief summary, for the run record."""
        return {
            "true_wheel_radius_left_cm": self.r_left_cm,
            "true_wheel_radius_right_cm": self.r_right_cm,
            "nominal_wheel_radius_cm": self.r_nom_cm,
            "true_track_cm": self.track_cm,
            "nominal_track_cm": self.track_nom_cm,
            "kp": self.kp,
            "ki": self.ki,
            "radius_error_pct": 100.0 * (0.5 * (self.r_left_cm + self.r_right_cm)
                                         / self.r_nom_cm - 1.0),
        }
