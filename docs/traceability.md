# Fault-to-test traceability

Which test catches which fault, measured rather than asserted. Reproduce with:

```bash
for cfg in default regression_wheel_radius regression_wheel_imbalance \
           regression_track_width regression_pid_gain regression_command_latency; do
  python -m motion_oracle gate -c $cfg.yaml --maneuvers default --runs 10 --sequential
done
```

## The matrix

`.` = gate passed, **FAIL** = gate fired. 10 runs allowed per maneuver, sequential
stopping enabled, alpha 0.05 family-wise across all 19 gates.

| gate | golden | wheel radius +3 % | wheel imbalance 2 % | track width +3 % | PID ki ×0.3 | latency +60 ms |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| `figure_eight` / `odom_vs_camera_ate_cm` | . | **FAIL** | **FAIL** | **FAIL** | . | . |
| `figure_eight` / `odometry_distance_error_abs_pct` | . | **FAIL** | . | . | . | . |
| `figure_eight` / `loop_closure_error_cm` | . | **FAIL** | . | **FAIL** | **FAIL** | **FAIL** |
| `figure_eight` / `heading_drift_deg_per_m` | . | . | **FAIL** | . | . | . |
| `rotate_360` / `odometry_rotation_error_abs_pct` | . | **FAIL** | . | **FAIL** | . | . |
| `rotate_360` / `final_heading_error_deg` | . | **FAIL** | . | **FAIL** | **FAIL** | **FAIL** |
| `rotate_360` / `position_drift_cm` | . | . | . | . | . | . |
| `square_80` / `loop_closure_error_cm` | . | **FAIL** | **FAIL** | . | **FAIL** | **FAIL** |
| `square_80` / `odom_vs_camera_ate_cm` | . | **FAIL** | **FAIL** | **FAIL** | . | . |
| `square_80` / `odometry_rotation_error_abs_pct` | . | **FAIL** | **FAIL** | **FAIL** | . | . |
| `square_80` / `heading_drift_deg_per_m` | . | **FAIL** | **FAIL** | . | **FAIL** | **FAIL** |
| `stop_distance` / `stopping_distance_cm` | . | . | . | . | **FAIL** | **FAIL** |
| `stop_distance` / `final_position_error_cm` | . | **FAIL** | **FAIL** | . | **FAIL** | **FAIL** |
| `stop_distance` / `odometry_distance_error_abs_pct` | . | **FAIL** | . | . | . | . |
| `straight_1m` / `odometry_distance_error_abs_pct` | . | **FAIL** | . | . | . | . |
| `straight_1m` / `odom_vs_camera_ate_cm` | . | **FAIL** | **FAIL** | . | . | . |
| `straight_1m` / `final_position_error_cm` | . | **FAIL** | **FAIL** | . | **FAIL** | **FAIL** |
| `straight_1m` / `heading_drift_deg_per_m` | . | . | **FAIL** | . | . | . |
| `straight_1m` / `stopping_distance_cm` | . | . | . | . | **FAIL** | **FAIL** |
| **verdict** | **ACCEPT** | REJECT | REJECT | REJECT | REJECT | REJECT |
| **runs used** | 20 | 20 | 20 | 20 | 20 | 20 |

Twenty runs, not the fifty allowed: sequential stopping concluded after four runs
of each of the five maneuvers.

## Reading the matrix

Each fault has a **distinct signature**, which is what turns a red build into a
diagnosis rather than just bad news.

| fault | signature | interpretation |
|---|---|---|
| **wheel radius** | the *only* fault firing `odometry_distance_error_abs_pct` | the robot travels further than it counts; distance scale is wrong |
| **wheel imbalance** | the *only* fault firing `heading_drift_deg_per_m` on `straight_1m` and `figure_eight` | one wheel is larger; nominally straight motion curves |
| **track width** | rotation gates fire, *no* distance gate fires | rotation scale is wrong, distance scale is fine |
| **PID detuning** | `stopping_distance_cm` fires, *no* odometry gate fires | kinematics are correct, dynamics are not |
| **command latency** | identical to PID detuning | see below |

## What the matrix also shows

**A single maneuver is not a test suite.** `straight_1m` passes every gate under
a 3 % track-width error — the fault is invisible to straight-line motion, by
construction. A suite built around one "drive 1 m and check" test would ship it.
Conversely `rotate_360` is blind to nothing *but* rotational faults.

**`odom_vs_camera_ate_cm` on `figure_eight` is the single most valuable gate.**
It catches all three kinematic faults, because the figure eight exercises
distance, left-right balance and rotation in one path. If you can only afford
one maneuver, run that one. It is also the gate that no self-contained test could
ever implement, since it compares the robot's belief against an external
measurement.

**Latency and PID detuning are not distinguishable by this suite.** Both are
dynamics faults with the same external signature: the kinematics stay perfect and
the robot overshoots every stop. Distinguishing them would need a maneuver that
separates transport delay from loop response — a velocity step with a
time-terminated segment, measuring the delay before motion begins rather than the
distance after it ends. `straight_1m_timed` is the starting point; it is in the
library but not the default suite. This is a known gap, recorded rather than
papered over.

**`rotate_360` / `position_drift_cm` never fires.** No injected fault makes the
robot wander while rotating in place. It is retained because it guards a real
failure mode that is simply not in this fault set — a dragging caster, a seized
bearing, a chassis that is not rotating about its wheel-axle centre — but it
should be understood as an unexercised gate, not a demonstrated one.

## Coverage argument

Every fault in the injected set is caught by **at least two independent
(maneuver, metric) pairs**, and for the kinematic faults by at least five. That
redundancy matters for a release gate: a single-gate detection would mean one
flaky metric could let a regression through.

| fault | gates that fire | minimum runs to detect |
|---|:--:|:--:|
| wheel radius +3 % | 12 of 19 | 4 |
| wheel imbalance 2 % | 8 of 19 | 4 |
| track width +3 % | 5 of 19 | 4 |
| PID ki ×0.3 | 7 of 19 | 4 |
| command latency +60 ms | 7 of 19 | 4 |

## Sensitivity: the smallest fault that is caught

The matrix above uses one magnitude per fault. The smaller question — *how small
can the fault get before the suite stops noticing?* — is answered by sweeping the
magnitude and finding where detection probability reaches 90 %:

```bash
python -m motion_oracle experiment sensitivity --fault-type wheel_radius --runs 8
```

Wheel radius on `straight_1m`, 8 runs per magnitude, detection probability
estimated by bootstrap-resampling the measured runs through the full sequential
procedure:

| gate | smallest detectable at 90 % power | false-reject rate at zero fault |
|---|---|---|
| `final_position_error_cm` | **1.23 %** | 0.000 |
| `odometry_distance_error_abs_pct` | 1.43 % | 0.000 |
| `odom_vs_camera_ate_cm` | 1.45 % | 0.000 |
| `heading_drift_deg_per_m` | not detected in range | 0.000 |
| `stopping_distance_cm` | not detected in range | 0.000 |

**A wheel-radius error of about 1.2 % is the detection floor** for this maneuver
— roughly 0.4 mm on a 65 mm wheel, or 1.2 cm of undetected error per metre
driven. The 3 % regression in `regression_wheel_radius.yaml` is comfortably
above it, which is why it is caught in four runs.

Two things worth reading off that table. The two metrics that *do not* detect a
radius error are exactly the two that should not: a symmetric radius change does
not make the robot curve, and it does not change how it stops. And every gate
has a false-reject rate of zero at zero fault, which is the specificity half of
the claim — a sensitive gate that also fires on a golden build is not sensitive,
it is broken.

Run the same command with `--fault-type wheel_imbalance`, `track_width`,
`pid_gain` or `command_latency` for the other four.

## Specificity

The golden build passes all 19 gates. That is the property a gate set lives or
dies by: a suite that fires on a good build is worse than no suite, because the
team learns to ignore it.

The family-wise false-reject rate is held at 0.05 by Bonferroni-splitting alpha
across all 19 gates (0.0026 each). Without that correction, 19 gates at 0.05
each would reject roughly six good builds in ten.
