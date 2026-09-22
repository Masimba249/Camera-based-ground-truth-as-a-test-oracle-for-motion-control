# Design

## The problem

A mobile robot's odometry says it drove 1 m. How do you know it did?

You cannot ask the robot. Its odometry is derived from the same wheel encoders
and the same kinematic constants that produced the motion, so it is *internally
consistent by construction* and stays consistent no matter how wrong those
constants are. Fit wheels 3 % larger than the firmware believes, and the robot
commands `omega = v / r_nominal`, integrates `distance = counts * r_nominal`,
stops when it believes it has gone 100 cm, has actually gone 103 cm, and reports
complete success. Every internal check agrees. This is the **test oracle
problem**: the system under test cannot supply the ground truth needed to judge
it.

The second half of the problem is statistical. Physical tests are noisy. One run
of a mobile robot tells you almost nothing — the same build on the same floor
produces a spread of a few millimetres to a few centimetres depending on slip,
floor texture and where the wheels happened to start. So "did this build pass?"
is a question about a *distribution*, and answering it needs a principled rule
for how many runs to take.

## The two answers

**An independent measurement.** A ceiling-mounted camera watches an ArUco marker
on the robot. Its accuracy depends on the camera calibration, the ground-plane
geometry and the printed marker — all established before the robot moves, and
none of them shared with the drivetrain. A wheel-radius error cannot move it.

**A sequential decision rule.** A Wald sequential probability ratio test consumes
run results one at a time and stops the moment the evidence is conclusive,
which is typically 40–50 % sooner than a fixed-count test at the same error
rates.

## Architecture

```
                 ┌──────────────────────────────────────────┐
                 │            maneuvers/library             │
                 │  straight, rotate, square, figure eight  │
                 └────────────────────┬─────────────────────┘
                                      │ commanded twists
                                      v
  ┌────────────────┐        ┌──────────────────┐       ┌──────────────────┐
  │ robot/backend  │<──────>│  runner/session  │<─────>│  vision/oracle   │
  │ sim | ros2 |   │  odom  │  place, execute, │ frames│ ArUco -> floor   │
  │ serial         │        │  record, abort   │       │ pose in cm       │
  └────────────────┘        └────────┬─────────┘       └──────────────────┘
                                     │ three trajectories
                                     v
                          ┌──────────────────────┐
                          │  metrics/trajectory  │
                          │ ATE, drift, stopping │
                          └──────────┬───────────┘
                                     │ one number per run per metric
                                     v
                          ┌──────────────────────┐
                          │   stats/acceptance   │
                          │  SPRT + CI + limits  │
                          └──────────┬───────────┘
                                     v
                       report/  →  HTML, JUnit XML, exit code
```

Nothing below `runner` knows what a robot is. Nothing above `vision` knows what
a camera is. That is what lets the same suite run against the simulator in CI
and against hardware on the bench with one flag changed.

## Three trajectories, three questions

Every run records three time-stamped tracks in the floor frame, and the value of
the project is in keeping them apart:

| Track | Source | Question it answers |
|---|---|---|
| **commanded** | the maneuver definition | what should have happened |
| **odometry** | the robot | what the robot *believes* happened |
| **camera** | the oracle | what *actually* happened |
| *truth* | simulator only | is the oracle itself right? |

* `camera` vs `commanded` — did the robot do what it was told? This is the
  customer-facing question, and the acceptance limits are written against it.
* `camera` vs `odometry` — does the robot know what it did? **No self-contained
  test can ask this.** It is the comparison the oracle uniquely enables, and it
  is where a kinematic calibration fault shows up most sharply.
* `camera` vs `truth` — is the oracle right? Available only in simulation, where
  the answer is known exactly. On hardware it is replaced by the tape-measure
  study in [accuracy.md](accuracy.md).

## Decisions worth explaining

### Maneuvers terminate on the robot's own odometry, not on a timer

A real robot does not drive "1 m" by driving for 3.33 seconds. It drives until
*its own odometry* says it has gone 1 m. That single choice is what makes the
oracle indispensable rather than merely convenient: under a wheel-radius error
the robot stops the instant it believes it is done, and is 3 cm past the mark,
and nothing on board disagrees. Time-terminated variants are provided too, as
they separate a kinematic fault (visible in distance mode) from a
velocity-tracking fault (visible in time mode).

### The plane constraint is exploited, not re-estimated

Two measurement modes are implemented. `pnp` solves the full 6-DoF marker pose
from its four corners. `homography` back-projects the corners onto the
horizontal plane at the marker's known height. Measured across the arena, the
plane-constrained mode is about **an order of magnitude more accurate**
(sub-millimetre against ~5 mm): a small, nearly fronto-parallel square is poorly
conditioned for out-of-plane rotation, and that tilt error leaks straight into
the translation estimate. The price is a dependence on the marker height being
known, which [accuracy.md](accuracy.md) quantifies rather than assumes.

### The marker is not on the floor

A naive overhead tracker maps pixels to the floor with one homography and
reports the marker centre as the robot position. The marker is 12 cm up, on top
of the robot. At a 245 cm mounting height that displaces a robot 117 cm off-axis
by **6 cm** — larger than the tolerances being policed, growing linearly with
off-axis distance, and *systematic*, so averaging over runs will not remove it.
The oracle intersects each back-projected ray with the plane at the marker's
actual height and then drops it vertically onto the floor.

### Distance is not the sum of the steps

Summing `|p[i+1] - p[i]|` over noisy samples is badly biased upwards: noise adds
length in every direction and never removes any. A robot standing still for two
seconds at 30 Hz accumulates about **14 cm of pure fiction**, and a run at
8 cm/s over-reports by 14 %. Since the headline metric
`odometry_distance_error_abs_pct` compares exactly this length against odometry,
and the fault being hunted is a 3 % discrepancy, that bias would swamp the
result. `geometry.measured_path_length` applies Savitzky-Golay smoothing, a
deadband at the noise floor, and a quadrature debias using the exact difference-
kernel energy of the smoother; residual bias is under 0.2 % for straight, curved,
slow and stationary motion alike.

### Alignment is rigid, never scaled

Comparing two trajectories requires removing the arbitrary offset between their
frames. Fitting a *scale* as well would absorb a wheel-radius error — precisely
the fault being hunted. `umeyama_se2` therefore defaults to rigid-only, and the
acceptance path additionally regenerates the commanded trajectory from the
measured start pose so that no fitting is needed at all.

### Void runs are not failed runs

A run that leaves the camera's field of view, or loses the marker for longer than
the abort threshold, carries no information about the build. It is *void*. Void
runs are repeated, never counted, and never entered into the statistics — letting
them silently shrink the sample size would quietly weaken the test.

### Limits are per maneuver

A golden build closes an 80 cm square to about 7 cm (four corner overshoots
accumulate) and a 1 m straight line to about 1 cm (none do). One shared
`final_position_error_cm` limit would have to be loose enough for the square, and
would then be blind to a robot missing a straight line by 6 cm.

### Multiplicity is corrected

Five maneuvers with four gates each is nineteen simultaneous hypothesis tests.
At an uncorrected alpha of 0.05 each, the family-wise false-reject rate would be
above 60 % — roughly two good builds in three rejected. Alpha is Bonferroni-split
across every (maneuver, metric) pair. Beta is deliberately *not* split: the union
of failure modes only makes it harder for a bad build to escape.

## What is simulated and what is not

The simulator exists so the whole pipeline can be exercised, tested and
demonstrated without the rig, and so that studies needing hundreds of runs are
practical at all. It is not a stand-in for the vision code:

* The synthetic camera renders **real ArUco markers** into a real 8-bit image
  with a textured floor, true projective geometry, lens distortion, motion blur,
  sensor noise and dropped frames. The oracle runs on those pixels unchanged.
* The plant has separate *true* and *believed* kinematic parameters, a per-wheel
  PI velocity loop around a first-order motor model, quantised encoders, slip and
  yaw disturbance.
* The only thing that differs between a simulated run and a hardware run is
  where the frames and the wheel commands come from.

Two rendering shortcuts are taken, both documented at their call sites: the
marker's four corners are distorted exactly and its interior is filled by a local
homography (sub-hundredth-of-a-pixel error, ~50× faster), and sensor noise is
drawn over the marker neighbourhood rather than the whole frame unless
`full_frame_noise=True`.

## Further reading

* [accuracy.md](accuracy.md) — how good the oracle is, and what limits it
* [statistics.md](statistics.md) — the decision procedure in detail
* [calibration.md](calibration.md) — the procedure for a real rig
* [traceability.md](traceability.md) — which test catches which fault
* [hardware.md](hardware.md) — bill of materials and physical setup
