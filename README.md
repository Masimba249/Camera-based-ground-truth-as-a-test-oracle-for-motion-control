# Camera-based ground truth as a test oracle for motion control

**If the robot's odometry says it drove 1 m, how do you know it actually did?
And how many test runs does it take to accept or reject a software release?**

You cannot ask the robot. Its odometry comes from the same encoders and the same
kinematic constants that produced the motion, so it is internally consistent by
construction and stays consistent no matter how wrong those constants are. Fit
wheels 3 % larger than the firmware believes: the robot stops the instant it
believes it has driven 100 cm, has actually driven 103 cm, and *every signal
available to it agrees it did the right thing*.

This project builds the two things needed to catch that:

1. **An independent measurement.** A ceiling-mounted Raspberry Pi camera watching
   an ArUco marker, calibrated to report the robot's position and heading in
   centimetres. Its accuracy depends on the camera calibration and the printed
   marker — nothing shared with the drivetrain.
2. **A decision rule with a run count.** A Wald sequential probability ratio test
   that consumes runs one at a time and stops the moment the evidence is
   conclusive.

Everything runs today with no hardware. The simulator renders real ArUco markers
into real images, so the vision code under test is the same code that will run on
the Pi.

## Demo

[![The Waveshare UGV Beast driving in Gazebo while RViz shows its odometry, the camera oracle and the true path](docs/media/video_demo.gif)](docs/media/video_demo.webm)

The Waveshare UGV Beast, driven from the keyboard in Gazebo (right), while RViz
(left) draws three tracks of the same motion: **red** is the robot's own wheel
odometry, **green** is the overhead-camera oracle and **blue** is Gazebo's
ground truth. Shown at 2× speed; click it for the full 82-second recording
([`video_demo.webm`](docs/media/video_demo.webm)). To run it yourself, see
[Gazebo + RViz rig](#gazebo--rviz-rig-the-waveshare-ugv-beast).

### Demo 2

[![A second keyboard-driven run of the Waveshare UGV Beast in Gazebo, with RViz showing odometry, the camera oracle and the true path](docs/media/video_demo_2.gif)](docs/media/video_demo_2.webm)

A second keyboard-driven run on the same rig, with the same colours in RViz. Shown
at 2× speed; click it for the full 44-second recording
([`video_demo_2.webm`](docs/media/video_demo_2.webm)).

---

## Results

**The oracle**

| | |
|---|---|
| static accuracy vs known positions | **0.036 cm RMS**, 0.071 cm max |
| accuracy while moving | **0.056 cm RMS**, 0.31 deg heading |
| realistic accuracy on a real rig | **0.3–0.5 cm**, limited by extrinsic calibration |
| plane-constrained vs free PnP | **20× more accurate** (0.036 cm vs 0.736 cm) |
| unaffected by the fault being measured | 0.035–0.064 cm across every regression |

**The statistics** — sequential vs fixed-sample at matched error rates:

| effect size (Δ/σ) | fixed-n | SPRT, good build | saving |
|---|---|---|---|
| 0.50 | 36 runs | 18.4 | **49 %** |
| 0.75 | 17 runs | 9.2 | **46 %** |
| 1.00 | 11 runs | 5.9 | **46 %** |
| 1.35 | 7 runs | 4.2 | **40 %** |
| 2.00 | 4 runs | 3.3 | 18 % |

That last row is the honest caveat. On the gates in this suite the effect size
is around 2σ — the limits were deliberately set three standard deviations above
the golden mean — so a *correctly sized* fixed-n test needs only four runs and
the sequential design saves nothing against it. Its value is against the run
count a team would actually have picked: five runs already meets the error
rates, so a habitual 30-run suite spends 25 runs per release buying nothing,
and the sequential test gets there in 4.1 without anyone having to know in
advance which fixed count was right. `experiment sprt-vs-fixed` says which case
a given gate falls into rather than leaving it to be inferred.

**The gate** — five injected regressions, all caught, golden build clean:

| build | verdict | runs used |
|---|---|---|
| golden | **ACCEPT** (19/19 gates pass) | 20 |
| wheel radius +3 % | REJECT (12 gates fire) | 20 |
| wheel imbalance 2 % | REJECT (8 gates fire) | 20 |
| track width +3 % | REJECT (5 gates fire) | 20 |
| PID `ki` ×0.3 | REJECT (7 gates fire) | 20 |
| command latency +60 ms | REJECT (7 gates fire) | 20 |

Twenty runs, not the fifty allowed — sequential stopping concluded after four
runs of each of five maneuvers. Each fault has a **distinct signature**, so a red
build is a diagnosis rather than just bad news; see
[docs/traceability.md](docs/traceability.md).

**Sensitivity** — sweeping the fault magnitude down until detection fails, the
smallest wheel-radius error caught with 90 % power is **1.23 %**: about 0.4 mm on
a 65 mm wheel, or 1.2 cm of undetected error per metre driven. False-reject rate
at zero fault: 0.000.

---

## Try it

```bash
pip install -r requirements.txt
python -m motion_oracle demo
```

Runs the whole pipeline twice — golden build and a 3 % wheel-radius regression —
and prints the verdicts. Takes about a minute and writes a self-contained HTML
report for each.

```bash
python -m motion_oracle maneuvers                 # the maneuver library
python -m motion_oracle check                     # oracle self-test
python -m motion_oracle gate --runs 20 --sequential   # the CI entry point
python -m motion_oracle experiment sensitivity --fault-type wheel_radius
```

Exit codes: `0` accepted, `1` rejected, `2` rig or tooling error, `3` inconclusive.

---

## How it works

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

Every run records three time-stamped trajectories, and keeping them apart is
where the value is:

* **camera vs commanded** — did the robot do what it was told?
* **camera vs odometry** — does the robot *know* what it did? No self-contained
  test can ask this. It is where a kinematic fault shows up most sharply.
* **camera vs truth** — is the oracle itself right? Simulation only; on hardware
  a tape measure takes its place.

One design choice does most of the work: **maneuvers terminate on the robot's own
odometry, not on a timer.** A real robot does not drive "1 m" by driving for
3.33 seconds — it drives until its own odometry says it is done. That is what
makes the external measurement indispensable rather than merely convenient.

---

## Hardware

Under £120 for the measurement side.

| item | notes |
|---|---|
| Raspberry Pi 5 + Camera Module 3 | ~20 ms/frame at 1536×864 |
| 2 m CSI ribbon cable | the stock 15 cm cable will not reach a ceiling |
| Rigid ceiling mount | a 0.5 deg sag costs 2.1 cm of position error |
| Printed ChArUco board (A3, foam-backed) | intrinsic + ground-plane calibration |
| Printed ArUco marker, 10 cm | mounted flat and level on the robot |
| Any differential-drive robot with encoders | ROS 2, serial, or bring your own backend |

At 245 cm the standard lens covers a 3.2 × 1.8 m arena at 0.21 cm/px. Full
details, timing requirements and a `picamera2` frame-source example are in
[docs/hardware.md](docs/hardware.md).

**Calibrate before measuring.** [docs/calibration.md](docs/calibration.md) is a
six-step procedure with an accept/reject criterion at every step. Skipping it
produces numbers that look fine and are wrong.

---

## Using it on real hardware

```bash
# 1. Print the targets, then measure them with a ruler
python -m motion_oracle make-board  -o print/charuco.png
python -m motion_oracle make-marker --id 7 -o print/marker7.png

# 2. Calibrate the camera in its final mounted position
python -m motion_oracle calibrate-intrinsics calib/*.jpg -o calibration/intrinsics.yaml
python -m motion_oracle calibrate-ground-plane floor.jpg \
    --intrinsics calibration/intrinsics_camera.yaml -o calibration/ground_plane.yaml

# 3. Verify the oracle sees what you think it sees
python -m motion_oracle check --plane calibration/ground_plane.yaml --image frame.jpg

# 4. Run the gate against the real robot
python -m motion_oracle gate --backend ros2 -c hardware_pi.yaml \
    --plane calibration/ground_plane.yaml --runs 20 --sequential
```

A ROS 2 package in [`ros2_ws/`](ros2_ws/src/motion_oracle_ros) provides an
`oracle_node` that publishes ground truth as a pose topic (for rviz and rosbag)
and an `acceptance_node` that runs the whole suite and exits with a CI-actionable
code.

---

## Gazebo + RViz rig: the Waveshare UGV Beast

A real-time 3D stand-in for the bench: the **Waveshare UGV Beast PT** (tracked)
under a simulated overhead camera in Gazebo Harmonic. The robot is built from
the manufacturer's STEP model in `UGV Files/`: its track geometry for the
physics, and the CAD model itself for the visual. It offers the same `/cmd_vel`
and `/odom` as the real robot, so the suite that runs here is the one that runs
on the bench. Needs ROS 2 Humble with `ros_gz` (`ros-humble-ros-gzharmonic`).

```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash

# Gazebo + RViz: camera image and three tracks - odometry (red),
# camera oracle (green), Gazebo truth (blue)
ros2 launch motion_oracle_ros gazebo.launch.py
ros2 run teleop_twist_keyboard teleop_twist_keyboard     # drive it by hand

# the acceptance suite against the simulated Beast
ros2 launch motion_oracle_ros acceptance.launch.py backend:=gazebo \
    config:=gazebo.yaml use_sim_time:=true build_id:=sim-golden

# inject a regression the firmware does not know about: sprockets 3 % larger
ros2 launch motion_oracle_ros gazebo.launch.py wheel_radius_scale:=1.03
```

* **The world is generated** from `motion_oracle/configs/gazebo.yaml` (camera
  pose, field of view, resolution; marker id, size, height), so the oracle's
  ground plane and the simulated camera are one description.
* **Tracks**: 44.5 mm wide, 143.9 mm apart, 125 mm ground contact, all measured
  from the CAD model. Gazebo's TrackedVehicle drives the belts on that *real*
  geometry.
* **Firmware**: `ugv_firmware_node` plays the Beast's ESP32. It splits `/cmd_vel`
  into belt speeds and integrates `/odom` with the geometry it *believes*,
  through a 75 ms motor lag. Faults change only the physical side:
  `wheel_radius_scale` (sprocket) and `track_width_scale`.
* **Skid-steer calibration**: tracks scrub sideways when turning, so the
  firmware uses an *effective* track width (`odometry.nominal_track_width_m`,
  0.1596 m), calibrated by spinning in place against ground truth. Calibrate
  the real Beast the same way, with the camera oracle as the reference.
* **Marker**: on a mast at 27 cm, 1.8 cm above the pan-tilt camera, centred over
  the track contact. Mount the real one the same way, or change `marker:` in
  the config to match.
* The `gazebo` backend runs on simulation time, teleports the robot onto each
  maneuver's start mark, and records Gazebo's true pose, so every run also gets
  a camera-vs-truth track.

---

## Repository layout

```
motion_oracle/
  geometry.py          SE(2) maths, noise-corrected path length
  types.py             trajectories and the on-disk run record
  config.py            typed configuration, per-maneuver gates, fault injection
  vision/              calibration, ground plane, ArUco, the oracle, stereo VO
  sim/                 differential-drive plant, synthetic overhead + stereo cameras
  robot/               backends: simulator, ROS 2, serial
  maneuvers/           the standard maneuver library
  runner/              test runner, abort conditions, result store
  metrics/             time/frame alignment, ATE, drift, stopping distance
  stats/               intervals, TOST, SPRT, power/ASN, the acceptance gate
  experiments/         the three evaluation studies
  report/              plots, self-contained HTML, JUnit XML
  configs/             default rig + five injected regressions + hardware overlay
docs/                  design, accuracy, statistics, calibration, traceability
tests/                 117 tests, all on the simulator, no hardware needed
ros2_ws/               ROS 2 package
scripts/               printable marker sheet, full-study reproduction
```

`tests/test_hardware_path.py` deserves a mention: it drives the runner through a
fake backend that behaves the way hardware does — no batch frame drain, latest
frame only, cannot teleport the robot. That path is invisible to every other
test, and a bug in it cost the entire coast window (and therefore every
stopping-distance measurement) before it was caught.

---

## Documentation

| | |
|---|---|
| [design.md](docs/design.md) | architecture and the decisions worth explaining |
| [accuracy.md](docs/accuracy.md) | how good the oracle is, and what limits it |
| [statistics.md](docs/statistics.md) | the decision procedure, and what it saves |
| [calibration.md](docs/calibration.md) | six-step procedure with accept criteria |
| [traceability.md](docs/traceability.md) | which test catches which fault |
| [characterisation.md](docs/characterisation.md) | where the acceptance limits came from |
| [hardware.md](docs/hardware.md) | bill of materials, mounting, timing |

---

## Three things that were harder than they look

**The marker is not on the floor.** A naive overhead tracker maps pixels to the
floor with one homography and reports the marker centre as the robot's position.
The marker is 12 cm up, on the robot. At a 245 cm mounting height that displaces
a robot 117 cm off-axis by **6 cm** — bigger than the tolerances being policed,
growing linearly with off-axis distance, and *systematic*, so averaging over runs
will not remove it.

**Distance is not the sum of the steps.** Summing `|p[i+1] − p[i]|` over noisy
samples is biased upwards, because noise adds length in every direction and
removes none. A robot standing still for two seconds at 30 Hz accumulates **14 cm
of pure fiction**, and a slow run over-reports by 14 %. The headline metric
compares exactly this length against odometry to find a 3 % discrepancy, so the
bias would have swamped the result. Fixed with Savitzky-Golay smoothing, a
deadband at the noise floor, and a quadrature debias using the exact
difference-kernel energy of the smoother — residual bias under 0.2 % for straight,
curved, slow and stationary motion alike.

**Nineteen gates is nineteen hypothesis tests.** Five maneuvers with four gates
each, at an uncorrected α of 0.05, would reject roughly six good builds in ten.
Alpha is Bonferroni-split across every (maneuver, metric) pair; beta deliberately
is not, because the union of failure modes only makes it harder for a bad build
to escape.

---

## What is claimed, and what is not

* The simulated accuracy figures are the *algorithm's* behaviour. On real
  hardware the limit is extrinsic calibration, and the honest claim is
  0.3–0.5 cm — quantified in [accuracy.md](docs/accuracy.md) rather than assumed.
* The SPRT's realised error rates are **measured by Monte Carlo**, not quoted
  from Wald's formulas. Truncating at `n_max` inflates α above nominal at small
  effect sizes, and the study reports it when it happens.
* Confidence intervals computed under a sequential stopping rule are not exactly
  valid. The *decision* carries the guarantee; the intervals are reported as
  effect sizes, over exactly the runs the decision consumed.
* Command latency and PID detuning are **not distinguishable** by the current
  suite — both are dynamics faults with the same external signature. Recorded as
  a known gap in [traceability.md](docs/traceability.md), with the maneuver that
  would separate them.
* Stereo visual odometry is a cross-check on *incremental* motion, not an
  absolute reference. It drifts, and on a floor-only scene it under-reads by ~7 %
  because coplanar points are degenerate for PnP.

---

## Development

```bash
pip install -r requirements-dev.txt
pytest tests -v        # 117 tests, ~5 minutes, no hardware
flake8 motion_oracle tests
make help
```

CI runs the full suite on Python 3.9/3.11/3.12 and then runs the acceptance gate
itself: the golden build must be accepted and every injected regression must be
rejected. That is the test that the test suite works.

### Debian/Ubuntu package

`debian/` builds `python3-motion-oracle` with dh-python/pybuild. It needs
OpenCV >= 4.8, so Ubuntu 26.04 or Debian 13 and later.

```bash
git clone <this repo> motion-oracle-1.0.0  # dpkg wants <source>-<version>
tar --exclude=motion-oracle-1.0.0/debian --exclude-vcs -czf motion-oracle_1.0.0.orig.tar.gz motion-oracle-1.0.0
cd motion-oracle-1.0.0
sudo mk-build-deps -ir debian/control
dpkg-buildpackage -us -uc                 # also runs the test suite
sudo autopkgtest ../python3-motion-oracle_*.deb ./ -- null
```

The autopkgtests in `debian/tests/` run the test suite against the *installed*
package on every supported Python, then run the acceptance gate through
`/usr/bin/motion-oracle`. CI does the same in the `debian-package` job.

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and
conventions, and look for issues labelled `good first issue`.

---

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).
