# Contributing

Thanks for your interest. This project answers a narrow question: *did the robot
actually do what its odometry says, and how many runs does it take to be sure?*
Contributions that make that answer more accurate, more general (other markers,
other drivetrains, other simulators) or easier to reproduce are very welcome.

You do not need a robot or a camera. The whole pipeline (vision, runner, metrics,
statistics) runs on the simulator, and so does CI.

## Where to start

* Issues labelled
  [`good first issue`](https://github.com/Masimba249/Camera-based-ground-truth-as-a-test-oracle-for-motion-control/labels/good%20first%20issue)
  are scoped to one module and include pointers to the files involved.
* Issues labelled
  [`help wanted`](https://github.com/Masimba249/Camera-based-ground-truth-as-a-test-oracle-for-motion-control/labels/help%20wanted)
  are larger and touch several modules. Comment on the issue before starting
  so we can agree on a design first.
* For a new idea, open a feature request before writing code. A short
  discussion up front is cheaper than reworking a finished pull request.

To claim an issue, comment on it. If you stop working on it, say so, so someone
else can pick it up.

## Setting up

Python 3.9 or newer.

```bash
git clone https://github.com/Masimba249/Camera-based-ground-truth-as-a-test-oracle-for-motion-control.git
cd Camera-based-ground-truth-as-a-test-oracle-for-motion-control
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m motion_oracle demo       # golden build accepted, regression rejected
```

On a headless machine (a server, WSL without a display, CI) swap OpenCV for the
headless build, as CI does:

```bash
pip uninstall -y opencv-python && pip install opencv-python-headless
```

Hardware extras (`requirements-hardware.txt`) and the ROS 2 package in
`ros2_ws/` are only needed if you are working on those backends.

## Before you open a pull request

Run the same checks CI runs:

```bash
make lint          # flake8, reads .flake8 - identical to CI
make test          # full suite, ~5 minutes
make test-fast     # skips the frame-rendering tests while you iterate
```

Without `make` (for example on Windows), run the commands directly:

```bash
python -m flake8 motion_oracle tests scripts
python -m pytest tests -v
```

Pass flake8 with no extra flags. The settings live in `.flake8`, and anything
passed on the command line makes your local result differ from CI.

CI also runs the **acceptance gate**: the golden build must be ACCEPTED and every
injected regression in `motion_oracle/configs/regression_*.yaml` must be REJECTED. If your
change touches the oracle, metrics, statistics or simulator, check this locally:

```bash
make gate          # golden build, expect exit code 0
make regressions   # each regression, expect exit code 1
```

Exit codes are `0` accepted, `1` rejected, `2` tooling error, `3` inconclusive.

## Conventions

These conventions prevent bugs this project has already had once.

* **Units.** Positions are in centimetres, angles in radians and time in seconds,
  everywhere inside the package. Physical plant constants (wheel radius, track
  width) are written in metres in the config files and converted once, at load
  time. Convert to degrees only when reporting. See the docstring at the top of
  `motion_oracle/geometry.py`.
* **Truth, belief and measurement stay separate.** In the simulator, *truth* is
  the hardware actually fitted, *belief* is what the firmware assumes, and
  *measurement* is what the camera sees. A fault changes only the truth. A new
  plant must keep this separation, or injected regressions will become
  invisible to the test that is supposed to catch them. See
  `motion_oracle/sim/diffdrive.py`.
* **Reject, don't guess.** The oracle drops a measurement it cannot trust
  (high reprojection error, blur) instead of returning a plausible number. A
  missing sample leaves a visible gap in the record, while a bad one becomes a
  fake data point. Keep that property in new detectors and backends.
* **Never fall back silently.** A backend that cannot connect raises
  `BackendError`. It must never quietly fall back to the simulator.
* **Seed everything.** Tests take randomness from the `rng` fixture or from an
  explicit seed, so a failure can be reproduced from the test name alone. Use
  the `quiet_config` fixture for exact-geometry assertions and the noisy
  default for statistical ones.
* **Tests for new behaviour.** Every new detector, plant or backend comes with
  tests that run on the simulator. Mark slow, frame-rendering tests with
  `@pytest.mark.slow`.
* **Style.** flake8 with a 95-column limit. Write docstrings that explain *why*
  as well as what; the existing modules show the tone.

## Pull requests

* Keep each pull request to one change. A refactor and a feature are easier to
  review as two pull requests.
* Explain in the description what changed, why, and how you tested it. If the
  oracle's accuracy or the gate's run counts change, include the before/after
  numbers.
* Update the relevant file in `docs/` when you change behaviour that is
  documented there. `docs/traceability.md` lists which test catches which
  fault, so a new fault or maneuver belongs there as well.
* CI must pass before review.

## Reporting bugs

Use the bug report template. The most useful bug reports include the exact
command, the config file and seed used, and the console output. For
gate-verdict problems, also attach `report.html` or `junit.xml` from
`results/`.

## Licence

This project is GPL-3.0-or-later. By submitting a contribution you agree that it
is released under the same licence.
