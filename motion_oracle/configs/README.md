# Configurations

Every file here is an **overlay on `default.yaml`**, not a standalone config.
Loading merges the named file over the defaults, so a regression config only has
to state what it changes:

```yaml
build_id: rc-wheel-radius-3pct
fault:
  wheel_radius_scale: 1.03
```

That is the whole of `regression_wheel_radius.yaml`. Everything else — the plant,
the camera, the acceptance limits — comes from `default.yaml`, which means a
regression run differs from a golden run in exactly one parameter and nothing
else can drift between them.

| file | what it is |
|---|---|
| `default.yaml` | the baseline rig and the acceptance limits. Start here. |
| `regression_wheel_radius.yaml` | fitted wheels 3 % larger than the firmware believes |
| `regression_wheel_imbalance.yaml` | left wheel 2 % larger than the right |
| `regression_track_width.yaml` | wheel separation 3 % wider than assumed |
| `regression_pid_gain.yaml` | velocity-loop integral gain detuned to 30 % |
| `regression_command_latency.yaml` | 60 ms added to every velocity command |
| `hardware_pi.yaml` | overlay for a real Raspberry Pi rig |

## Overriding without editing a file

Any value can be set from the command line, which is how CI injects a fault
without touching the repository:

```bash
python -m motion_oracle gate --set fault.wheel_radius_scale=1.02
python -m motion_oracle gate --fault ki_scale=0.5 --build-id rc-7
python -m motion_oracle config           # print the fully resolved result
```

Values parse as YAML scalars, so `true`, `3`, `0.03` and `[1, 2]` all do the
sensible thing. Unknown keys are **rejected**, not ignored: a typo in a config
must not silently leave a parameter at its default, because on a test rig that
becomes a result nobody can reproduce.

## Truth versus belief

Two sections describe the drivetrain, and the difference between them is the
whole point of the project:

* `robot:` is the **plant** — what the wheels physically are.
* `odometry:` is the **firmware's belief** — what the wheels are assumed to be
  when converting a body twist into wheel setpoints and when integrating encoder
  counts.

In the golden build they agree. A `fault:` entry perturbs only the plant, so the
firmware's odometry stays perfectly self-consistent and perfectly wrong. No
amount of introspection by the robot can detect it; only an external measurement
can.

## The acceptance section

`limits:` are fallback bounds for any maneuver not named elsewhere. `gates:`
names, per maneuver, exactly which metrics are gated and with what bounds.

Per-maneuver gating is a correctness requirement rather than a convenience. A
golden build closes an 80 cm square to about 7 cm and a 1 m straight line to
about 1 cm, because the square accumulates four corner overshoots and the line
accumulates none. One shared limit would have to be loose enough for the square
and would then be blind to a robot missing a straight line by 6 cm.

See [../docs/characterisation.md](../docs/characterisation.md) for where those
numbers came from and [../docs/traceability.md](../docs/traceability.md) for
which fault each gate catches.

**The limits in `default.yaml` describe the simulated rig.** Real hardware will
differ; floor friction, wheel compliance and motor tuning all move the golden
distribution. Re-characterise on your own robot before trusting them —
[../docs/calibration.md](../docs/calibration.md) step 6 walks through it.
