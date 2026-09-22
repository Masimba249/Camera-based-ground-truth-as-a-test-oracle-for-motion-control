# How accurate is the oracle?

Everything this project claims rests on the camera being right, so the camera is
measured rather than assumed. Reproduce all of it with:

```bash
python -m motion_oracle experiment oracle-accuracy
```

## A. Static accuracy against known positions

The marker is rendered at a grid of known poses spanning 80 % of the field of
view and measured back. On hardware the same analysis reads a CSV of
tape-measured marks (`--reference-csv`).

| quantity | value |
|---|---|
| reference points | 48 (6 × 4 grid × 2 repeats) |
| bias | +0.003, −0.004 cm |
| **RMS position error** | **0.036 cm** |
| max position error | 0.071 cm |
| 95th percentile | 0.068 cm |
| heading RMS | 0.40 deg |
| error growth off-axis | 0.008 cm per metre |

Sub-millimetre, with no meaningful trend across the arena. Note this figure
assumes the calibration is exact — see section B, which is the number that
actually matters on a real rig.

## B. Calibration error budget

This is the honest limit. Sensor noise is not what constrains a real overhead
tracker; how well the camera pose is known is. Each row perturbs only what the
*oracle believes*, while the frames are rendered with the true geometry.

| calibration error | added RMS | added max |
|---|---|---|
| mounting height off by 1 cm | 0.44 cm | 0.66 cm |
| mounting height off by 5 cm | 2.17 cm | 3.18 cm |
| **tilt off by 0.5 deg** | **2.15 cm** | 2.31 cm |
| tilt off by 2.0 deg | 8.61 cm | 9.26 cm |
| focal length off by 1 % | 1.03 cm | 1.59 cm |
| marker height off by 1 cm | 0.44 cm | 0.72 cm |
| marker height off by 3 cm | 1.30 cm | 2.01 cm |

**Tilt dominates.** At a 245 cm mounting height, an angular error θ in the
recovered camera orientation displaces the floor intersection by
`245 · tan θ` — 2.1 cm for half a degree. That is not a subtlety, it is the
single thing that decides whether the oracle is trustworthy.

Two consequences for anyone building this:

1. **Never enter the extrinsics by hand.** A tape measure and a spirit level
   will not get you to 0.1 deg. Recover them with
   `calibrate-ground-plane` from a photograph of a ChArUco board lying on the
   floor, which is good to a few hundredths of a degree because it fits dozens of
   corners at once.
2. **Measure the marker height.** It enters linearly and 1 cm costs 0.44 cm.
   Measure from the floor to the *face* of the marker, not to the top of the
   chassis.

The corresponding accuracy claim for a well-calibrated rig is therefore roughly
**0.3–0.5 cm RMS**, not 0.036 cm. The sub-millimetre figure is the algorithm's
floor; the calibration is the budget.

## C. Agreement between measurement modes

The plane-constrained and free-PnP modes run on identical frames. They share the
calibration but nothing else, so a disagreement is evidence of a geometric
problem that neither would reveal alone.

| mode | RMS | max |
|---|---|---|
| plane-constrained (`homography`) | 0.036 cm | 0.071 cm |
| free 6-DoF (`pnp`) | 0.736 cm | 1.6 cm |
| disagreement between them | 0.730 cm | — |

The plane-constrained mode is **20× more accurate**, and the reason is
structural: a 10 cm square viewed nearly fronto-parallel from 245 cm is poorly
conditioned for out-of-plane rotation, and that tilt error leaks directly into
the translation estimate. Injecting the fact that the marker rides at a known
height on a flat floor removes the ill-conditioned degree of freedom entirely.

The trade is a dependence on that fact being true. Section B quantifies what a
wrong marker height costs; a chassis that rocks by more than a couple of degrees
would favour the PnP mode.

## D. Dynamic accuracy

Static accuracy is the easy case. Measured against simulated truth *while the
robot drives a figure eight* — folding in motion blur, exposure timing and
latency compensation:

| quantity | value |
|---|---|
| RMS position error | 0.056 cm |
| max position error | 0.16 cm |
| heading RMS | 0.31 deg |
| frame yield | > 99 % |

Motion costs about 0.02 cm. Latency compensation is doing real work here: at
30 cm/s an uncompensated 35 ms pipeline delay is a **1.05 cm along-track bias**,
systematic and in the direction of travel. `oracle.compensate_latency` stamps each
sample at its estimated exposure time instead of its arrival time.

## Validating on hardware: the tape-measure protocol

The simulated numbers above are the algorithm's behaviour. On a real rig you
must establish the equivalent independently, and a tape measure is the
appropriate reference because its errors are unrelated to the camera's.

1. Mark 12–20 positions on the floor covering the arena, including the corners
   where distortion and obliquity are worst. Measure each from two fixed datum
   points and record them in `references.csv` as `x_cm, y_cm, theta_deg`.
2. Place the robot on each mark, square to the grid, and capture a frame.
3. Run:
   ```bash
   python -m motion_oracle experiment oracle-accuracy \
       --reference-csv references.csv --output results/oracle-accuracy
   ```
4. Read the Bland–Altman plot, not a correlation. A correlation coefficient is
   near 1.0 even with a 5 cm constant offset; what matters for a measurement
   reference is bias and spread, and Bland–Altman shows both directly.

**Accept the oracle if** the bias is below 0.3 cm, the 95 % limits of agreement
are within ±0.5 cm, and there is no visible trend against off-axis distance. A
trend means the extrinsics are wrong — go back to
`calibrate-ground-plane`.

Remember the tape measure has its own error, realistically ±0.2 cm on a floor
mark. The comparison bounds the *combined* error of both instruments, which makes
it a conservative check on the oracle alone. That is the right direction to be
conservative in.

## The second independent source

A forward-looking stereo camera on the robot gives an estimate that shares
nothing with the overhead view: different optics, different mounting, different
failure modes, drift along the path rather than fixed in the room.

Measured on the synthetic scene, ORB stereo VO recovers a 100 cm straight drive
to within about 2 %, tracking 98 % of frames. It will never beat a calibrated
overhead camera on absolute position, and it is not used for that.
`stereo_vo.cross_validate` compares *incremental* displacement over short
windows, where a systematic scale error in either instrument would have to be
matched by an unrelated error in the other for them to agree.

One finding worth recording: with a **floor-only** scene the same pipeline
under-reads by about 7 %. Coplanar points are a degenerate configuration for
`solvePnP` — the pose is determined only up to a homography ambiguity. That is a
property of the geometry, not of the simulator, so a real rig pointed at a
featureless floor would suffer it too. Point the stereo camera where it can see
vertical structure.

## Summary

| claim | value | limited by |
|---|---|---|
| algorithm accuracy, static | 0.036 cm RMS | corner localisation |
| algorithm accuracy, moving | 0.056 cm RMS | motion blur, timing |
| **realistic rig accuracy** | **0.3–0.5 cm RMS** | **extrinsic calibration** |
| heading | 0.3–0.4 deg RMS | marker size in pixels |

Against acceptance limits in the 1–5 cm range, that leaves roughly a 10:1 margin
between the measurement and the thing being measured — which is the ratio a
measurement system needs before its verdicts mean anything.
