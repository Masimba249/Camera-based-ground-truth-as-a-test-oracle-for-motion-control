# Golden-build characterisation

Where the numbers in `motion_oracle/configs/default.yaml` come from. Limits were not guessed;
they were derived from 10 runs of every maneuver on the golden build and on each
injected regression.

Reproduce with:

```bash
python -m motion_oracle run --maneuvers all --runs 10 --build-id golden
python -m motion_oracle run -c regression_wheel_radius.yaml --maneuvers all --runs 10
# ... and so on for each regression config
```

## The procedure

1. **Run the golden build** 10 times on each maneuver and record the mean and
   standard deviation of every metric.
2. **Run each regression** 10 times on each maneuver.
3. **Set each limit** above the golden mean by at least three run-to-run standard
   deviations, and comfortably below the smallest regression that must be caught.
4. **Set each indifference zone** to roughly 40 % of the gap between the golden
   mean and the limit — wide enough that the sequential test terminates in a
   sensible number of runs, narrow enough that the specification still means
   something.
5. **Verify** with [traceability.md](traceability.md): golden passes every gate,
   every regression fires at least two.

The order matters. Choosing limits *before* characterising produces a suite that
either fails the golden build or cannot detect anything, and there is no way to
tell which without doing step 1 anyway.

## Measured values

Ten runs per cell. Golden is reported as mean ± sd; the regression columns are
means. Bold marks the cells that drive each gate.

### straight_1m

| metric | golden | sd | radius +3 % | imbal 2 % | track +3 % | ki ×0.3 | limit |
|---|---|---|---|---|---|---|---|
| `odometry_distance_error_abs_pct` | 0.235 | 0.318 | **3.38** | 0.24 | 0.37 | 0.17 | 1.5 |
| `odom_vs_camera_ate_cm` | 0.315 | 0.183 | **2.40** | **4.91** | 0.29 | 0.34 | 1.2 |
| `final_position_error_cm` | 1.029 | 0.166 | **4.01** | **5.99** | 1.26 | **2.91** | 2.5 |
| `heading_drift_deg_per_m` | 0.661 | 0.367 | 0.76 | **6.88** | 1.07 | 0.96 | 3.0 |
| `stopping_distance_cm` | 0.634 | 0.186 | 0.53 | 0.64 | 0.69 | **1.67** | 1.5 |

### rotate_360

| metric | golden | sd | radius +3 % | imbal 2 % | track +3 % | ki ×0.3 | limit |
|---|---|---|---|---|---|---|---|
| `odometry_rotation_error_abs_pct` | 0.037 | 0.140 | **2.97** | 0.04 | **2.95** | 0.07 | 1.5 |
| `final_heading_error_deg` | 2.290 | 0.625 | **13.64** | 1.58 | **8.22** | **6.41** | 5.0 |
| `position_drift_cm` | 0.216 | 0.044 | 0.27 | 0.30 | 0.20 | 0.25 | 2.0 |

### square_80

| metric | golden | sd | radius +3 % | imbal 2 % | track +3 % | ki ×0.3 | limit |
|---|---|---|---|---|---|---|---|
| `loop_closure_error_cm` | 7.233 | 1.337 | **19.91** | **15.99** | 2.63 | **22.58** | 13.0 |
| `odom_vs_camera_ate_cm` | 0.493 | 0.332 | **6.62** | **16.24** | **6.96** | 0.66 | 2.2 |
| `odometry_rotation_error_abs_pct` | 0.062 | 0.166 | **3.00** | **6.34** | **2.88** | 0.03 | 1.5 |
| `heading_drift_deg_per_m` | 2.518 | 0.390 | **6.03** | **4.54** | 0.67 | **7.09** | 4.0 |

### figure_eight

| metric | golden | sd | radius +3 % | imbal 2 % | track +3 % | ki ×0.3 | limit |
|---|---|---|---|---|---|---|---|
| `odom_vs_camera_ate_cm` | 0.289 | 0.133 | **9.28** | **11.51** | **9.38** | 0.29 | 1.5 |
| `odometry_distance_error_abs_pct` | 0.032 | 0.053 | **3.04** | 0.03 | 0.04 | 0.02 | 1.0 |
| `loop_closure_error_cm` | 2.500 | 0.673 | **13.73** | 3.14 | **8.75** | **7.05** | 5.5 |
| `heading_drift_deg_per_m` | 0.364 | 0.156 | 0.39 | **7.69** | 0.34 | 1.05 | 2.0 |

### stop_distance

| metric | golden | sd | radius +3 % | imbal 2 % | track +3 % | ki ×0.3 | limit |
|---|---|---|---|---|---|---|---|
| `stopping_distance_cm` | 0.751 | 0.268 | 0.81 | 0.90 | 0.69 | **2.32** | 1.8 |
| `final_position_error_cm` | 1.837 | 0.162 | **3.96** | **3.56** | 1.79 | **3.05** | 3.0 |
| `odometry_distance_error_abs_pct` | 0.607 | 0.393 | **3.46** | 0.59 | 0.40 | 0.26 | 2.0 |

### The oracle, across all of it

| maneuver | oracle error vs truth (RMS) | sd |
|---|---|---|
| straight_1m | 0.048 cm | 0.004 |
| rotate_360 | 0.035 cm | 0.003 |
| square_80 | 0.049 cm | 0.003 |
| figure_eight | 0.055 cm | 0.001 |
| stop_distance | 0.047 cm | 0.004 |

**The oracle's error does not move when the build regresses** — it stays at
0.035–0.064 cm across every fault condition. That is the property that makes it
an oracle rather than another opinion. A measurement that changed when the thing
being measured changed would be useless as a reference.

It is also two orders of magnitude below the acceptance limits, which is the
margin a measurement system needs before its verdicts mean anything.

## Observations worth keeping

**A golden square does not close to zero.** `square_80` closes to 7.2 ± 1.3 cm.
Four corners each contribute a few degrees of rotational coast and the errors
compound around the loop. This is real robot behaviour, not a bug, and it is
exactly why limits are per maneuver: a shared `loop_closure_error_cm` limit
would have to be at least 13 cm for the square and would then be blind to a
figure eight failing at 6 cm.

**Some metrics have a large coefficient of variation.** `odometry_rotation_error_abs_pct`
on `rotate_360` is 0.037 ± 0.140 — the standard deviation is nearly four times
the mean, because the quantity is a near-zero signed value folded to its
magnitude. It still discriminates cleanly (regressions sit at 2.9–3.0), but it is
a reminder that the sequential test's sigma must come from characterisation
rather than from a guess.

**`track+3 %` makes `square_80` close *better*** (2.63 cm against 7.23 golden).
An over-wide track makes every corner under-rotate, which partially cancels the
coast overshoot. A metric can improve under a regression; this is why the suite
gates on rotational *scale error* rather than on closure alone, and why a test
design should never rest on the assumption that all faults make all numbers
worse.

**`ki ×0.3` leaves every kinematic gate clean.** Detuning the velocity loop does
not touch the wheel geometry, so `odometry_distance_error_abs_pct` stays at 0.17 %
and `odometry_rotation_error_abs_pct` at 0.03 %. It is caught only by the
dynamics gates. That separation is what lets a red build be diagnosed rather
than merely reported.

## Re-characterising for your own rig

These numbers describe the simulated rig. Real hardware will differ — floor
friction, wheel compliance and motor tuning all move the golden distribution.
Repeat steps 1–5 on your own robot before trusting any limit in
`motion_oracle/configs/default.yaml`; [calibration.md](calibration.md) step 6 walks through it.
