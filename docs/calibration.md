# Calibration procedure

Work through this once, in order, before measuring anything. Each step produces
a file and a number you should check; if a number is out of range, stop and fix
it rather than continuing, because everything downstream inherits the error.

From [accuracy.md](accuracy.md): **a 0.5 deg error in the recovered camera tilt
costs 2.1 cm of position error** at a 245 cm mounting height. That is larger
than most of the acceptance limits. Calibration is not a formality here.

---

## Step 1 — Print the targets

```bash
python -m motion_oracle make-board --squares-x 7 --squares-y 5 \
    --square-cm 4.0 --marker-cm 3.0 --dpi 300 -o print/charuco.png

python -m motion_oracle make-marker --id 7 --size-px 1200 -o print/marker7.png
```

Print both at **100 % scale** — no "fit to page", no "shrink to printable area".

**Then measure them with a ruler.** A ChArUco square must be exactly 4.0 cm and
the marker's black square exactly 10.0 cm. Printer scaling is the single most
common cause of a calibration that is confidently wrong, and it is invisible
afterwards: everything is self-consistent, just at the wrong scale. If your
squares come out at 3.96 cm, either reprint or pass `--square-cm 3.96`.

Mount the board on something rigid and flat — foam board or aluminium. A board
that bows by 2 mm produces a tilt error of the order that section B of
[accuracy.md](accuracy.md) says will cost you centimetres.

Mount the robot's marker rigidly and **level**, and measure the height from the
floor to the *face* of the marker. That number goes in `marker.height_cm` and it
enters the result linearly.

---

## Step 2 — Intrinsic calibration

Mount the camera in its final position first. Calibrate in place; a calibration
done on a desk and then carried to the ceiling is a different camera (focus,
thermal state, any lens movement).

Capture 20–30 images of the board, moving it around under the camera:

* fill the frame at several distances,
* reach all four **corners** of the image, where distortion is largest,
* tilt the board 30–45 deg in several directions — pose variety is what makes the
  focal length and the distortion coefficients separable,
* keep it sharp and evenly lit; a blurred board silently biases the corners.

```bash
python -m motion_oracle calibrate-intrinsics calib/*.jpg \
    --square-cm 4.0 --marker-cm 3.0 -o calibration/intrinsics.yaml
```

**Check the reported numbers.**

| quantity | accept if | if not |
|---|---|---|
| RMS reprojection | < 0.5 px | reshoot; > 1.0 px is unusable |
| worst view | < 2× the RMS | drop that image and refit |
| views used | ≥ 15 | capture more |

The tool refuses to fit fewer than `--min-views` images. A calibration from
three images will happily produce numbers, and they will be wrong in a way that
biases every measurement downstream.

---

## Step 3 — Ground-plane (extrinsic) calibration

This is the step that decides your accuracy.

Lay the ChArUco board **flat on the floor**, inside the working area. Its first
corner defines the origin of the floor frame, and its axes define x and y — so
place it squarely, aligned with however you want to describe positions later.
Use `--origin-x` / `--origin-y` to shift the origin if the board cannot sit where
you want the origin to be.

Take one sharp image and run:

```bash
python -m motion_oracle calibrate-ground-plane floor.jpg \
    --intrinsics calibration/intrinsics_camera.yaml \
    --square-cm 4.0 --marker-cm 3.0 -o calibration/ground_plane.yaml
```

**Check the reported numbers.**

| quantity | accept if | meaning |
|---|---|---|
| mounting height | within 2 cm of your tape measure | sanity check on the whole fit |
| optical axis tilt | reported, and *plausible* | a ceiling mount is typically 0.5–3 deg |
| floor residual RMS | < 0.3 cm | direct estimate of the oracle's error |
| reprojection RMS | < 0.5 px | consistency of the fit |

A floor residual above 3 mm means every position the oracle reports inherits
that error. The usual causes are a bowed board, a board not actually flat on the
floor, or intrinsics from step 2 that were not good enough.

Do **not** type the extrinsics in by hand. A tape measure and a spirit level
cannot get you to 0.1 deg. The board fits dozens of corners simultaneously and
gets there easily.

---

## Step 4 — Verify the oracle end to end

```bash
python -m motion_oracle check --plane calibration/ground_plane.yaml \
    --image frame.jpg --save-overlay overlay.png
```

This reports the arena the camera covers, measures the marker, and prints a
1-sigma uncertainty. Open `overlay.png` and confirm the detected quad sits on the
marker's black border, not one module inside or outside it.

Then confirm the arena covers your maneuvers:

```bash
python -m motion_oracle maneuvers
```

The runner refuses to start a maneuver that would leave the field of view, and
re-checks after the robot has settled using the pose it actually measures — so a
robot placed off its mark is caught before it drives out of frame.

---

## Step 5 — Independent accuracy validation

Calibration residuals tell you the fit is self-consistent. They do not tell you
it is *right*: a scale error makes everything consistent and everything wrong.
You need a reference that does not come from the camera.

Follow the tape-measure protocol in
[accuracy.md](accuracy.md#validating-on-hardware-the-tape-measure-protocol).
Accept the oracle if bias < 0.3 cm, the 95 % limits of agreement are within
±0.5 cm, and there is no trend against off-axis distance.

A trend against off-axis distance is the signature of wrong extrinsics. Go back
to step 3.

---

## Step 6 — Characterise the golden build

Only now are the limits in `motion_oracle/configs/default.yaml` meaningful — they were derived
on the simulated rig and your hardware will differ. Run the golden build and set
your own:

```bash
python -m motion_oracle run --backend ros2 --plane calibration/ground_plane.yaml \
    --maneuvers default --runs 15 --build-id golden-baseline \
    --results-dir results
```

For each gated metric, set `limit` at least three run-to-run standard deviations
above the golden mean, and `indifference` to roughly 40 % of the gap between
that and the smallest regression you care about. Then verify by injecting one:

```bash
python -m motion_oracle gate -c regression_wheel_radius.yaml --runs 20
```

See [characterisation.md](characterisation.md) for the table this produced on
the simulated rig, and [traceability.md](traceability.md) for which gate is
expected to catch which fault.

---

## When to recalibrate

| event | redo from |
|---|---|
| camera bumped, remounted or refocused | step 2 |
| lens changed, or resolution/binning changed | step 2 |
| floor origin moved, or the rig relocated | step 3 |
| marker reprinted or remounted | step 1 (re-measure height) |
| accuracy check drifts outside its limits | step 3, then step 5 |
| no change, routine confidence | step 5, monthly |

Keep the calibration files under version control alongside the results that were
produced with them. A measurement without its calibration is not reproducible
evidence, and `session.json` records the full configuration for exactly that
reason.
