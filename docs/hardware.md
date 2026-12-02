# Building the rig

Nothing here is exotic. The whole point of the approach is that a credible
ground-truth reference for a small mobile robot costs about the same as the
robot's battery, against five figures for a commercial motion-capture system.

## Bill of materials

| item | notes | indicative cost |
|---|---|---|
| Raspberry Pi 5 (4 GB) | Pi 4 works; detection is ~20 ms/frame at 1536×864 | £60 |
| Camera Module 3 (standard, 66° HFOV) | the wide 120° variant trades resolution for area | £25 |
| 2 m or 3 m CSI ribbon cable | the standard 15 cm cable will not reach a ceiling | £8 |
| Ceiling or tripod mount | must be **rigid** — see below | £15 |
| Printed ChArUco board, A3, on foam board | 7×5 squares of 4 cm | £5 |
| Printed ArUco marker, 10 cm black square | mounted flat and level on the robot | £1 |
| Differential-drive robot with encoders and a twist interface | TurtleBot, JetBot, or a home build | — |
| *optional* stereo camera on the robot | for the independent second source | £40 |

Total for the measurement side: **under £120**.

## Geometry: choosing the mounting height

Coverage and resolution trade directly against each other. For a camera of
horizontal field of view `HFOV` at height `h`, the visible floor width is
`2h·tan(HFOV/2)` and the scale is `h/fx` cm per pixel.

| camera | height | arena covered | cm/px | 10 cm marker |
|---|---|---|---|---|
| Module 3 standard (66°) | 245 cm | 3.2 × 1.8 m | 0.21 | 48 px |
| Module 3 standard (66°) | 300 cm | 3.9 × 2.2 m | 0.25 | 39 px |
| Module 3 wide (120°) | 245 cm | 8.5 × 4.8 m | 0.38 | 26 px |

The defaults in `motion_oracle/configs/default.yaml` assume the first row. Guidelines:

* **Keep the marker above ~40 px.** Below that, corner localisation degrades and
  heading accuracy suffers first. If you need a bigger arena, use a bigger
  marker rather than a wider lens.
* **Size the arena for your maneuvers, with margin.** `python -m motion_oracle
  maneuvers` prints each one's extent; the runner refuses to start a maneuver
  that would not fit, and re-checks from the pose it actually measures.
* **Mount rigidly.** A mount that sags or sways by 0.5 deg between calibration
  and measurement costs 2.1 cm of position error (see
  [accuracy.md](accuracy.md)). Bolt it to structure, not to a ceiling tile, and
  recalibrate if anything is touched.

## Lighting

* **Diffuse and even.** ArUco's adaptive threshold handles gradients well but
  not a specular highlight sitting on the marker.
* **No flicker.** Mains-frequency flicker from fluorescent or cheap LED fittings
  beats against the exposure and produces banding that moves between frames. Use
  DC-driven LEDs, or set the exposure to a multiple of the mains period.
* **Matte marker.** Print on matte paper or laminate with a matte film. A glossy
  laminate will reflect a ceiling light straight into the lens and cost you the
  detection at exactly the position where that happens.

## Mounting the marker on the robot

Four things matter, all of them enter the result directly:

1. **Height** — measure floor to the *face* of the marker, not to the chassis
   top. Goes in `marker.height_cm`; 1 cm of error costs 0.44 cm of position
   error.
2. **Flatness** — mount on something stiff. A marker that bows by 2 mm produces a
   measurable heading error.
3. **Level** — the plane-constrained mode assumes the marker is horizontal. A
   couple of degrees of chassis rock is tolerable; a permanently tilted mount is
   not.
4. **Offset and yaw** — if the marker cannot sit centred over the wheel-axle
   centre and aligned with the robot's forward axis, measure the offset and put
   it in `marker.offset_x_cm`, `offset_y_cm` and `yaw_offset_deg`. The oracle
   removes it; an unrecorded offset becomes a constant bias in every result.

## Timing

Two clocks have to agree: the one stamping camera frames and the one stamping
odometry. **A 30 ms skew at 30 cm/s is 0.9 cm of pure fiction**, right in the
middle of the tolerance band.

* If the camera and the robot are on the same machine, use one monotonic clock
  for both.
* On ROS 2, both come from the ROS clock and `use_sim_time` is honoured. The
  backend prefers the message header stamp over arrival time, because arrival
  time folds the transport delay into the measurement.
* **Measure the camera pipeline latency once** and put it in `camera.latency_s`.
  Do not guess. Wave the marker across the field at a known speed and compare
  the reported position against a simultaneous odometry sample; the offset
  divided by the speed is the latency. `metrics.alignment.estimate_time_offset`
  also recovers the residual skew from each run's speed profile, which is a
  useful cross-check that the configured value is right.

## Running on the Pi

Detection is around 20 ms per full 1536×864 frame, which is comfortable at
30 Hz on a Pi 5 and marginal on a Pi 4. The oracle already limits the search to
a window around the last known marker position, falling back to the full frame
on a miss, which brings the typical cost well under a millisecond.

For `picamera2`, wrap it as a frame source and hand it to the runner:

```python
from picamera2 import Picamera2
import time

picam = Picamera2()
config = picam.create_video_configuration(
    main={"size": (1536, 864), "format": "YUV420"})
picam.configure(config)
picam.start()

def grab():
    """Return (timestamp, grayscale frame) on the same clock as odometry."""
    request = picam.capture_request()
    try:
        # SensorTimestamp is the exposure time in nanoseconds on CLOCK_MONOTONIC
        # - far better than time.monotonic() here, because it excludes the
        # pipeline delay rather than making you model it.
        stamp = request.get_metadata()["SensorTimestamp"] * 1e-9
        frame = request.make_array("main")[:864, :1536]   # Y plane
    finally:
        request.release()
    return stamp, frame

runner = TestRunner(config, backend, oracle, frame_source=grab)
```

Using `SensorTimestamp` rather than arrival time means you can set
`camera.latency_s: 0.0`, because the stamp already refers to the exposure.

## Wiring the robot

Three backends are supplied; pick whichever matches what the robot already
speaks.

**ROS 2** — publishes `geometry_msgs/Twist` on `/cmd_vel`, subscribes to
`nav_msgs/Odometry` on `/odom`. Metres on the wire, centimetres inside; the
conversion happens in one place.

```bash
python -m motion_oracle gate --backend ros2 \
    --plane calibration/ground_plane.yaml --runs 20
```

**Serial** — an ASCII line protocol for a microcontroller with no ROS on board:

```
host -> robot   V <v_cm_s> <w_rad_s>\n      set body twist
host -> robot   R\n                          reset odometry
robot -> host   O <t> <x_cm> <y_cm> <theta_rad> <v> <w>\n
```

Anything the robot sends that does not start with `O` is captured as a log line
and stored with the run — firmware assertions are evidence too.

**Simulator** — the default, and what CI uses.

## Before your first real run

```bash
python -m motion_oracle check --plane calibration/ground_plane.yaml \
    --image frame.jpg --save-overlay overlay.png
python -m motion_oracle maneuvers
python -m motion_oracle backends
```

Then work through [calibration.md](calibration.md) properly. The temptation to
skip to measuring is strong and the cost of yielding to it is a set of numbers
that look fine and are wrong.
