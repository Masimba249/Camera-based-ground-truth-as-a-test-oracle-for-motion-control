"""Generate the Gazebo world for the camera-oracle rig from a motion_oracle config.

The world is written from the same :class:`motion_oracle.config.Config` that the
oracle loads, so the simulated camera and the oracle's nominal ground plane are
one description, not two that have to be kept in step by hand:

* the overhead camera's pose is taken from
  :meth:`GroundPlane.from_config` - height, tilts and yaw - and its field of
  view and resolution from the intrinsics;
* the ArUco marker on the UGV is generated with the configured dictionary, id
  and size, and mounted at the configured height above the floor.

The robot is the Waveshare UGV Beast PT, a tracked UGV, with its geometry
measured from the manufacturer's STEP model: two 44.5 mm tracks 143.9 mm apart
with a 125 mm ground contact, and the CAD model itself as the visual. Belts
are driven by Gazebo's TrackedVehicle/TrackController systems on the *real*
geometry; ``ugv_firmware_node`` plays the robot's ESP32 and integrates
``/odom`` from its *believed* geometry. Faults are injected on the physical
side only - a sprocket larger than believed, tracks wider than believed - so
the robot is sure it drove 1 m while it really drove 1.03 m.

The ArUco marker sits on a mast above the pan-tilt camera (the highest part of
the robot), centred over the track contact so it marks the turning centre.

Run as a script to write a world without launching anything::

    python3 -m motion_oracle_ros.gazebo_world --out /tmp/oracle_world
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Gazebo camera link axes expressed in the OpenCV optical frame: the link looks
# along +x with +z up in the image, OpenCV looks along +z with +y down.
_CV_FROM_LINK = np.array([[0.0, -1.0, 0.0],
                          [0.0, 0.0, -1.0],
                          [1.0, 0.0, 0.0]])

_MARKER_PX = 600                 # the black square of the texture, in pixels
_QUIET_ZONE_MODULES = 1.25       # white border around it, in marker modules


@dataclass
class WorldOptions:
    config: Optional[str] = "gazebo.yaml"
    world_name: str = "oracle_arena"
    model_name: str = "ugv"
    track_width_scale: float = 1.0       # physical track separation / CAD value
    start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # cm, cm, rad
    camera_noise_std: float = 0.004      # Gazebo noise, as a fraction of full scale
    mesh_path: Optional[str] = None      # Beast visual (.glb in m, or OBJ in mm); boxes if None


def _rpy_from_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """Fixed-axis roll, pitch, yaw with R = Rz(yaw) Ry(pitch) Rx(roll), as SDF uses."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:                                    # gimbal lock: fold roll into yaw
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def camera_pose(cfg) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Camera link pose in the world (metres, rpy) from the config's mount."""
    from motion_oracle.vision.ground_plane import GroundPlane
    plane = GroundPlane.from_config(cfg.camera)
    world_from_cv = plane.R.T                    # plane.R maps floor -> camera
    world_from_link = world_from_cv @ _CV_FROM_LINK
    xyz = (cfg.camera.origin_x_cm / 100.0, cfg.camera.origin_y_cm / 100.0,
           cfg.camera.height_cm / 100.0)
    return xyz, _rpy_from_matrix(world_from_link)


def write_marker_texture(cfg, path: Path) -> float:
    """Write the marker texture; return the plate's side in metres.

    The image is laid out as it is seen from above with the robot facing
    +x: image right is robot forward, image up is robot left. The plate is a
    plane whose texture u runs along +x and v along -y.
    """
    from motion_oracle.vision.markers import generate_marker
    modules = 6                                  # 4x4 data + 1-module black border
    border = int(round(_QUIET_ZONE_MODULES * _MARKER_PX / modules))
    img = generate_marker(cfg.marker.marker_id, side_px=_MARKER_PX,
                          dictionary=cfg.marker.dictionary, border_px=border)
    if abs(cfg.marker.yaw_offset_deg) > 1e-9:
        # Positive yaw offset = marker +x rotated anticlockwise from forward,
        # which on the page (y down) is a clockwise image rotation.
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), cfg.marker.yaw_offset_deg, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return cfg.marker.size_cm / 100.0 * img.shape[1] / _MARKER_PX


def _box_inertia(m, x, y, z):
    return (m * (y * y + z * z) / 12.0, m * (x * x + z * z) / 12.0, m * (x * x + y * y) / 12.0)


def _inertial(mass, ixx, iyy, izz) -> str:
    return (f"<inertial><mass>{mass}</mass><inertia><ixx>{ixx:.3e}</ixx><iyy>{iyy:.3e}</iyy>"
            f"<izz>{izz:.3e}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>")


# --- Waveshare UGV Beast PT, measured from its STEP model ("UGV Beast PT v6") ---
# CAD frame: mm, x forward, z up. The model frame sits on the floor under the
# centre of the tracks' ground contact, which is CAD (4.05, 0, -23.0).
BEAST_CAD_ORIGIN_MM = (4.05, 0.0, -23.0)
BEAST_TRACK_SEPARATION_M = 0.1439      # track centre to centre (shoes at y = +-71.95 mm)
BEAST_TRACK_WIDTH_M = 0.0445           # shoe width
BEAST_CONTACT_LENGTH_M = 0.1249        # flat bottom run, CAD x -58.4 .. 66.5
BEAST_TOP_M = 0.2519                   # top of the pan-tilt camera above the floor
BEAST_MASS_KG = 3.0                    # body + electronics; tracks below


def _beast_sdf(cfg, opt: WorldOptions, texture: Path, plate_m: float) -> str:
    sep = BEAST_TRACK_SEPARATION_M * opt.track_width_scale
    tw, tl = BEAST_TRACK_WIDTH_M, BEAST_CONTACT_LENGTH_M
    end_r = 0.02                                   # rounded ends of the bottom run
    marker_z = cfg.marker.height_cm / 100.0
    if marker_z < BEAST_TOP_M + 0.01:
        raise ValueError(f"marker height {cfg.marker.height_cm} cm would sit inside the "
                         f"Beast (its pan-tilt camera reaches {BEAST_TOP_M * 100:.1f} cm)")
    mx, my = cfg.marker.offset_x_cm / 100.0, cfg.marker.offset_y_cm / 100.0
    plate_t = 0.003
    mast_x = -0.105                                # rear deck, clear of the pan-tilt
    deck_z = 0.081                                 # CAD top plate z = 58 mm
    mast_len = marker_z - plate_t - deck_z
    arm_len = (mx - plate_m / 2.0) - mast_x
    ox, oy, oz = (v / 1000.0 for v in BEAST_CAD_ORIGIN_MM)
    x0, y0, th0 = opt.start_pose
    body_i = _box_inertia(BEAST_MASS_KG, 0.20, 0.14, 0.10)
    track_i = _box_inertia(0.25, 0.23, tw, 0.075)
    # .glb is written in metres; an OBJ straight from the CAD export is in mm.
    mesh_scale = ("" if str(opt.mesh_path or "").endswith((".glb", ".gltf"))
                  else "<scale>0.001 0.001 0.001</scale>")
    mesh = (f"""
        <visual name="beast">
          <pose>{-ox:.5f} {-oy:.5f} {-oz:.5f} 0 0 0</pose>
          <geometry><mesh><uri>{opt.mesh_path}</uri>{mesh_scale}</mesh></geometry>
        </visual>""" if opt.mesh_path else """
        <visual name="body">
          <pose>0 0 0.06 0 0 0</pose>
          <geometry><box><size>0.205 0.197 0.05</size></box></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.15 0.15 0.15 1</diffuse></material>
        </visual>""")
    friction = ("<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2><fdir1>0 1 0</fdir1>"
                "</ode></friction></surface>")

    def track(side: str, y: float) -> str:
        return f"""
      <link name="{side}_track">
        <pose>0 {y:.5f} 0 0 0 0</pose>
        <inertial><pose>0 0 0.035 0 0 0</pose>{_inertial(0.25, *track_i)[10:]}
        <collision name="bottom_run">
          <pose>0 0 {end_r:.4f} 0 0 0</pose>
          <geometry><box><size>{tl:.4f} {tw} {2 * end_r}</size></box></geometry>
          {friction}
        </collision>
        <collision name="front_end">
          <pose>{tl / 2:.4f} 0 {end_r} 1.5707963 0 0</pose>
          <geometry><cylinder><radius>{end_r}</radius><length>{tw}</length></cylinder></geometry>
          {friction}
        </collision>
        <collision name="rear_end">
          <pose>{-tl / 2:.4f} 0 {end_r} 1.5707963 0 0</pose>
          <geometry><cylinder><radius>{end_r}</radius><length>{tw}</length></cylinder></geometry>
          {friction}
        </collision>
      </link>
      <joint name="{side}_track_joint" type="fixed">
        <parent>base_link</parent><child>{side}_track</child>
      </joint>
      <plugin filename="gz-sim-track-controller-system" name="gz::sim::systems::TrackController">
        <link>{side}_track</link>
        <min_velocity>-2</min_velocity><max_velocity>2</max_velocity>
      </plugin>"""

    return f"""
    <model name="{opt.model_name}">
      <pose>{x0 / 100.0:.5f} {y0 / 100.0:.5f} 0.002 0 0 {th0:.6f}</pose>
      <link name="base_link">
        <inertial><pose>0.01 0 0.075 0 0 0</pose>{_inertial(BEAST_MASS_KG, *body_i)[10:]}
        <collision name="hull">
          <pose>-0.002 0 0.05 0 0 0</pose>
          <geometry><box><size>0.20 0.09 0.055</size></box></geometry>
        </collision>
        {mesh}
        <visual name="marker_mast">
          <pose>{mast_x} {my} {deck_z + mast_len / 2.0:.5f} 0 0 0</pose>
          <geometry><cylinder><radius>0.006</radius><length>{mast_len:.5f}</length></cylinder></geometry>
          <material><ambient>0.6 0.6 0.62 1</ambient><diffuse>0.7 0.7 0.72 1</diffuse></material>
        </visual>
        <visual name="marker_arm">
          <pose>{mast_x + arm_len / 2.0:.5f} {my} {marker_z - plate_t - 0.004:.5f} 0 0 0</pose>
          <geometry><box><size>{max(arm_len, 0.001):.5f} 0.012 0.008</size></box></geometry>
          <material><ambient>0.6 0.6 0.62 1</ambient><diffuse>0.7 0.7 0.72 1</diffuse></material>
        </visual>
        <visual name="marker_backing">
          <pose>{mx} {my} {marker_z - plate_t / 2.0 - 0.0002:.5f} 0 0 0</pose>
          <geometry><box><size>{plate_m:.5f} {plate_m:.5f} {plate_t - 0.0004}</size></box></geometry>
          <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse></material>
        </visual>
        <visual name="marker">
          <pose>{mx} {my} {marker_z:.5f} 0 0 0</pose>
          <geometry><plane><normal>0 0 1</normal><size>{plate_m:.5f} {plate_m:.5f}</size></plane></geometry>
          <material>
            <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>
            <pbr><metal>
              <albedo_map>{texture}</albedo_map>
              <emissive_map>{texture}</emissive_map>
              <metalness>0</metalness><roughness>1</roughness>
            </metal></pbr>
          </material>
        </visual>
      </link>
      {track("left", sep / 2.0)}
      {track("right", -sep / 2.0)}
      <!-- Belt actuation on the REAL track geometry. The ugv_firmware_node sends
           the body twist the real belts produce; odometry comes from the
           firmware's belief, not from here. -->
      <plugin filename="gz-sim-tracked-vehicle-system" name="gz::sim::systems::TrackedVehicle">
        <left_track><link>left_track</link></left_track>
        <right_track><link>right_track</link></right_track>
        <tracks_separation>{sep:.5f}</tracks_separation>
        <tracks_height>0.075</tracks_height>
        <steering_efficiency>1.0</steering_efficiency>
        <odom_topic>/model/{opt.model_name}/tracked_vehicle_odometry_unused</odom_topic>
        <linear_velocity><min_velocity>-3</min_velocity><max_velocity>3</max_velocity>
          <min_acceleration>-100</min_acceleration><max_acceleration>100</max_acceleration></linear_velocity>
        <angular_velocity><min_velocity>-40</min_velocity><max_velocity>40</max_velocity>
          <min_acceleration>-1000</min_acceleration><max_acceleration>1000</max_acceleration></angular_velocity>
      </plugin>
      <!-- Ground truth: where the simulator knows the robot really is. -->
      <plugin filename="gz-sim-odometry-publisher-system"
              name="gz::sim::systems::OdometryPublisher">
        <odom_frame>floor</odom_frame>
        <robot_base_frame>ugv_truth</robot_base_frame>
        <odom_topic>/ground_truth/odom</odom_topic>
        <tf_topic>/ground_truth/tf</tf_topic>
        <odom_publish_frequency>50</odom_publish_frequency>
        <dimensions>2</dimensions>
      </plugin>
    </model>"""


def build_world(opt: WorldOptions, out_dir) -> Path:
    """Write ``<out_dir>/<world_name>.sdf`` and its marker texture; return the path."""
    from motion_oracle.config import Config
    cfg = Config.load(opt.config or None)
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    texture = out_dir / f"aruco_{cfg.marker.dictionary.lower()}_{cfg.marker.marker_id}.png"
    plate_m = write_marker_texture(cfg, texture)

    cam = cfg.camera
    (cx, cy, cz), (roll, pitch, yaw) = camera_pose(cfg)
    hfov = 2.0 * math.atan(cam.width / (2.0 * cam.fx))
    if abs(cam.fx - cam.fy) > 1e-3 or abs(cam.cx - cam.width / 2.0) > 0.5 \
            or abs(cam.cy - cam.height / 2.0) > 0.5 or any(abs(d) > 0 for d in cam.dist):
        raise ValueError("Gazebo's camera is an ideal centred pinhole: the config must have "
                         "fx == fy, a centred principal point and zero distortion "
                         "(see motion_oracle/configs/gazebo.yaml)")

    # Floor visible to the camera, for a light arena outline.
    half_w = cam.height_cm / 100.0 * cam.width / (2.0 * cam.fx)
    half_h = cam.height_cm / 100.0 * cam.height / (2.0 * cam.fy)

    sdf = f"""<?xml version="1.0"?>
<!-- Generated by motion_oracle_ros.gazebo_world from config {opt.config!r}. Do not edit. -->
<sdf version="1.9">
  <world name="{opt.world_name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.7 0.7 0.7 1</ambient>
      <background>0.75 0.8 0.85 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>-0.2 0.1 -1</direction>
    </light>

    <model name="floor">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>12 12</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>12 12</size></plane></geometry>
          <material><ambient>0.42 0.42 0.4 1</ambient><diffuse>0.45 0.45 0.43 1</diffuse>
            <specular>0.02 0.02 0.02 1</specular></material>
        </visual>
        <visual name="camera_footprint">
          <pose>{cx:.4f} {cy:.4f} 0.0005 0 0 0</pose>
          <geometry><box><size>{2 * half_w:.3f} {2 * half_h:.3f} 0.001</size></box></geometry>
          <material><ambient>0.5 0.5 0.47 1</ambient><diffuse>0.52 0.52 0.49 1</diffuse>
            <specular>0.02 0.02 0.02 1</specular></material>
        </visual>
      </link>
    </model>

    <model name="overhead_camera">
      <static>true</static>
      <pose>{cx:.5f} {cy:.5f} {cz:.5f} {roll:.8f} {pitch:.8f} {yaw:.8f}</pose>
      <link name="link">
        <visual name="body">
          <pose>-0.04 0 0 0 0 0</pose>
          <geometry><box><size>0.04 0.08 0.05</size></box></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
        </visual>
        <sensor name="overhead" type="camera">
          <always_on>true</always_on>
          <update_rate>{cam.rate_hz}</update_rate>
          <visualize>true</visualize>
          <topic>/overhead/image_raw</topic>
          <gz_frame_id>overhead_camera</gz_frame_id>
          <camera>
            <horizontal_fov>{hfov:.9f}</horizontal_fov>
            <image><width>{cam.width}</width><height>{cam.height}</height><format>L8</format></image>
            <clip><near>0.05</near><far>10</far></clip>
            <noise><type>gaussian</type><mean>0</mean><stddev>{opt.camera_noise_std}</stddev></noise>
          </camera>
        </sensor>
      </link>
    </model>
{_beast_sdf(cfg, opt, texture, plate_m)}
  </world>
</sdf>
"""
    path = out_dir / f"{opt.world_name}.sdf"
    path.write_text(sdf, encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="gazebo.yaml")
    ap.add_argument("--out", default="~/.ros/motion_oracle_gazebo")
    ap.add_argument("--world-name", default="oracle_arena")
    ap.add_argument("--mesh", default=None, help="Beast visual mesh (OBJ in mm)")
    ap.add_argument("--track-width-scale", type=float, default=1.0)
    ap.add_argument("--start", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    metavar=("X_CM", "Y_CM", "THETA_RAD"))
    args = ap.parse_args(argv)
    path = build_world(WorldOptions(config=args.config, world_name=args.world_name,
                                    mesh_path=args.mesh,
                                    track_width_scale=args.track_width_scale,
                                    start_pose=tuple(args.start)), args.out)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
