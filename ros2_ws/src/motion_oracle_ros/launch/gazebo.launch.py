"""Gazebo rig: the Waveshare UGV Beast under a simulated overhead camera.

    ros2 launch motion_oracle_ros gazebo.launch.py
    ros2 launch motion_oracle_ros gazebo.launch.py wheel_radius_scale:=1.03   # inject a fault
    ros2 launch motion_oracle_ros gazebo.launch.py gui:=false rviz:=false      # headless / CI

Starts:
  * gz sim with a world generated from the motion_oracle config, so the
    simulated camera and the oracle's ground plane are the same description;
  * ugv_firmware_node, the Beast's ESP32 stand-in: /cmd_vel in, /odom and the
    odom -> base_link TF out, belts driven through Gazebo's TrackedVehicle;
  * ros_gz_bridge: /clock, the belt drive, /overhead/image_raw and the
    simulator-only /ground_truth/odom;
  * oracle_node, publishing the camera's measurement on /motion_oracle/*;
  * RViz, showing the camera image and the three tracks side by side -
    wheel odometry (red), camera oracle (green), Gazebo truth (blue).

Drive it by hand with
    ros2 run teleop_twist_keyboard teleop_twist_keyboard
or run the acceptance suite against it with
    ros2 launch motion_oracle_ros acceptance.launch.py backend:=gazebo \\
        config:=gazebo.yaml use_sim_time:=true
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _truthy(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _setup(context):
    from motion_oracle_ros.gazebo_world import WorldOptions, build_world

    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    share = get_package_share_directory("motion_oracle_ros")
    config = arg("config")
    world_name = arg("world_name")
    start = (float(arg("x")), float(arg("y")), math.radians(float(arg("yaw_deg"))))
    out_dir = os.path.expanduser(arg("world_dir"))

    from motion_oracle.config import Config
    from motion_oracle_ros.gazebo_world import BEAST_TRACK_SEPARATION_M
    cfg = Config.load(config)
    track_width_scale = float(arg("track_width_scale"))
    mesh = os.path.join(share, "models", "ugv_beast", "ugv_beast.glb")
    world = build_world(WorldOptions(
        config=config, world_name=world_name, track_width_scale=track_width_scale,
        mesh_path=mesh if os.path.exists(mesh) and _truthy(arg("cad_mesh")) else None,
        start_pose=start), out_dir)
    # pip's opencv-python points Qt at its own bundled plugins on import. The
    # Gazebo GUI and RViz inherit this process's environment and abort on
    # those plugins, so undo it before anything with a window is started.
    for var in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "cv2" in os.environ.get(var, ""):
            del os.environ[var]

    gz_cmd = ["gz", "sim", "-r", "-v", arg("gz_verbosity")]
    if not _truthy(arg("gui")):
        gz_cmd += ["-s", "--headless-rendering"]
    gz = ExecuteProcess(cmd=gz_cmd + [str(world)], output="screen",
                        additional_env={"GZ_SIM_RESOURCE_PATH": out_dir})

    actions = [
        gz,
        # The robot's firmware: believed geometry from the config, physical
        # geometry from the CAD model times the injected faults.
        Node(package="motion_oracle_ros", executable="ugv_firmware_node", name="ugv_firmware",
             output="screen",
             parameters=[{"use_sim_time": True,
                          "nominal_track_separation": cfg.odometry.nominal_track_width_m,
                          "physical_track_separation":
                              BEAST_TRACK_SEPARATION_M * track_width_scale,
                          "sprocket_scale": float(arg("wheel_radius_scale")),
                          "motor_time_constant_s": cfg.robot.motor_time_constant_s,
                          "drive_topic": f"/model/{arg('model_name')}/cmd_vel"}]),
        # Closing the Gazebo window ends the whole session.
        RegisterEventHandler(OnProcessExit(target_action=gz,
                                           on_exit=[EmitEvent(event=Shutdown())])),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="gz_bridge",
             output="screen",
             parameters=[{"config_file": os.path.join(share, "config", "gz_bridge.yaml"),
                          "use_sim_time": True}]),
        # The odometry frame starts where the robot was spawned.
        Node(package="tf2_ros", executable="static_transform_publisher", name="floor_to_odom",
             arguments=["--x", str(start[0] / 100.0), "--y", str(start[1] / 100.0),
                        "--yaw", str(start[2]), "--frame-id", "floor",
                        "--child-frame-id", "odom"],
             parameters=[{"use_sim_time": True}]),
    ]
    if _truthy(arg("oracle")):
        actions.append(Node(
            package="motion_oracle_ros", executable="oracle_node", name="motion_oracle",
            output="screen",
            parameters=[{"config": config, "frame_id": "floor",
                         "image_topic": "/overhead/image_raw", "use_sim_time": True}]))
    if _truthy(arg("rviz")):
        actions.append(Node(
            package="rviz2", executable="rviz2", name="rviz2", output="log",
            arguments=["-d", os.path.join(share, "rviz", "gazebo.rviz")],
            parameters=[{"use_sim_time": True}]))
    return actions


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("config", default_value="gazebo.yaml",
                              description="motion_oracle config the world is generated from"),
        DeclareLaunchArgument("world_name", default_value="oracle_arena"),
        DeclareLaunchArgument("world_dir", default_value="~/.ros/motion_oracle_gazebo",
                              description="where the generated world and texture go"),
        DeclareLaunchArgument("gui", default_value="true", description="Gazebo window"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("oracle", default_value="true", description="run oracle_node"),
        DeclareLaunchArgument("wheel_radius_scale", default_value="1.0",
                              description="physical / believed sprocket radius (fault)"),
        DeclareLaunchArgument("track_width_scale", default_value="1.0",
                              description="physical track separation / CAD value (fault)"),
        DeclareLaunchArgument("cad_mesh", default_value="true",
                              description="draw the Beast's CAD model (false: boxes)"),
        DeclareLaunchArgument("model_name", default_value="ugv"),
        DeclareLaunchArgument("x", default_value="-55.0", description="start x, cm"),
        DeclareLaunchArgument("y", default_value="0.0", description="start y, cm"),
        DeclareLaunchArgument("yaw_deg", default_value="0.0", description="start heading, deg"),
        DeclareLaunchArgument("gz_verbosity", default_value="2"),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_setup)])
