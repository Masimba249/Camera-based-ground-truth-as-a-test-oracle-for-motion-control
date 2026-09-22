"""Run the acceptance suite against a live robot.

    ros2 launch motion_oracle_ros acceptance.launch.py \
        ground_plane:=/path/to/ground_plane.yaml build_id:=rc-7 runs:=20

The node exits with 0 accepted, 1 rejected, 2 rig error, 3 inconclusive. Use
`on_exit` or run the executable directly if you need CI to see that code -
`ros2 launch` does not propagate it.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("image_topic", default_value="/overhead/image_raw"),
        DeclareLaunchArgument("cmd_topic", default_value="/cmd_vel"),
        DeclareLaunchArgument("odom_topic", default_value="/odom"),
        DeclareLaunchArgument("config", default_value=""),
        DeclareLaunchArgument("ground_plane", default_value=""),
        DeclareLaunchArgument("build_id", default_value="hardware"),
        DeclareLaunchArgument("runs", default_value="20"),
        DeclareLaunchArgument("results_dir", default_value="results"),
    ]
    acceptance = Node(
        package="motion_oracle_ros",
        executable="acceptance_node",
        name="motion_oracle_acceptance",
        output="screen",
        parameters=[{
            "image_topic": LaunchConfiguration("image_topic"),
            "cmd_topic": LaunchConfiguration("cmd_topic"),
            "odom_topic": LaunchConfiguration("odom_topic"),
            "config": LaunchConfiguration("config"),
            "ground_plane": LaunchConfiguration("ground_plane"),
            "build_id": LaunchConfiguration("build_id"),
            "runs": LaunchConfiguration("runs"),
            "results_dir": LaunchConfiguration("results_dir"),
            "sequential": True,
        }],
    )
    return LaunchDescription(args + [acceptance])
