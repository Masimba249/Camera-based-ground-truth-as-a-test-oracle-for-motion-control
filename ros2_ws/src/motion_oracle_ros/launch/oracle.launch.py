"""Bring up the overhead camera and publish ground truth.

    ros2 launch motion_oracle_ros oracle.launch.py \
        ground_plane:=/path/to/ground_plane.yaml
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("image_topic", default_value="/overhead/image_raw"),
        DeclareLaunchArgument("config", default_value="",
                              description="motion_oracle config YAML"),
        DeclareLaunchArgument("ground_plane", default_value="",
                              description="ground-plane calibration YAML - "
                                          "strongly recommended on hardware"),
        DeclareLaunchArgument("publish_tf", default_value="false"),
    ]
    oracle = Node(
        package="motion_oracle_ros",
        executable="oracle_node",
        name="motion_oracle",
        output="screen",
        parameters=[{
            "image_topic": LaunchConfiguration("image_topic"),
            "config": LaunchConfiguration("config"),
            "ground_plane": LaunchConfiguration("ground_plane"),
            "publish_tf": LaunchConfiguration("publish_tf"),
        }],
    )
    return LaunchDescription(args + [oracle])
