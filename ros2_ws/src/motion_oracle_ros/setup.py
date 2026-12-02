from glob import glob

from setuptools import setup

package_name = "motion_oracle_ros"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/oracle.launch.py",
                                               "launch/acceptance.launch.py",
                                               "launch/gazebo.launch.py"]),
        ("share/" + package_name + "/config", ["config/oracle.yaml",
                                               "config/gz_bridge.yaml"]),
        ("share/" + package_name + "/rviz", ["rviz/gazebo.rviz"]),
        # Waveshare UGV Beast PT visual, converted from its STEP model.
        ("share/" + package_name + "/models/ugv_beast",
         sorted(glob("models/ugv_beast/*"))),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Masimba Collins",
    maintainer_email="Masimba249@gmail.com",
    description="ROS 2 integration for the camera-based motion-control test oracle",
    license="GPL-3.0-or-later",
    entry_points={
        "console_scripts": [
            "oracle_node = motion_oracle_ros.oracle_node:main",
            "acceptance_node = motion_oracle_ros.acceptance_node:main",
            "ugv_firmware_node = motion_oracle_ros.ugv_firmware_node:main",
            "capture_frames = motion_oracle_ros.capture_frames:main",
        ],
    },
)
