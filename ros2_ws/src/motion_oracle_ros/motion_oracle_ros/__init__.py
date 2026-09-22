"""ROS 2 integration for the camera-based motion-control test oracle.

Two nodes:

``oracle_node``      publishes overhead-camera ground truth as a pose topic, so
                     rviz, rosbag and anything else in the system can see it.
``acceptance_node``  runs the full acceptance suite against a live robot and
                     exits with a CI-actionable code.

Both are thin wrappers over the ``motion_oracle`` package, which is the point:
the acceptance decision must be identical whether it was reached in CI on the
simulator or on the bench against hardware.
"""

__version__ = "1.0.0"
