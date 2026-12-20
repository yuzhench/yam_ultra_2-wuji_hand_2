#!/bin/bash
# Build the ROS 2 packages. Runs outside the robot Python environment on purpose (code generation needs the system Python).
set -e
unset VIRTUAL_ENV PYTHONPATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH; export PATH=/usr/local/bin:/usr/bin:/bin
source /opt/ros/jazzy/setup.bash; cd ~/yam_ws; colcon build --symlink-install --event-handlers console_cohesion- "$@"
