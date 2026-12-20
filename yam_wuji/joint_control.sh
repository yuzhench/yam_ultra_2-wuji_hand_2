#!/bin/bash
# Joint control page on port 8092:  joint_control.sh [--sim]
source ~/ros_env.sh
cd ~/yam_wuji && exec python -W ignore joint_control.py "$@"
