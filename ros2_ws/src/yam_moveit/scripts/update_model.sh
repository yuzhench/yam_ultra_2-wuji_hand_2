#!/bin/bash
# Regenerate the robot model and its collision matrix:  update_model.sh [--spacing 0.60]
# MoveIt's tool also switches off pairs it did not see touching in random poses ("Never"), which includes left fingers
# against right fingers. Those entries are removed: only neighbouring parts and parts touching in the open pose are skipped.
set -e
P=~/yam_ws/src/yam_moveit; source ~/ros_env.sh
python -W ignore $P/scripts/generate_model.py "$@"
~/yam_ws/build.sh > /dev/null; source ~/yam_ws/install/setup.bash
/opt/ros/jazzy/lib/moveit_setup_assistant/collisions_updater --urdf $P/urdf/yam_dual.urdf --srdf $P/config/yam_dual.srdf --output $P/config/yam_dual.srdf --trials 5000 --default --always > /dev/null 2>&1
sed -i '/reason="Never"/d' $P/config/yam_dual.srdf
grep -o 'reason="[A-Za-z]*"' $P/config/yam_dual.srdf | sort | uniq -c
