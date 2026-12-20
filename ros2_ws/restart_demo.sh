#!/bin/bash
# restart the simulated two-arm system
for p in $(ps -eo pid,args | awk '/demo.launch.py|move_to_pose.py|move_group|ros2_control_node|robot_state_publisher/ && !/awk/{print $1}'); do kill $p 2>/dev/null; done; sleep 2
source ~/ros_env.sh; (setsid nohup ros2 launch yam_moveit demo.launch.py "$@" > ~/yam_ws/demo.log 2>&1 < /dev/null &)
for k in $(seq 1 30); do grep -q "You can start planning now" ~/yam_ws/demo.log && break; sleep 1; done; sleep 3; echo "system up"
