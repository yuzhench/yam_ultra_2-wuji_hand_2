# Load ROS 2 Jazzy together with the robot Python environment:   source ~/ros_env.sh
# Discovery stays on this machine: without this, ROS 2 announces itself to the whole campus network.
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp          # recommended for MoveIt; delivered all images in our test
export CYCLONEDDS_URI=file://$HOME/cyclonedds.xml
source /opt/ros/jazzy/setup.bash
[ -f "$HOME/yam_ws/install/setup.bash" ] && source "$HOME/yam_ws/install/setup.bash"
source "$HOME/yam_env/bin/activate"
