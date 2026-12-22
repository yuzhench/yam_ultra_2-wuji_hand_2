# yam_ultra_2-wuji_hand_2

Control code for the I2RT **YAM Ultra 2** arm with the **Wuji Hand 2** dexterous hand, running on a small PC (Intel NUC, Ubuntu 24.04).

Layers: the **low level** uses the official drivers (i2rt for the arm, wuji-sdk for the hand); **planning** uses MoveIt 2; sensors talk to each other over ROS 2 topics.

| Folder | Contents |
|---|---|
| [`yam_wuji/`](yam_wuji/README.md) | Arm + hand geometry, mount-angle calibration, live view, **joint control page**, hand-eye calibration, low-level driver and tests |
| [`ros2_ws/`](ros2_ws/README.md) | ROS 2 Jazzy workspace: collision model of both arms and hands, three ways to reach a 6D end-effector pose: `move_fast` / `move_straight` / `move_avoid` |

## Web pages (local ports on the NUC; forward them with `ssh -L` to use them remotely)

| Port | Program | Purpose |
|---|---|---|
| 8090 | `yam_wuji/calibrate_app.py` | Calibrate the hand's mount angle |
| 8091 | `yam_wuji/live_view.py` | Live view, read only |
| 8092 | `yam_wuji/joint_control.sh` | Joint control: set a target with the sliders; nothing moves until you press "Execute" |
| 8093 | `yam_wuji/handeye_app.py` | Hand-eye calibration |
| 8094 | `ros2_ws/src/yam_moveit/scripts/try_moves.py` | Try the three end-effector motions in simulation |

## Installation

The code expects the NUC's layout: the workspace at `~/yam_ws` and the Python part at `~/yam_wuji`. After cloning, make two symbolic links:

```bash
git clone https://github.com/yuzhench/yam_ultra_2-wuji_hand_2.git ~/yam_ultra_2-wuji_hand_2
ln -s ~/yam_ultra_2-wuji_hand_2/ros2_ws ~/yam_ws
ln -s ~/yam_ultra_2-wuji_hand_2/yam_wuji ~/yam_wuji
cp ~/yam_ws/ros_env.sh ~/yam_ws/cyclonedds.xml ~/
```

Give each arm's USB-CAN adapter a fixed name. Linux names CAN adapters `can0`, `can1`, ... in the order they appear
(plug order, probe order at boot), so after a re-plug or a reboot the two arms can swap names. The udev rules in
[`yam_wuji/udev/`](yam_wuji/udev) name each adapter by its USB serial number instead (`can_right`, `can_left`) and
bring it up at 1 Mbit/s. Put your own adapters' serial numbers in `70-yam-can-names.rules` first:

```bash
udevadm info -q property -p /sys/class/net/can0 | grep ID_SERIAL_SHORT     # once for each adapter
sudo cp ~/yam_wuji/udev/*.rules /etc/udev/rules.d/ && sudo udevadm control --reload
# then unplug and re-plug the adapters (or reboot): ip -br link shows can_right and can_left
```

The name follows the adapter, not the USB port: keep each adapter on its own arm's CAN cable (label them).

Requirements:
- The official [i2rt](https://github.com/i2rt-robotics/i2rt) (arm driver and model) and `wuji-sdk` (hand)
- ROS 2 Jazzy + MoveIt 2 (OMPL, Pilz, ros2_control mock hardware), CycloneDDS
- Python packages: `numpy<2`, `scipy<1.16`, `mujoco`, `viser`, `trimesh`, `python-can`, `opencv-python`, `pyrealsense2`
- Each arm on its own CANable (gs_usb) at 1 Mbit/s, named `can_right` / `can_left` (see above); the hands over Ethernet on `192.168.1.0/24` (right hand .111, left hand .110)

Then generate the robot model (the meshes are exported from i2rt and `yam_wuji/assets` and are not in the repository):

```bash
bash ~/yam_ws/src/yam_moveit/scripts/update_model.sh
bash ~/yam_ws/restart_demo.sh          # MoveIt in simulation
```

## Status

- Used on the real hardware: reading joint angles, mount-angle calibration (right hand 180°, cross-checked with the wrist IMU), simple moves from the joint control page.
- **Slight sag after arriving**: the end effector's mass (1.2 kg) and centre of mass are estimates, not measured yet; being worked on. The centre of mass in the gravity model already follows the fingers.
- Both arms and both hands are connected. The left hand's mount angle is calibrated palm-up by eye (-150°); the distance between the arms is assumed to be 0.60 m until hand-eye calibration.
- The three MoveIt motions and continuous following have only been tested in simulation.

## License

MIT. The hand model in `yam_wuji/assets/hand/` and the adapter STEP files in `yam_wuji/assets/mount/source/` come from Wuji Technology under the MIT license; their license file is next to them.
