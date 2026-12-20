# yam_ultra_2-wuji_hand_2

I2RT **YAM Ultra 2** 机械臂 + 无疆 **Wuji Hand 2** 灵巧手的控制代码,跑在一台小电脑(Intel NUC,Ubuntu 24.04)上。

分层:**底层**用官方驱动(i2rt 控制手臂,wuji-sdk 控制手);**上层规划**用 MoveIt 2;多个传感器之间用 ROS 2 topic。

| 目录 | 内容 |
|---|---|
| [`yam_wuji/`](yam_wuji/README.md) | 手臂 + 手的几何、安装角校准、实时看板、**关节控制网页**、手眼标定、底层驱动和测试 |
| [`ros2_ws/`](ros2_ws/README.md) | ROS 2 Jazzy 工作区:双臂双手的碰撞模型,给末端 6D 位姿的三种走法 `move_fast` / `move_straight` / `move_avoid` |

## 网页(都在 NUC 本机端口上,远程用 `ssh -L` 转发)

| 端口 | 程序 | 作用 |
|---|---|---|
| 8090 | `yam_wuji/calibrate_app.py` | 手的安装角校准 |
| 8091 | `yam_wuji/live_view.py` | 实时看板,只读 |
| 8092 | `yam_wuji/joint_control.sh` | 关节控制:拖滑块定目标,点「执行」才动 |
| 8093 | `yam_wuji/handeye_app.py` | 手眼标定 |
| 8094 | `ros2_ws/src/yam_moveit/scripts/try_moves.py` | 三种末端运动在仿真里试 |

## 安装

代码按 NUC 上的目录写死:工作区在 `~/yam_ws`,Python 部分在 `~/yam_wuji`。克隆后建两个软链接:

```bash
git clone https://github.com/yuzhench/yam_ultra_2-wuji_hand_2.git ~/yam_ultra_2-wuji_hand_2
ln -s ~/yam_ultra_2-wuji_hand_2/ros2_ws ~/yam_ws
ln -s ~/yam_ultra_2-wuji_hand_2/yam_wuji ~/yam_wuji
cp ~/yam_ws/ros_env.sh ~/yam_ws/cyclonedds.xml ~/
```

需要:
- 官方 [i2rt](https://github.com/i2rt-robotics/i2rt)(手臂驱动和模型)、`wuji-sdk`(手)
- ROS 2 Jazzy + MoveIt 2(OMPL、Pilz、ros2_control 的 mock 硬件)、CycloneDDS
- Python 包:`numpy<2`、`scipy<1.16`、`mujoco`、`viser`、`trimesh`、`python-can`、`opencv-python`、`pyrealsense2`
- 手臂用 CANable(gs_usb)接 `can0`,1 Mbit/s;手用网线接 `192.168.1.0/24`(右手 .111,左手 .110)

然后生成机器人模型(网格从 i2rt 和 `yam_wuji/assets` 导出,没有放进仓库):

```bash
bash ~/yam_ws/src/yam_moveit/scripts/update_model.sh
bash ~/yam_ws/restart_demo.sh          # 仿真里的 MoveIt
```

## 目前的状态

- 真机上用过:读角度、安装角校准(右手 180°,手腕 IMU 核对)、关节控制页的简单动作。
- **到位后有轻微下沉**:末端重量(1.2 kg)和重心是估算的,还没有实测,正在处理。
- 只接过一条手臂(右)和一只手;左手安装角没校准;双臂之间的位置暂按 0.60 m 假设,等手眼标定。
- MoveIt 的三种走法、跟随控制只在仿真里测过。

## 许可证

MIT。`yam_wuji/assets/hand/` 里的手模型和 `yam_wuji/assets/mount/source/` 里的转接件 STEP 来自无疆科技,MIT 许可证,原许可证文件在旁边。
