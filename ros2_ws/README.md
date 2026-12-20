# 双臂 ROS 2 系统(Jazzy,运行在 NUC 的 `~/yam_ws`)

```bash
source ~/ros_env.sh                       # 每个新终端先运行
ros2 launch yam_moveit demo.launch.py     # 启动仿真系统(虚拟电机)
python ~/yam_ws/src/yam_moveit/scripts/try_moves.py   # 网页 http://localhost:8094
```

## 从 A 到 B
```python
from yam_moveit.arm import Arm
arm = Arm("right")                 # 或 "left"
T = arm.pose()                     # 手掌现在的位姿,4x4,world 坐标系
T[2, 3] += 0.05
arm.move_fast(T)                   # 最快,手掌走弧线
arm.move_straight(T)               # 手掌走直线
arm.move_avoid(T)                  # 绕开两条手臂、两只手、桌子和添加的物体
arm.stop()
```
可选参数,不填用默认值:

| 参数 | 默认 | 硬上限(填再大也不会超过) |
|---|---|---|
| `max_velocity`(rad/s) | 1.0 | 关节 1–3:1.5,关节 4–6:2.0 |
| `max_acceleration`(rad/s²) | 3.0 | 关节 1–3:6,关节 4–6:10 |
| `max_hand_speed`(m/s) | 不限 | — |
| `tool` | `"palm"` | 或 `"flange"` |
| `ignore_collisions` | `False` | 只对 `move_fast`、`move_straight` |
| `plan_only` / `wait` | `False` / `True` | |

前两个可以填一个数(所有关节),也可以填 6 个数(每个关节)。默认值和硬上限在 `src/yam_moveit/yam_moveit/timing.py` 开头。

返回:`.success`、`.message`、`.planning_time`、`.duration`、`.trajectory`。

- `move_fast`、`move_straight` 默认检查碰撞,会撞就不动并说明原因。
- world:两个底座的中点、桌面高度;x 向前,y 向左,z 向上。palm:x 指向指尖,z 从掌心向外。
- 别的语言或 ROS 程序直接用 action `/move_to_pose`(`yam_interfaces/action/MoveToPose`)。

## 文件
| 文件 | 作用 |
|---|---|
| `src/yam_moveit/yam_moveit/arm.py` | 上面的 Python 接口 |
| `src/yam_moveit/scripts/move_to_pose.py` | 节点:检查终点、选规划器、执行、停止 |
| `src/yam_moveit/yam_moveit/timing.py` | 速度曲线:平滑,并保证不超过任何限制 |
| `src/yam_moveit/scripts/update_model.sh` | 重新生成整机模型和碰撞表。手的安装角校准后、量出两臂间距后要运行,例如 `--spacing 0.58` |
| `src/yam_moveit/scripts/test_move_to_pose.py` | 自动检查(`right` / `left`) |
| `src/yam_moveit/launch/demo.launch.py` | 仿真启动文件 |
| `build.sh` | 编译 |

## 还没做 / 没核实
- 现在接的是虚拟电机,没有接真机。真机的手臂 node 还没写。
- 两臂间距 60 cm 是假定值;手的安装角没校准,按 0 处理。
- 同一时间只能有一条手臂执行 A 到 B。
- 停止是立即停住,真机上要改成平稳刹停(在手臂 node 里做)。
- 速度、加速度的默认值和硬上限是暂定值,没有在真机上试过。
