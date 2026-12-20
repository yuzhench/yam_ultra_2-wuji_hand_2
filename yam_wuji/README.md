# yam_wuji — YAM Ultra 2 + 转接件 v0.8 + Wuji Hand 2.2

NUC 上在 `~/yam_wuji`,用 `~/i2rt/.venv` 环境(手臂、手、相机的库都在里面)。

| 文件 | 作用 |
|---|---|
| `joint_control.sh` / `joint_control.py` | 关节控制网页(8092):拖滑块改橙色目标 → 点执行才动。手臂 6 个关节 + 手指 20 个关节。`--sim` 用模拟电机。碰撞检查需要 MoveIt 在运行(`~/yam_ws/restart_demo.sh`) |
| `arm_driver.py` | 上面网页的控制部分(没有界面):通电、平滑运动、停、被挡住时让开、故障处理 |
| `can_lock.py` | 同一条 CAN 总线只允许一个程序控制;只读工具看到锁就只旁听 |
| `test_driver.py` | 控制部分的测试:不带参数用模拟电机,带 vcan 名称时走真机的完整启动流程 |
| `calibrate_app.py` | 浏览器校准:掌心朝上 → 点确定 → 读关节角 → 算出手绕第 6 关节的安装角。默认仿真;`--real` 连真实手臂但只读角度、电机不通电,用手转手腕;`--real --powered` 才通电进零重力 |
| `live_view.py` | 实时看板:3D 姿势 + 每个关节角度,只读。手臂有程序在控制时只旁听 CAN;`--sides right left` 看两侧,`--demo` 看演示 |
| `handeye_app.py` | 手眼标定(浏览器),ChArUco 板(`handeye/board/` 有打印文件)。`--role wrist_right/wrist_left`:相机在手腕、板子放桌上;`--role fixed_1/fixed_2`:相机固定、板子装在手臂末端 |
| `handeye/solver.py`、`handeye/camcal.py` | 手眼标定的求解和采样流程 |
| `handeye/config.py` | 板子尺寸和采样门限 |
| `handeye/board/` | 标定板 PDF(A3) |
| `handeye_io.py` | 把手臂关节角换成求解代码要的"tracker 位姿",以及 RealSense 读取和仿真 |
| `geometry.py` | 各坐标系、校准公式、整机模型 `build_model()`、末端重量 `ee_parameters()`、`load_theta()` / `T_flange_hand()` |
| `test_geometry.py` | 不接硬件的自检 |
| `assets/mount/` | 转接件 STL、STEP、装配说明 `README_CN.md` |
| `assets/hand/` | 官方 Wuji Hand 2.2 模型(左右手) |

## 用校准结果控制真机
```python
import geometry as g
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType

theta = g.load_theta("right")                 # 没有真机校准结果会报错
mass, inertia = g.ee_parameters("right", theta)
robot = get_yam_robot(channel="can0", arm_type=ArmType.YAM_ULTRA_2, gripper_type=GripperType.NO_GRIPPER,
                      ee_mass=mass, ee_inertia=inertia)
T = g.T_flange_hand(theta)                    # 第 6 关节坐标系 -> 手的 URDF 根坐标系
```

## 用手眼标定结果
```python
T = g.load_extrinsic("wrist_right")   # wrist_*: T_flange_cam(相机 -> 第 6 关节);fixed_*: T_base_cam(相机 -> 手臂底座)
```
坐标系是彩色相机光心(z 向前,x 向右,y 向下)。仿真结果会被拒绝,除非 `allow_sim=True`。

## 几何依据(2026-12-19 从模型文件量出)
- 转接件底面 = 夹爪电机黑色外壳前端面,在第 6 关节坐标系 z = 45.0 mm,与关节轴同心。
- 手的 URDF 原点 = 金属 X 板背面,在转接件坐标系 z = 24.8 mm;掌心法线:右手 = 转接件 +X,左手 = -X(安装角为 0 时)。

## 还没核实
- 标定板 `print_scale` 0.97 没有用卡尺确认过;之前两次拟合都偏大(+0.6%、+2.4%)。改 `handeye/config.py`。
- 手眼标定只在仿真里测过(`test_handeye.py`),没有接过真实相机和手臂。
- 零重力模式的末端重量没有算上相机和相机支架。
- 重量是估计值:夹爪电机 300 g、螺丝 50 g、打印件按 100% 填充。称重后写进 `config/masses.json`,例如 `{"gripper_motor": 0.31, "mount_base": 0.05}`。
- 假定拆掉夹爪后只剩电机本体,没有其他支架。
- 假定手臂底座水平安装。
- `calibrate_app.py --real --powered`(零重力)没有在真实手臂上用过。只读模式和 `live_view.py` 已接过真实手臂和手。
- 看板和控制程序能不能同时连同一只手,没有测过。
- 左手的转接件方向按右手镜像推算,没有左手的装配参考。
- 右手安装角是 180°:掌心目测得到 -174.1°,手腕 IMU 测重力方向得到 179.2°,而安装孔每 60° 一个。
- 关节控制页只有三个按钮:执行(需要时自动通电)、停止(停住并保持出力)、完全放松(断电;手臂没收起时要 3 秒内点两次)。关掉这个程序手臂也会断电落下,先收起再关。
