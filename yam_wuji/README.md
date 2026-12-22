# yam_wuji — YAM Ultra 2 + mount v0.8 + Wuji Hand 2.2

On the NUC this lives in `~/yam_wuji` and uses the `~/i2rt/.venv` environment (it holds the arm, hand and camera libraries).

| File | Purpose |
|---|---|
| `joint_control.sh` / `joint_control.py` | Joint control page (8092): move the sliders to change the orange target, then press Execute. 6 arm joints + 20 finger joints. `--sim` uses simulated motors; `--fixed-com` stops the centre of mass from following the fingers (for comparison). The collision check needs MoveIt running (`~/yam_ws/restart_demo.sh`) |
| `arm_driver.py` | The control part of that page (no user interface): power, smooth motion, stopping, giving way when blocked, faults. In the gravity compensation the end effector's centre of mass follows the measured finger angles (by editing i2rt's internal model `robot.kdl.model`, i2rt v1.4.9) |
| `can_lock.py` | Only one program may control a CAN bus; read-only tools that see the lock only listen |
| `test_driver.py` | Tests of the control part: without arguments on simulated motors; with a vcan name through the real start-up path |
| `calibrate_app.py` | Calibration in the browser: palm up → Confirm → read the joint angles → mount angle of the hand about joint 6. Simulation by default; `--real` connects to the real arm but only reads angles with the motors unpowered (turn the wrist by hand); `--real --powered` powers the motors in zero-gravity mode |
| `live_view.py` | Live view: 3D pose + every joint angle, read only. Only listens on the CAN bus while another program controls the arm; `--sides right left` shows both sides, `--demo` shows demo data |
| `handeye_app.py` | Hand-eye calibration (browser) with a ChArUco board (print file in `handeye/board/`). `--role wrist_right/wrist_left`: camera on the wrist, board on the table; `--role fixed_1/fixed_2`: fixed camera, board on the end of the arm |
| `handeye/solver.py`, `handeye/camcal.py` | Hand-eye solver and the sampling flow |
| `handeye/config.py` | Board size and sampling thresholds |
| `handeye/board/` | Calibration board PDF (A3) |
| `handeye_io.py` | Turns arm joint angles into the "tracker pose" the solver expects; RealSense reading and simulation |
| `geometry.py` | Frames, calibration formula, full model `build_model()`, end-effector mass `ee_parameters()`, finger-dependent centre of mass `FingerMoment`, `load_theta()` / `T_flange_hand()` |
| `test_geometry.py` | Self-check without hardware |
| `assets/mount/` | Mount STL and STEP files, assembly notes `README.md` |
| `assets/hand/` | Official Wuji Hand 2.2 model (left and right) |

## Controlling the real arm with the calibration result
```python
import geometry as g
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType

theta = g.load_theta("right")                 # raises if there is no calibration from the real arm
mass, inertia = g.ee_parameters("right", theta)
robot = get_yam_robot(channel="can_right", arm_type=ArmType.YAM_ULTRA_2, gripper_type=GripperType.NO_GRIPPER,
                      ee_mass=mass, ee_inertia=inertia)
T = g.T_flange_hand(theta)                    # joint 6 frame -> the hand's URDF root frame
```

## Using the hand-eye result
```python
T = g.load_extrinsic("wrist_right")   # wrist_*: T_flange_cam (camera -> joint 6); fixed_*: T_base_cam (camera -> arm base)
```
The frame is the colour camera's optical centre (z forward, x right, y down). Results from simulation are refused unless `allow_sim=True`.

## Geometry (measured on the model files, 2026-12-19)
- Bottom of the mount = front face of the gripper motor's black housing, at z = 45.0 mm in the joint 6 frame, coaxial with the joint axis.
- Origin of the hand's URDF = back of the metal X plate, at z = 24.8 mm in the mount frame. Palm normal: right hand = mount +X, left hand = -X (at mount angle 0).

## Not verified yet
- The board's `print_scale` of 0.97 has not been checked with calipers; two earlier fits came out larger (+0.6%, +2.4%). Change it in `handeye/config.py`.
- Hand-eye calibration has only been tested in simulation (`test_handeye.py`), never with the real camera and arm.
- The end-effector mass in zero-gravity mode does not include the camera and its bracket.
- Masses are estimates: gripper motor 300 g, screws 50 g, printed parts at 100% infill. After weighing, write them to `config/masses.json`, e.g. `{"gripper_motor": 0.31, "mount_base": 0.05}`.
- Assumes that only the motor itself remains after the gripper is removed, with no other bracket.
- Assumes the arm base is mounted level.
- `calibrate_app.py --real --powered` (zero gravity) has not been used on the real arm. The read-only mode and `live_view.py` have been used with the real arm and hand.
- Whether the live view and the control program can connect to the same hand at the same time has not been tested.
- The left mount's orientation is mirrored from the right one; there is no assembly reference for the left hand.
- The right mount angle is 180°: palm up by eye gave -174.1°, gravity measured by the wrist IMU gave 179.2°, and the mount holes are 60° apart.
- The joint control page has three buttons: Execute (powers up when needed), Stop (stops and keeps holding), Relax (power off; when the arm is not folded, press twice within 3 s). Closing the program also cuts power and the arm falls: fold it first.
