# Two-arm ROS 2 system (Jazzy, in `~/yam_ws` on the NUC)

```bash
source ~/ros_env.sh                       # first, in every new terminal
ros2 launch yam_moveit demo.launch.py     # start the simulated system (virtual motors)
python ~/yam_ws/src/yam_moveit/scripts/try_moves.py   # web page at http://localhost:8094
```

## From A to B
```python
from yam_moveit.arm import Arm
arm = Arm("right")                 # or "left"
T = arm.pose()                     # current palm pose, 4x4, world frame
T[2, 3] += 0.05
arm.move_fast(T)                   # fastest; the palm moves along an arc
arm.move_straight(T)               # the palm moves in a straight line
arm.move_avoid(T)                  # goes around both arms, both hands, the table and any added objects
arm.stop()
```
Optional parameters (defaults are used when left out):

| Parameter | Default | Hard limit (larger values are capped) |
|---|---|---|
| `max_velocity` (rad/s) | 1.0 | joints 1–3: 1.5, joints 4–6: 2.0 |
| `max_acceleration` (rad/s²) | 3.0 | joints 1–3: 6, joints 4–6: 10 |
| `max_hand_speed` (m/s) | no limit | — |
| `tool` | `"palm"` | or `"flange"` |
| `ignore_collisions` | `False` | only for `move_fast` and `move_straight` |
| `plan_only` / `wait` | `False` / `True` | |

The first two take one number (all joints) or six numbers (one per joint). Defaults and hard limits are at the top of `src/yam_moveit/yam_moveit/timing.py`.

Returns: `.success`, `.message`, `.planning_time`, `.duration`, `.trajectory`.

- `move_fast` and `move_straight` check for collisions by default; if the motion would collide they do not move and say why.
- world: midpoint between the two bases, at table height; x forward, y left, z up. palm: x towards the fingertips, z out of the palm.
- Other languages or ROS programs can use the action `/move_to_pose` (`yam_interfaces/action/MoveToPose`) directly.

## Files
| File | Purpose |
|---|---|
| `src/yam_moveit/yam_moveit/arm.py` | The Python interface above |
| `src/yam_moveit/scripts/move_to_pose.py` | Node: checks the goal, picks the planner, executes, stops |
| `src/yam_moveit/yam_moveit/timing.py` | Speed profile: smooth and never above any limit |
| `src/yam_moveit/scripts/update_model.sh` | Regenerates the full model and collision matrix. Run it after calibrating a hand's mount angle or measuring the distance between the arms, e.g. `--spacing 0.58` |
| `src/yam_moveit/scripts/test_move_to_pose.py` | Automatic checks (`right` / `left`) |
| `src/yam_moveit/launch/demo.launch.py` | Simulation launch file |
| `build.sh` | Build |

## Not done / not verified
- Runs on virtual motors; not connected to the real arm. The real arm's node is not written yet.
- The 60 cm between the arms is an assumption. The left hand's mount angle is not calibrated (the right one is 180°).
- Only one arm at a time can run an A-to-B motion.
- Stop halts immediately; on the real arm it must become a smooth stop (to be done in the arm node).
- Default and maximum speeds and accelerations are provisional and have not been tried on the real arm.
