#!/usr/bin/env python3
"""Browser page for trying move_fast / move_straight / move_avoid on the simulated arms:  python try_moves.py
Open http://localhost:8094 (from another computer: ssh -L 8094:localhost:8094 <user>@<nuc>)."""
import sys, threading, time
from pathlib import Path
import mujoco, numpy as np, viser
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from yam_moveit.arm import Arm

sys.path.insert(0, str(Path.home() / "yam_wuji"))
import geometry as g  # noqa: E402
from calibrate_app import Scene  # noqa: E402

arms = {"Right arm": Arm("right"), "Left arm": Arm("left")}; node = arms["Right arm"].node; Q = {}
node.create_subscription(JointState, "/joint_states", lambda m: Q.update(zip(m.name, m.position)), 10)
scene_srv = node.create_client(ApplyPlanningScene, "apply_planning_scene"); scene_srv.wait_for_service()
while "right_joint1" not in Q or "left_joint1" not in Q: time.sleep(0.05)
base = {"Right arm": (0, arms["Right arm"].tf.lookup_transform("world", "right_base", __import__("rclpy").time.Time()).transform.translation.y, 0)}
base["Left arm"] = (0, -base["Right arm"][1], 0)

sv = viser.ViserServer(host="127.0.0.1", port=8094, verbose=False); sv.scene.set_up_direction("+z"); sv.gui.configure_theme(control_width="large")
sv.scene.add_box("/table", dimensions=(1.2, 1.8, 0.04), position=(0.25, 0, -0.021), color=(205, 200, 190))
sv.initial_camera.position, sv.initial_camera.look_at = (1.5, -0.9, 1.0), (0.3, 0, 0.25)
models = {}
for name, a in arms.items():
    sv.scene.add_frame(f"/{a.side}", position=base[name], show_axes=False); models[name] = Scene(sv, g.build_model(a.side, 0.0), f"/{a.side}")
fk = {n: mujoco.MjData(m.m) for n, m in models.items()}; OFF = {n: np.linalg.inv(arms[n].pose("flange")) @ arms[n].pose("palm") for n in arms}

sv.gui.add_markdown("### Three ways from A to B (simulation)\nDrag the axes in the view to set the target, then press a button below.\n\n🟠 `move_fast` · 🔵 `move_straight` · 🟢 `move_avoid`")
which = sv.gui.add_dropdown("Arm", tuple(arms)); vmax = sv.gui.add_slider("Max speed rad/s", 0.1, 2.0, 0.1, 1.0); amax = sv.gui.add_slider("Max acceleration rad/s²", 0.5, 10.0, 0.5, 3.0); hmax = sv.gui.add_slider("Max palm speed m/s (0 = no limit)", 0.0, 1.0, 0.05, 0.0)
ignore = sv.gui.add_checkbox("Ignore collisions (fast and straight only)", False); obstacle = sv.gui.add_checkbox("Add an obstacle (draggable)", False)
COLOR = {"move_fast": (240, 130, 20), "move_straight": (40, 110, 230), "move_avoid": (30, 160, 90)}
btn = {m: sv.gui.add_button(m, color=c) for m, c in zip(COLOR, ("orange", "blue", "green"))}
b_cmp, b_stop, b_back = sv.gui.add_button("Only draw the three paths, do not move"), sv.gui.add_button("Stop", color="red"), sv.gui.add_button("Put the target back at the palm")
text = sv.gui.add_markdown("")
def quat(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); return q
target = sv.scene.add_transform_controls("/target", scale=0.14); box = sv.scene.add_transform_controls("/obstacle", scale=0.12, disable_rotations=True, position=(0.5, -0.17, 0.18), visible=False)
sv.scene.add_box("/obstacle/body", dimensions=(0.10, 0.04, 0.36), color=(200, 70, 60))

def reset_target(*_, away=False):
    T = arms[which.value].pose()
    if away: T[:3, 3] += [-0.10, 0.30 if which.value == "Right arm" else -0.30, -0.10]      # something to look at on the first click
    target.position, target.wxyz = T[:3, 3], quat(T[:3, :3])
def goal():
    T = np.eye(4); R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(target.wxyz, float)); T[:3, :3], T[:3, 3] = R.reshape(3, 3), target.position; return T
def set_box(*_):
    box.visible = obstacle.value; o = CollisionObject(id="obstacle", operation=CollisionObject.ADD if obstacle.value else CollisionObject.REMOVE); o.header.frame_id = "world"
    if obstacle.value:
        p = Pose(); p.position.x, p.position.y, p.position.z = map(float, box.position); p.orientation.w = 1.0
        o.primitives, o.primitive_poses = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.10, 0.04, 0.36])], [p]
    s = PlanningScene(is_diff=True); s.robot_state.is_diff = True; s.world.collision_objects = [o]; scene_srv.call_async(ApplyPlanningScene.Request(scene=s))
def draw(m, r):
    n = which.value; d, P = fk[n], []
    for p in r.trajectory.points:
        for i, v in enumerate(p.positions): d.joint(f"joint{i+1}").qpos[0] = v
        mujoco.mj_kinematics(models[n].m, d); F = np.eye(4); F[:3, :3], F[:3, 3] = d.body("gripper").xmat.reshape(3, 3), d.body("gripper").xpos; P.append((F @ OFF[n])[:3, 3] + base[n])
    P = np.array(P, np.float32); sv.scene.add_line_segments(f"/path/{m}", points=np.stack([P[:-1], P[1:]], 1), colors=COLOR[m], line_width=5)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
def clear():
    for m in COLOR: sv.scene.add_line_segments(f"/path/{m}", points=np.zeros((1, 2, 3), np.float32), colors=(0, 0, 0), line_width=1)
def line(m, r, L): return f"| `{m}` | {'✅ ' + r.message if r.success else '❌ ' + r.message} | {r.planning_time*1e3:.0f} ms | " + (f"{r.duration:.2f} s | {L*100:.0f} cm |" if r.success else "— | — |")
HEAD = "| | Result | Planning | Motion | Path |\n|---|---|---|---|---|\n"; busy = threading.Lock()
def call(m, plan_only): kw = {} if m == "move_avoid" else dict(ignore_collisions=ignore.value); return getattr(arms[which.value], m)(goal(), max_velocity=vmax.value, max_acceleration=amax.value, max_hand_speed=hmax.value, plan_only=plan_only, **kw)
def job(ms, move):
    if not busy.acquire(blocking=False): return
    try:
        clear(); rows = ""
        for m in ms:
            text.content = HEAD + rows + f"| `{m}` | planning… | | | |"; r = call(m, True); L = draw(m, r) if r.success else 0
            if r.success and move: text.content = HEAD + rows + f"| `{m}` | moving… | | | |"; r = call(m, False); L = draw(m, r) if r.success else L
            rows += line(m, r, L) + "\n"; text.content = HEAD + rows
    except Exception as e: text.content = f"⚠ {e}"  # noqa: BLE001
    finally: busy.release()
for m, b in btn.items(): b.on_click(lambda _, m=m: threading.Thread(target=job, args=([m], True), daemon=True).start())
b_cmp.on_click(lambda _: threading.Thread(target=job, args=(list(COLOR), False), daemon=True).start()); b_stop.on_click(lambda _: [a.stop() for a in arms.values()])
b_back.on_click(reset_target); which.on_update(lambda _: reset_target(away=True)); obstacle.on_update(set_box); box.on_update(set_box); reset_target(away=True); print("open http://localhost:8094", flush=True)
while True:
    time.sleep(0.04)
    for n, m in models.items():
        q = [Q[f"{arms[n].side}_joint{i}"] for i in range(1, 7)]
        if getattr(m, "last", None) != q: m.last = q; m.update(q)
