#!/usr/bin/env python3
"""Checks the three motions in simulation on both arms, including everything that must be refused."""
import sys, time
import numpy as np, rclpy
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.action import ActionClient
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener
from yam_interfaces.action import MoveToPose

rclpy.init(); n = rclpy.create_node("test_move"); tf = Buffer(); TransformListener(tf, n)
act = ActionClient(n, MoveToPose, "move_to_pose"); scene = n.create_client(ApplyPlanningScene, "apply_planning_scene"); assert act.wait_for_server(20); scene.wait_for_service()
def wait(f, t=60): rclpy.spin_until_future_complete(n, f, timeout_sec=t); return f.result()
def spin(t):
    e = time.time() + t
    while time.time() < e: rclpy.spin_once(n, timeout_sec=0.01)
def palm(a): x = tf.lookup_transform("world", f"{a}_palm", rclpy.time.Time()).transform; return np.array([x.translation.x, x.translation.y, x.translation.z]), x.rotation
def P(xyz, q): p = PoseStamped(); p.header.frame_id = "world"; p.pose.position.x, p.pose.position.y, p.pose.position.z = map(float, xyz); p.pose.orientation = q; return p
def go(arm, p, m, ignore=False, cancel=None, v=1.4, track=None):
    h = wait(act.send_goal_async(MoveToPose.Goal(arm=arm, target=p, method=m, ignore_collisions=ignore, max_velocity=[float(v)], max_acceleration=[5.0]))); f = h.get_result_async(); t = time.time(); done = False
    while not f.done():
        rclpy.spin_once(n, timeout_sec=0.01)
        if track is not None: track.append(palm(arm)[0])
        if cancel and time.time() - t > cancel and not done: h.cancel_goal_async(); done = True
    return f.result().result
def box(add, at=(0, 0, 0)):
    o = CollisionObject(id="obstacle", operation=CollisionObject.ADD if add else CollisionObject.REMOVE); o.header.frame_id = "world"
    if add: o.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.10, 0.04, 0.36])]; b = Pose(); b.position.x, b.position.y, b.position.z = map(float, at); b.orientation.w = 1.0; o.primitive_poses = [b]
    s = PlanningScene(is_diff=True); s.robot_state.is_diff = True; s.world.collision_objects = [o]; wait(scene.call_async(ApplyPlanningScene.Request(scene=s)))
bad = 0
def check(name, ok, info=""):
    global bad; bad += not ok; print(("  ok   " if ok else "  FAIL ") + name, info, flush=True)

spin(1.5); Q = {a: palm(a)[1] for a in ("right", "left")}
for arm, s in [x for x in (("right", -1), ("left", 1)) if x[0] in (sys.argv[1:] or ["right", "left"])]:
    print(arm); A, B = P([0.42, s * 0.45, 0.30], Q[arm]), P([0.42, s * 0.08, 0.30], Q[arm]); box(False); go(arm, A, "move_avoid")
    for m in ("move_fast", "move_straight", "move_avoid"):
        tr = []; r = go(arm, B, m, track=tr); spin(0.15); e = np.linalg.norm(palm(arm)[0] - [0.42, s * 0.08, 0.30]) * 1e3; X = np.array(tr); off = np.abs(np.hypot(X[:, 0] - 0.42, X[:, 2] - 0.30)).max() * 1e3
        check(f"{m:13s} arrives", r.success and e < 2, f"error {e:.2f} mm, plan {r.planning_time*1e3:.0f} ms, move {r.duration:.2f} s, off the line by {off:.0f} mm {'' if r.success else r.message}"); go(arm, A, "move_avoid")
    box(True, [0.50, s * 0.27, 0.18]); spin(0.2); p0 = palm(arm)[0]
    for m in ("move_fast", "move_straight"):
        r = go(arm, B, m); spin(0.1); check(f"{m:13s} refuses a blocked path and stays put", not r.success and np.linalg.norm(palm(arm)[0] - p0) < 1e-3, r.message)
    r = go(arm, B, "move_avoid"); check("move_avoid    goes around the box", r.success, f"plan {r.planning_time*1e3:.0f} ms, move {r.duration:.2f} s {'' if r.success else r.message}"); go(arm, A, "move_avoid")
    r = go(arm, B, "move_straight", ignore=True); check("move_straight with ignore_collisions moves", r.success, r.message); go(arm, A, "move_straight", ignore=True); box(False)
    r = go(arm, P([1.5, 0, 0.3], Q[arm]), "move_fast"); check("out of reach is refused", not r.success, r.message)
    r = go(arm, P([0.42, s * 0.3, 0.02], Q[arm]), "move_fast"); check("goal inside the table is refused", not r.success, r.message)
    r = go(arm, B, "move_fast", cancel=1.2, v=0.4); spin(0.5); d = palm(arm)[0]; spin(0.4); moved = np.linalg.norm(palm(arm)[0] - d) * 1e3; left = np.linalg.norm(d - [0.42, s * 0.08, 0.30]) * 1e3; check("cancel stops it on the way", not r.success and moved < 1 and left > 30, f"{r.message}, then moved {moved:.1f} mm, {left:.0f} mm before the goal"); go(arm, A, "move_avoid")
print("ALL OK" if not bad else f"{bad} FAILED")
