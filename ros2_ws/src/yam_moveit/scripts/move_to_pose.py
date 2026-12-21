#!/usr/bin/env python3
"""Action server /move_to_pose (yam_interfaces/MoveToPose): 6-D pose in, one smooth motion, stop there.

method         planner            path of the tool
move_fast      Pilz PTP           curve, shortest time
move_straight  Pilz LIN           straight line
move_avoid     OMPL RRT-Connect   around obstacles; the search is random, so the shortest of several results is used

The planner decides the path; how fast to go along it is decided afterwards, the same way for all three:
see yam_moveit/timing.py
"""
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (AllowedCollisionEntry, BoundingVolume, Constraints, MoveItErrorCodes, OrientationConstraint, PositionConstraint, RobotTrajectory)
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from rclpy.action import ActionClient, ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from yam_interfaces.action import MoveToPose
from yam_moveit.timing import (DEFAULT_ACCELERATION, DEFAULT_VELOCITY, HARD_ACCELERATION, HARD_VELOCITY, HandFK, limits, retime)

PLANNER = {"move_fast": ("pilz_industrial_motion_planner", "PTP"), "move_straight": ("pilz_industrial_motion_planner", "LIN"),
           "move_avoid": ("ompl", "RRTConnectkConfigDefault")}
SEARCHES = 6                  # "move_avoid": number of paths to find, the shortest one wins
GIVE_UP_S = 6.0               # "move_avoid": stop searching after this time
ERR = {v: k for k, v in MoveItErrorCodes.__dict__.items() if k.isupper() and isinstance(v, int)}
ERR = ERR or {getattr(MoveItErrorCodes, k): k for k in dir(MoveItErrorCodes) if k.isupper()}


def T_of(p):
    T = np.eye(4); q = p.orientation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(); T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


def pose_of(T):
    p = Pose(); q = Rotation.from_matrix(T[:3, :3]).as_quat()
    p.position.x, p.position.y, p.position.z = map(float, T[:3, 3]); p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, q)
    return p


def length(result):
    q = np.array([p.positions for p in result.planned_trajectory.joint_trajectory.points])
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


class MoveToPoseNode(Node):
    def __init__(self):
        super().__init__("move_to_pose")
        cb = ReentrantCallbackGroup()
        self.tf = Buffer(); self.listener = TransformListener(self.tf, self)
        self.plan = ActionClient(self, MoveGroup, "move_action", callback_group=cb)
        self.execute = ActionClient(self, ExecuteTrajectory, "execute_trajectory", callback_group=cb)
        self.ik = self.create_client(GetPositionIK, "compute_ik", callback_group=cb)
        self.valid = self.create_client(GetStateValidity, "check_state_validity", callback_group=cb)
        self.stop = self.create_publisher(String, "trajectory_execution_event", 5)
        self.busy = threading.Lock()
        self.server = ActionServer(self, MoveToPose, "move_to_pose", self.run, callback_group=cb, cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.links, self.fk, self.urdf = None, {}, None
        self.create_subscription(String, "/robot_description", lambda m: setattr(self, "urdf", m.data), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.get_logger().info("ready: action /move_to_pose")

    def lookup(self, target, source):
        t = self.tf.lookup_transform(target, source, rclpy.time.Time(), rclpy.duration.Duration(seconds=1.0)).transform
        p = Pose(); p.position.x, p.position.y, p.position.z, p.orientation = t.translation.x, t.translation.y, t.translation.z, t.rotation
        return T_of(p)

    def request(self, arm, T, method, scale, avoid):
        g = MoveGroup.Goal(); r = g.request; tip = f"{arm}_palm"
        r.group_name, (r.pipeline_id, r.planner_id) = f"{arm}_arm", PLANNER[method]
        r.max_velocity_scaling_factor, r.max_acceleration_scaling_factor = scale
        r.num_planning_attempts, r.allowed_planning_time = (4, 3.0) if method == "move_avoid" else (1, 5.0)
        r.start_state.is_diff = True
        pc, oc, p = PositionConstraint(), OrientationConstraint(), pose_of(T)
        pc.header.frame_id = oc.header.frame_id = "world"; pc.link_name = oc.link_name = tip; pc.weight = oc.weight = 1.0
        pc.constraint_region = BoundingVolume(primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.0005])], primitive_poses=[Pose(position=p.position)])
        oc.orientation = p.orientation; oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = 0.002
        r.goal_constraints = [Constraints(position_constraints=[pc], orientation_constraints=[oc])]
        g.planning_options.plan_only = True
        s = g.planning_options.planning_scene_diff; s.is_diff = s.robot_state.is_diff = True
        if not avoid:                                          # for this request only: every contact is allowed
            m = s.allowed_collision_matrix; m.entry_names = self.links; n = len(self.links)
            m.entry_values = [AllowedCollisionEntry(enabled=[True] * n) for _ in range(n)]
            m.default_entry_names, m.default_entry_values = self.links, [True] * n
        return g

    async def within(self, fut, seconds, what):
        """Wait for an answer, but never forever: one lost message must not block the arm for good."""
        gate = rclpy.task.Future()
        end = lambda ok: None if gate.done() else gate.set_result(ok)
        fut.add_done_callback(lambda _: end(True))
        t = threading.Timer(seconds, end, (False,)); t.daemon = True; t.start()
        ok = await gate; t.cancel()
        if not ok:
            raise RuntimeError(f"{what} did not answer")
        return fut.result()

    async def call(self, client, goal, outer=None, seconds=15.0):
        h = await self.within(client.send_goal_async(goal), 5.0, "MoveIt ")
        if not h.accepted:
            raise RuntimeError("MoveIt did not accept the request")
        fut = h.get_result_async()
        if outer is not None:
            threading.Thread(target=self.stop_when_cancelled, args=(outer, fut), daemon=True).start()
        try:
            return await self.within(fut, seconds, "MoveIt ")
        except RuntimeError:
            self.stop.publish(String(data="stop"))
            raise

    def stop_when_cancelled(self, outer, fut):
        """Cancelling MoveIt's execute action does not stop the arm (seen in simulation: it ran on to the goal). Its stop
        event does. Repeated until the execution has really ended, in case the first one comes before the motion starts."""
        while not fut.done():
            if outer.is_cancel_requested:
                self.stop.publish(String(data="stop"))
            time.sleep(0.05)

    async def reachable(self, arm, T, avoid):
        """Empty if the arm can be at T, otherwise the reason. Takes milliseconds, so a hopeless goal is not planned for seconds."""
        async def solve(a):
            q = GetPositionIK.Request(); k = q.ik_request
            k.group_name, k.ik_link_name, k.avoid_collisions, k.robot_state.is_diff = f"{arm}_arm", f"{arm}_palm", a, True
            k.pose_stamped.header.frame_id, k.pose_stamped.pose, k.timeout.nanosec = "world", pose_of(T), 150_000_000
            return (await self.within(self.ik.call_async(q), 3.0, "inverse kinematics")).error_code.val == MoveItErrorCodes.SUCCESS
        if await solve(avoid):
            return ""
        return "the goal pose collides" if avoid and await solve(False) else "the arm cannot reach this pose"

    async def collides(self, names, x):
        """Checks the final trajectory itself, every ~2.5 degrees of joint motion, independently of the planner."""
        s = np.concatenate([[0], np.cumsum(np.abs(np.diff(x, axis=0)).max(1))]); pick = np.unique(np.searchsorted(s, np.arange(0, s[-1] + 0.044, 0.044)).clip(0, len(x) - 1))
        for i in range(0, len(pick), 6):                        # a ROS service queues about 10 requests and drops the rest
            todo = []
            for k in pick[i:i + 6]:
                q = GetStateValidity.Request(); q.robot_state.is_diff = True
                q.robot_state.joint_state.name, q.robot_state.joint_state.position = list(names), x[k].tolist()
                todo.append(self.valid.call_async(q))
            for f in todo:
                if not (await self.within(f, 3.0, "collision check")).valid:
                    return True
        return False

    async def explain(self, arm, T, m, scale, r):
        d = str(getattr(r.error_code, "message", "")) + str(getattr(r.error_code, "source", ""))
        if "CheckStartState" in d or r.error_code.val == MoveItErrorCodes.START_STATE_IN_COLLISION:
            return "the current pose is already in collision; back out carefully with move_fast or move_straight and ignore_collisions"
        if m == "move_avoid":
            return "no path around the obstacles was found"
        free = (await self.call(self.plan, self.request(arm, T, m, scale, False))).result
        if free.error_code.val == MoveItErrorCodes.SUCCESS:
            return "this path collides on the way; did not move"
        return "on the straight line the arm cannot reach or would have to turn sharply; use move_fast" if m == "move_straight" else "no path found"

    async def run(self, gh):
        q, out = gh.request, MoveToPose.Result()
        if not self.busy.acquire(blocking=False):
            gh.abort(); out.message = "the previous motion has not finished"; return out
        try:
            if q.arm not in ("right", "left"):
                raise RuntimeError('arm must be "right" or "left"')
            if not self.plan.wait_for_server(5.0):
                raise RuntimeError("MoveIt is not running")
            if self.links is None:
                import yaml
                self.links = [f for f in yaml.safe_load(self.tf.all_frames_as_yaml()).keys()]
            o = q.target.pose.orientation
            if abs(o.x**2 + o.y**2 + o.z**2 + o.w**2 - 1) > 0.02:
                raise RuntimeError("the orientation quaternion is not normalised")
            T = T_of(q.target.pose)
            if q.target.header.frame_id not in ("", "world"):
                T = self.lookup("world", q.target.header.frame_id) @ T
            if q.tool == "flange":
                T = T @ self.lookup(f"{q.arm}_flange", f"{q.arm}_palm")
            elif q.tool not in ("", "palm"):
                raise RuntimeError('tool must be "palm" or "flange"')
            m = q.method or "move_avoid"
            vel = limits(q.max_velocity, DEFAULT_VELOCITY, HARD_VELOCITY, "max_velocity")
            acc = limits(q.max_acceleration, DEFAULT_ACCELERATION, HARD_ACCELERATION, "max_acceleration")
            # Pilz refuses a straight line on which a joint would be too fast, instead of slowing down. So the line is planned
            # slowly and sped up afterwards: 1/5 of the speed and 1/25 of the acceleration is the same motion, 5x slower.
            sv, sa = float((vel / HARD_VELOCITY).min()), float((acc / HARD_ACCELERATION).min())
            slow = min(1.0, 0.15 / sv) if m == "move_straight" else 1.0
            scale = (sv * slow, sa * slow**2)
            if m not in PLANNER:
                raise RuntimeError(f"unknown method: {m} (choose move_fast, move_straight or move_avoid)")
            check = m == "move_avoid" or not q.ignore_collisions
            gh.publish_feedback(MoveToPose.Feedback(stage="planning"))
            why = await self.reachable(q.arm, T, check)
            if why:
                gh.abort(); out.message = why; return out
            ok = lambda x: x.error_code.val == MoveItErrorCodes.SUCCESS and x.planned_trajectory.joint_trajectory.points
            r, found, t0 = None, 0, time.monotonic()
            if m == "move_avoid":       # random search: one attempt can fail although there is a way, so a failure is repeated
                while found < SEARCHES and time.monotonic() - t0 < GIVE_UP_S and not gh.is_cancel_requested:
                    x = (await self.call(self.plan, self.request(q.arm, T, m, scale, True))).result
                    if ok(x):
                        found += 1
                    if r is None or (ok(x) and (not ok(r) or length(x) < length(r))):
                        r = x
            else:
                r = (await self.call(self.plan, self.request(q.arm, T, m, scale, check))).result
                if m == "move_straight" and not ok(r):       # a line with a fast turn of one joint: even slower
                    slow /= 4; scale = (sv * slow, sa * slow**2)
                    r = (await self.call(self.plan, self.request(q.arm, T, m, scale, check))).result
            if gh.is_cancel_requested:
                gh.canceled(); out.message = "cancelled"; return out
            if not ok(r):
                gh.abort(); out.message = await self.explain(q.arm, T, m, scale, r); return out
            jt = r.planned_trajectory.joint_trajectory
            if q.max_hand_speed > 0 and q.arm not in self.fk:
                self.fk[q.arm] = HandFK(self.urdf, q.arm)
            t, x, v, c = retime([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points], [p.positions for p in jt.points],
                                vel, acc, hand=self.fk.get(q.arm), hand_speed=q.max_hand_speed, speedup=1 / slow)
            if check and await self.collides(jt.joint_names, x):
                gh.abort(); out.message = "this path collides on the way; did not move"; return out
            jt = JointTrajectory(header=jt.header, joint_names=jt.joint_names)
            for k in range(len(t)):
                p = JointTrajectoryPoint(positions=x[k].tolist(), velocities=v[k].tolist(), accelerations=c[k].tolist())
                p.time_from_start.sec, p.time_from_start.nanosec = int(t[k]), int((t[k] % 1) * 1e9); jt.points.append(p)
            r.planned_trajectory.joint_trajectory = jt
            out.trajectory, out.duration, out.planning_time = jt, float(t[-1]), time.monotonic() - t0
            if not q.plan_only and gh.is_cancel_requested:
                gh.canceled(); out.message = "cancelled"; return out
            if not q.plan_only:
                gh.publish_feedback(MoveToPose.Feedback(stage="moving"))
                x = await self.call(self.execute, ExecuteTrajectory.Goal(trajectory=r.planned_trajectory), gh, out.duration + 10)
                if gh.is_cancel_requested:
                    gh.canceled(); out.message = "cancelled"; return out
                if x.result.error_code.val != MoveItErrorCodes.SUCCESS:
                    raise RuntimeError("execution failed: " + ERR.get(x.result.error_code.val, "?"))
            out.success, out.message = True, "planned only, did not move" if q.plan_only else "arrived"
            gh.succeed()
        except Exception as ex:  # noqa: BLE001 - reported to the caller
            if gh.status in (GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING):
                gh.abort()
            out.success, out.message = False, str(ex)
        finally:
            self.busy.release()
        return out


def main():
    rclpy.init(); n = MoveToPoseNode(); ex = MultiThreadedExecutor(4); ex.add_node(n)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
