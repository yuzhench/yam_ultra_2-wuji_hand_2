"""Move an arm to a 6-D pose from Python.

    from yam_moveit.arm import Arm
    arm = Arm("right")
    T = arm.pose()                        # 4x4 pose of the palm in the world frame
    T[2, 3] += 0.05
    arm.move_fast(T)                      # shortest time, curved path
    arm.move_straight(T)                  # straight line
    arm.move_avoid(T)                     # around obstacles
    arm.stop()

Optional for every move, the default is used if left out:
    max_velocity      rad/s    one number for all joints or six numbers      default 1.0   hard limit 1.5 (joints 1-3), 2.0 (4-6)
    max_acceleration  rad/s^2  one number for all joints or six numbers      default 3.0   hard limit 6 (joints 1-3), 10 (4-6)
    max_hand_speed    m/s      extra limit on the speed of the palm          default none

Every move returns a result with .success, .message, .planning_time, .duration and .trajectory. wait=False returns at once.
World frame: midway between the arm bases on the table top, x forward, y left, z up. Palm frame: x to the fingertips, z out of the palm.
"""
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, TransformListener
from yam_interfaces.action import MoveToPose


class Arm:
    def __init__(self, side):
        if side not in ("right", "left"):
            raise ValueError('side is "right" or "left"')
        self.side, self.handle = side, None
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(f"{side}_arm_client", use_global_arguments=False)
        self.tf = Buffer(); self._l = TransformListener(self.tf, self.node)
        self.client = ActionClient(self.node, MoveToPose, "move_to_pose")
        self.ex = MultiThreadedExecutor(2); self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()
        if not self.client.wait_for_server(10.0):
            raise RuntimeError("/move_to_pose not found; start the system first: ros2 launch yam_moveit demo.launch.py")

    def pose(self, tool="palm"):
        t = self.tf.lookup_transform("world", f"{self.side}_{tool}", rclpy.time.Time(), rclpy.duration.Duration(seconds=2.0)).transform
        T = np.eye(4); T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        return T

    def move_fast(self, T, **kw):
        """Shortest time. All joints start and stop together, the hand draws a curve. Refuses if something is in the way."""
        return self._move("move_fast", T, **kw)

    def move_straight(self, T, **kw):
        """The hand moves on a straight line. Refuses if something is in the way."""
        return self._move("move_straight", T, **kw)

    def move_avoid(self, T, **kw):
        """Finds a way around both arms, both hands, the table and added objects."""
        return self._move("move_avoid", T, **kw)

    def stop(self):
        if self.handle is not None:
            self.handle.cancel_goal_async()

    def _move(self, method, T, max_velocity=None, max_acceleration=None, max_hand_speed=0.0, tool="palm", frame="world", ignore_collisions=False, plan_only=False, wait=True):
        num = lambda v: [] if v is None else [float(x) for x in np.atleast_1d(v)]
        T = np.asarray(T, float)
        if T.shape != (4, 4):
            raise ValueError("T is a 4x4 matrix")
        p = PoseStamped(); p.header.frame_id = frame; q = Rotation.from_matrix(T[:3, :3]).as_quat()
        p.pose.position.x, p.pose.position.y, p.pose.position.z = map(float, T[:3, 3])
        p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w = map(float, q)
        goal = MoveToPose.Goal(arm=self.side, target=p, tool=tool, method=method, max_velocity=num(max_velocity), max_acceleration=num(max_acceleration), max_hand_speed=float(max_hand_speed), ignore_collisions=ignore_collisions, plan_only=plan_only)
        done, box = threading.Event(), {}

        def finished(f):
            box["r"] = f.result().result; self.handle = None; done.set()

        def accepted(f):
            self.handle = f.result(); self.handle.get_result_async().add_done_callback(finished)
        self.client.send_goal_async(goal).add_done_callback(accepted)
        if not wait:
            return None
        try:
            done.wait()
        except KeyboardInterrupt:
            self.stop(); done.wait(3.0); raise
        return box["r"]

    def close(self):
        self.ex.shutdown(); self.node.destroy_node()
