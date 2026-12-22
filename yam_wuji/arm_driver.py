"""One arm and one hand under power, moved smoothly. No user interface, no ROS: used by joint_control.py.

Arm: i2rt's own robot class (PD + gravity compensation, ~250 Hz). Hand: wuji-sdk. Both follow one clock, so they start and
arrive together along a straight line in joint space with zero speed and acceleration at both ends.
The centre of mass of the end effector in i2rt's gravity model follows the measured finger angles (ComFollower).

  off      motors without power
  holding  powered, keeps the last commanded pose
  moving   on the way to a target
  fault    the arm stopped answering or a motor reported an error; motors lose power by themselves after 0.4 s
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

import geometry as g

HZ = 200
STOP_S = 0.35                                                   # time to come to rest after stop()
# Commanded and measured angle further apart than this for 0.15 s = something is in the way. About 8 Nm on joints 1-3,
# 6 Nm on joint 4, 2.5 Nm on joints 5-6 with i2rt's gains.
BLOCKED = np.array([0.10, 0.10, 0.10, 0.15, 0.25, 0.25])
HAND_KP, HAND_KD, HAND_EFFORT_A = 3.0, 0.05, 1.5                # defaults of wuji_hand.py (from the official examples)


def arm_limits(model, side):
    """i2rt's joint limits; joint 6 also stays 3 degrees inside the two ends measured on the real arm."""
    lim = np.array([model.joint(f"joint{i}").range for i in range(1, 7)], float)
    try:
        import json
        ends = json.loads(g.config_path(side).read_text()).get("joint6_ends_deg")
        if ends:
            m = math.radians(3)
            lim[5] = max(lim[5, 0], math.radians(ends["ccw"]) + m), min(lim[5, 1], math.radians(ends["cw"]) - m)
    except FileNotFoundError:
        pass
    return lim


def gravity_model(robot):
    """The MuJoCo model i2rt evaluates for gravity compensation every control cycle. Not part of i2rt's API (v1.4.9)."""
    m = getattr(getattr(robot, "kdl", None), "model", None)
    if m is None:
        raise RuntimeError("i2rt's gravity model (robot.kdl.model) was not found, so the centre of mass cannot follow the fingers; add --fixed-com to turn following off")
    return m


class ComFollower:
    """Moves the end effector's centre of mass in MuJoCo models (one rigid body named `gripper`) with the fingers.

    com = base + (moment(q) - moment(open)) / mass. base is what the model was built with (hand open), so it can come
    from measurement later while the shift still comes from the hand model. MuJoCo reads body_ipos on every evaluation.
    Make it before the motors start (building the hand model takes ~0.1 s), attach the models afterwards (instant).
    """

    def __init__(self, side, theta, mass):
        self.moment = g.FingerMoment(side, theta)
        self.open, self.mass, self.rows, self.shift = self.moment(np.zeros(20)), float(mass), [], np.zeros(3)

    def attach(self, m):
        b = m.body("gripper").id
        if abs(m.body_mass[b] - self.mass) > 1e-6:
            raise RuntimeError(f"the end effector in the gravity model weighs {m.body_mass[b]:.4f} kg, not the {self.mass:.4f} kg it was given: wrong body")
        self.rows.append((m.body_ipos[b], m.body_ipos[b].copy()))   # a view into the model, and its starting value
        return self

    def set(self, q_hand):
        self.shift = (self.moment(q_hand) - self.open) / self.mass
        for row, base in self.rows:
            row[:] = base + self.shift


class RealArm:
    def __init__(self, channel, side, follow=True):
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType
        theta = g.load_theta(side)
        mass, inertia = g.ee_parameters(side, theta)
        com = ComFollower(side, theta, mass) if follow else None
        self.r = get_yam_robot(channel=channel, arm_type=ArmType.YAM_ULTRA_2, gripper_type=GripperType.NO_GRIPPER,
                               zero_gravity_mode=False, ee_mass=mass, ee_inertia=inertia)   # holds the pose it starts in
        try:
            self.com = com.attach(gravity_model(self.r)) if follow else None
        except BaseException:
            self.r.close()
            raise


class SimArm:
    """The same i2rt robot class on i2rt's simulated motors, with friction from i2rt's arm config.

    The plant's centre of mass always follows the fingers (that is the physics); the controller's only with follow.
    """

    def __init__(self, side, q0, follow=True):
        from i2rt.robots.motor_chain_robot import MotorChainRobot
        from i2rt.robots.sim_motor_chain import SimMotorChain
        from i2rt.robots.utils import ArmType, GripperType, _load_arm_config, combine_arm_and_gripper_xml

        class Plant(SimMotorChain):
            def __init__(self, xml, motors, friction):
                super().__init__(xml, motors, control_dt=0.001, timestep=5e-4, initial_qpos=q0)
                self.model.dof_frictionloss[:6] = friction
                self.cmd, self.block = [np.zeros(6)] * 5, None
                threading.Thread(target=self._run, daemon=True).start()

            def set_commands(self, torques, pos=None, vel=None, kp=None, kd=None, get_state=True):
                self.cmd = [np.array(x, float) if x is not None else np.zeros(6) for x in (torques, pos, vel, kp, kd)]
                return self.read_states(torques) if get_state else None

            def _run(self):
                nxt = time.monotonic()
                while self.running:
                    for _ in range(4):
                        super().set_commands(*self.cmd, get_state=False)
                        if self.block:                           # test only: an obstacle that holds one joint
                            j, at = self.block
                            if self.data.qpos[j] > at:
                                self.data.qpos[j], self.data.qvel[j] = at, 0.0
                    nxt = max(nxt + 0.004, time.monotonic() - 0.02)
                    time.sleep(max(0.0, nxt - time.monotonic()))

        hw = _load_arm_config(ArmType.YAM_ULTRA_2)
        theta = g.load_theta(side, allow_sim=True)
        mass, inertia = g.ee_parameters(side, theta)
        xml = combine_arm_and_gripper_xml(ArmType.YAM_ULTRA_2, GripperType.NO_GRIPPER, ee_mass=mass, ee_inertia=inertia)
        self.com = ComFollower(side, theta, mass)
        self.plant = Plant(xml, [tuple(x) for x in hw.motor_list], hw.coulomb_friction)
        self.r = MotorChainRobot(self.plant, xml_path=xml, gravity_comp_factor=np.ones(6), kp=hw.kp.copy(), kd=hw.kd.copy(),
                                 grav_comp_kd=hw.grav_comp_kd.copy(), zero_gravity_mode=False, arm_type=ArmType.YAM_ULTRA_2)
        self.com.attach(self.plant.model)
        if follow:
            self.com.attach(gravity_model(self.r))


class RealHand:
    def __init__(self, hand):
        """hand: an open wuji-sdk connection (live_view.HandReader.hand)."""
        import wuji_hand as hc
        self.hc, self.hand = hc, hand
        hc.check_ready(self.hand)
        self.start = np.array(hc.read_pose(self.hand))
        hc.enable_and_wait(self.hand, HAND_KP, HAND_KD, HAND_EFFORT_A)
        self.watch, self.pub = hc.FaultWatch(self.hand), self.hand.joint_command().publish()

    def send(self, q):
        self.hc.send(self.pub, q)

    def faults(self):
        return ", ".join(f"{self.hc.JOINT_NAMES[self.hc.nid_to_index(n)]}: {self.hc.describe(c).get('name', c)}" for n, c in self.watch.poll())

    def close(self):
        for f in (self.watch.close, self.pub.close, self.hand.disable):
            try:
                f()
            except Exception as e:  # noqa: BLE001 - keep going, disabling matters most
                print("hand shutdown:", e, flush=True)


class SimHand:
    def __init__(self, q0):
        self.start = self.q = np.array(q0, float)

    def send(self, q):
        self.q = np.array(q, float)

    def faults(self):
        return ""

    def close(self):
        pass


class Driver(threading.Thread):
    """arm_state / hand_state: off, holding, moving, fault. message: why something stopped, in words for the user."""

    def __init__(self, side="right", channel=None, sim=False, limits=None, q0=None, fingers=None, follow_com=True):
        """fingers: callable giving the 20 measured finger angles (rad), or None while unknown; without it the commanded
        angles are used. follow_com: move the end effector's centre of mass in the gravity model with the fingers."""
        super().__init__(daemon=True, name="driver")
        self.side, self.channel, self.sim, self.limits, self.q0 = side, channel or f"can_{side}", sim, np.asarray(limits, float), q0
        self.fingers, self.follow_com = fingers, follow_com
        self.lock = threading.RLock()
        self.arm = self.hand = None
        self.arm_cmd, self.hand_cmd, self.plan = None, None, None
        self.arm_fault = self.hand_fault = self.message = ""
        self.over = self.ticks = 0
        self.last_error = None
        self.quit = False
        self.start()

    # ---- power
    def power_arm(self):
        if self.arm:
            return
        arm = SimArm(self.side, self.q0, self.follow_com) if self.sim else RealArm(self.channel, self.side, self.follow_com)
        with self.lock:
            self.arm_fault, self.over = "", 0
            self.arm_cmd, self.arm = np.array(arm.r.get_joint_pos(), float)[:6], arm

    def power_hand(self, source):
        """source: an open hand connection, or the 20 start angles in simulation."""
        if self.hand:
            return
        hand = SimHand(source) if self.sim else RealHand(source)
        with self.lock:
            self.hand_fault, self.hand_cmd, self.hand = "", hand.start.copy(), hand

    def release_arm(self):
        with self.lock:
            arm, self.arm, self.plan = self.arm, None, None
        if arm:
            arm.r.close()

    def release_hand(self):
        with self.lock:
            hand, self.hand, self.plan = self.hand, None, None
        if hand:
            hand.close()

    # ---- state
    @property
    def arm_state(self):
        return "fault" if self.arm_fault else "off" if not self.arm else "moving" if self.moving else "holding"

    @property
    def hand_state(self):
        return "fault" if self.hand_fault else "off" if not self.hand else "moving" if self.moving else "holding"

    @property
    def moving(self):
        return self.plan is not None

    def arm_q(self):
        a = self.arm
        return None if a is None else np.array(a.r.get_joint_pos(), float)[:6]

    # ---- motion
    @staticmethod
    def duration(d_arm, d_hand, v, a, v_hand):
        """Seconds for a minimum-jerk move: peak speed 1.875 d/T, peak acceleration 5.774 d/T^2."""
        d, h = np.abs(d_arm).max(initial=0), np.abs(d_hand).max(initial=0)
        return max(0.5, 1.875 * d / v, math.sqrt(5.774 * d / a), 1.875 * h / v_hand)

    def move(self, q_arm=None, q_hand=None, v=0.3, a=1.0, v_hand=1.0):
        """Start moving (returns the duration). Parts without power, or given as None, stay where they are."""
        with self.lock:
            if self.plan:
                raise RuntimeError("the previous move has not finished")
            if not self.arm and not self.hand:
                raise RuntimeError("not powered yet")
            a0 = self.arm_cmd if self.arm else np.zeros(6)
            h0 = self.hand_cmd if self.hand else np.zeros(20)
            a1 = np.clip(q_arm, self.limits[:, 0], self.limits[:, 1]) if self.arm and q_arm is not None else a0
            h1 = np.asarray(q_hand, float) if self.hand and q_hand is not None else h0
            if not (np.isfinite(a1).all() and np.isfinite(h1).all()):
                raise ValueError("the target is not a valid number")
            T = self.duration(a1 - a0, h1 - h0, v, a, v_hand)
            self.message, self.over = "", 0
            self.plan = dict(a0=a0.copy(), a1=a1, h0=h0.copy(), h1=h1, T=T, t=0.0, stop=None)
            return T

    def stop(self, why="Stopped."):
        with self.lock:
            if self.plan and self.plan["stop"] is None:
                self.plan["stop"], self.message = 0.0, why

    def _fail_arm(self, why):
        arm, self.arm, self.plan = self.arm, None, None
        self.arm_fault = why
        print("ARM FAULT:", why, flush=True)

        def close():
            try:
                arm.r.close()
            except Exception as e:  # noqa: BLE001
                print("arm shutdown:", e, flush=True)
        threading.Thread(target=close, daemon=True).start()

    def _step(self, dt):
        p, vel = self.plan, np.zeros(6)
        if p:
            rate = 1.0
            if p["stop"] is not None:                             # slow the clock down to zero instead of cutting it
                p["stop"] += dt
                rate = max(0.0, 0.5 + 0.5 * math.cos(math.pi * min(1.0, p["stop"] / STOP_S)))
            p["t"] = min(p["T"], p["t"] + dt * rate)
            x = p["t"] / p["T"]
            s, ds = x**3 * (10 - 15 * x + 6 * x * x), 30 * x * x * (1 - x) ** 2 / p["T"] * rate
            self.arm_cmd, self.hand_cmd = p["a0"] + s * (p["a1"] - p["a0"]), p["h0"] + s * (p["h1"] - p["h0"])
            vel = ds * (p["a1"] - p["a0"])
        if self.arm:
            r = self.arm.r
            if not (r._server_thread.is_alive() and r.motor_chain.running):
                self._fail_arm("a motor reported an error or stopped answering; the arm no longer holds itself")
            else:
                if self.arm.com:
                    qh = self.fingers() if self.fingers else (self.hand_cmd if self.hand else None)
                    if qh is not None:
                        self.arm.com.set(qh)
                if p:
                    r.command_joint_pos(self.arm_cmd.copy())
                q = np.array(r.get_joint_pos(), float)[:6]
                # the official controller trails a moving target by kd/kp * speed; that part is normal
                err = self.arm_cmd.clip(*r._joint_limits.T) - q - r._kd / r._kp * vel
                self.over = self.over + 1 if (np.abs(err) > BLOCKED).any() else 0
                if self.over > 0.15 * HZ:
                    j = int(np.argmax(np.abs(err) / BLOCKED)) + 1
                    self.arm_cmd, self.plan, self.over = q, None, 0   # give way: hold where it is now
                    r.command_joint_pos(q.copy())
                    self.message = f"Joint {j} is blocked ({math.degrees(abs(err[j - 1])):.0f}° off); stopped where it is."
                    print(self.message, flush=True)
        if self.hand:
            self.hand.send(self.hand_cmd)                            # keeps sending while holding
            if self.ticks % 10 == 0:
                f = self.hand.faults()
                if f:
                    hand, self.hand, self.plan, self.hand_fault = self.hand, None, None, f
                    threading.Thread(target=hand.close, daemon=True).start()
        if p and self.plan is p and (p["t"] >= p["T"] or (p["stop"] or 0) >= STOP_S):
            self.plan = None

    def run(self):
        last = time.monotonic()
        nxt = last
        while not self.quit:
            now = time.monotonic()
            dt, last = min(now - last, 0.02), now                    # after a hiccup the motion waits, it never jumps
            self.ticks += 1
            try:
                with self.lock:
                    self._step(dt)
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    self.plan = None
                    self.message = f"Control error: {e}"
                print("driver:", repr(e), flush=True)
            nxt = max(nxt + 1 / HZ, time.monotonic() - 0.01)
            time.sleep(max(0.0, nxt - time.monotonic()))

    def shutdown(self):
        self.stop()
        time.sleep(STOP_S + 0.05 if self.moving else 0)
        self.release_hand()
        self.release_arm()
        self.quit = True
