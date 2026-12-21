"""Checks arm_driver.py on simulated motors:  python test_driver.py        on a virtual CAN bus:  python test_driver.py <vcan>

The second form runs the real start-up path of i2rt against six emulated Damiao motors (same frames, register values read
from the real arm), with a read-only viewer on the same bus, and then lets one motor fall silent.
"""
import math, struct, sys, threading, time
import numpy as np
import geometry as g
from arm_driver import Driver, SimArm, STOP_S, arm_limits

m = g.build_model("right"); lim = arm_limits(m, "right")
ok = True
def say(name, good, text=""):
    global ok; ok &= bool(good); print("  ok  " if good else " FAIL ", name, text, flush=True)

def record(drv, seconds, action=None, at=0.0):
    T, Q, C, t0 = [], [], [], time.monotonic()
    while time.monotonic() - t0 < seconds:
        if action and time.monotonic() - t0 > at: action(); action = None
        q = drv.arm_q()
        if q is None: break
        T.append(time.monotonic() - t0); Q.append(q); C.append(drv.arm_cmd.copy()); time.sleep(0.004)
    return np.array(T), np.array(Q), np.array(C)

def simulated():
    d = Driver("right", sim=True, limits=lim, q0=np.radians([0, 2, 2, -5, 0, -90]))
    d.power_arm(); d.power_hand(np.zeros(20)); q0 = d.arm_q(); time.sleep(1)
    say("powering up does not move the arm", np.degrees(np.abs(d.arm_q() - q0)).max() < 1.0, f"{np.degrees(np.abs(d.arm_q() - q0)).max():.2f} deg")
    goal, hand = np.radians([20, 40, 50, 10, -15, -40]), np.full(20, 0.4)
    T = d.move(goal, hand, math.radians(30), math.radians(80), math.radians(120)); t, q, c = record(d, T + 0.8)
    tt = np.linspace(0, t[-1], int(t[-1] / 0.02)); cc = np.stack([np.interp(tt, t, c[:, j]) for j in range(6)], 1); cv = (cc[8:] - cc[:-8]) / (tt[8:] - tt[:-8])[:, None]  # over 0.16 s: the command moves in 5 ms steps
    qv = np.gradient(np.stack([np.interp(tt, t, q[:, j]) for j in range(6)], 1), tt, axis=0)
    say("arrives", np.degrees(np.abs(q[-1] - goal)).max() < 1.5, f"within {np.degrees(np.abs(q[-1] - goal)).max():.2f} deg in {T:.2f} s")
    say("speed limit kept", np.degrees(np.abs(cv).max()) < 30 * 1.02, f"{np.degrees(np.abs(cv).max()):.1f} of 30 deg/s")
    say("smooth: measured speed follows without jumps", np.degrees(np.abs(np.diff(qv, axis=0)).max()) < 6, f"largest change in 20 ms: {np.degrees(np.abs(np.diff(qv, axis=0)).max()):.1f} deg/s")
    say("hand arrives together", np.allclose(d.hand.q, hand, atol=1e-6) and not d.moving)
    d.move(q0, None, math.radians(30), math.radians(80)); t, q, c = record(d, 2.5, lambda: d.stop(), 1.0); i = np.searchsorted(t, 1.0); still = np.searchsorted(t, 1.0 + STOP_S + 0.1)
    say("stop", np.degrees(np.abs(c[-1] - c[still]).max()) < 0.01 and not d.moving and np.degrees(np.abs(q[-1] - q0).max()) > 5, f"still after {STOP_S} s, travelled {np.degrees(np.abs(c[-1] - c[i]).max()):.1f} deg more")
    say("hand keeps its pose when only the arm moves", np.allclose(d.hand.q, hand))
    now = d.arm_q(); d.arm.plant.block = (0, now[0] + math.radians(4)); tgt = d.arm_cmd.copy(); tgt[0] += math.radians(40)
    d.move(tgt, None, math.radians(30), math.radians(80)); t, q, c = record(d, 2.0)
    say("blocked joint: gives way", "blocked" in d.message and not d.moving and np.degrees(abs(c[-1][0] - q[-1][0])) < 2, d.message); d.arm.plant.block = None
    try: d.move([float("nan")] * 6); say("refuses nonsense", False)
    except ValueError: say("refuses nonsense", True)
    x = d.move(np.radians([999, -999, 999, 0, 0, 999]), None, 1.0, 3.0); say("targets are kept inside the limits", np.all(d.plan["a1"] <= lim[:, 1] + 1e-9) and np.all(d.plan["a1"] >= lim[:, 0] - 1e-9), f"joint 6 at most {math.degrees(d.plan['a1'][5]):.1f} deg")
    d.stop(); time.sleep(0.6); d.arm.plant.running = False; time.sleep(0.3); say("motor failure is noticed", d.arm_state == "fault" and d.hand_state == "holding", d.arm_fault); d.shutdown()

def com_follows_fingers():
    """The end effector's centre of mass in i2rt's gravity model follows the fingers."""
    import mujoco
    from arm_driver import ComFollower
    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
    from i2rt.utils.mujoco_utils import MuJoCoKDL
    th = g.load_theta("right", allow_sim=True); mass, inertia = g.ee_parameters("right", th)
    full = g.build_model("right", th); fd = mujoco.MjData(full)
    hj = [j for j in range(full.njnt) if full.joint(j).name[:2] == "r_"]; hl = np.array([full.jnt_range[j] for j in hj]); hadr = [full.jnt_qposadr[j] for j in hj]
    fist = np.array([0.8 * hl[i, 1] if "abd" not in full.joint(j).name else 0.0 for i, j in enumerate(hj)])
    kdl = MuJoCoKDL(combine_arm_and_gripper_xml(ArmType.YAM_ULTRA_2, GripperType.NO_GRIPPER, ee_mass=mass, ee_inertia=inertia))
    c, z, rng, worst, before = ComFollower("right", th, mass).attach(kdl.model), np.zeros(6), np.random.default_rng(0), 0.0, 0.0
    for _ in range(200):                                           # one rigid body + moved centre of mass == the hand with all its joints
        qa, qh = rng.uniform(lim[:, 0], lim[:, 1]), rng.uniform(hl[:, 0], hl[:, 1])
        fd.qpos[:] = 0; fd.qpos[:6] = qa; fd.qpos[hadr] = qh; mujoco.mj_forward(full, fd)
        c.set(np.zeros(20)); before = max(before, np.abs(kdl.compute_inverse_dynamics(qa, z, z) - fd.qfrc_bias[:6]).max())
        c.set(qh); worst = max(worst, np.abs(kdl.compute_inverse_dynamics(qa, z, z) - fd.qfrc_bias[:6]).max())
    say("gravity with a moved centre of mass = full hand model", worst < 1e-9, f"200 poses: {worst:.1e} N*m (fixed centre of mass: up to {before:.3f} N*m)")
    pose, sag = np.radians([0, 45, 45, 30, 0, 0]), {}
    for follow in (True, False):
        d = Driver("right", sim=True, limits=lim, q0=np.radians([0, 2, 2, -5, 0, -90]), follow_com=follow)
        d.power_arm(); d.power_hand(np.zeros(20)); d.arm.plant.model.dof_frictionloss[:] = 0   # no friction: it would hide 0.1 deg
        if follow:
            d.fingers = lambda: fist; time.sleep(0.1)
            say("measured finger angles are used when given", np.allclose(d.arm.com.shift, (c.moment(fist) - c.open) / mass), f"shift {np.round(d.arm.com.shift * 1000, 1)} mm"); d.fingers = None
        T = d.move(pose, np.zeros(20), math.radians(30), math.radians(80)); time.sleep(T + 1.5)
        err = lambda: np.mean([d.arm_q() - d.arm_cmd for _ in range(60) if time.sleep(0.005) is None], 0)
        e_open = err(); T = d.move(None, fist, v_hand=3.0); time.sleep(T + 1.5); sag[follow] = err() - e_open
        kp = d.arm.r._kp; d.shutdown()
    c.set(np.zeros(20)); t0 = kdl.compute_inverse_dynamics(pose, z, z).copy(); c.set(fist); expect = -(kdl.compute_inverse_dynamics(pose, z, z) - t0) / kp
    print("     fist minus open, deg   following:", np.round(np.degrees(sag[True]), 3), "\n                            fixed:    ", np.round(np.degrees(sag[False]), 3), "\n                            expected: ", np.round(np.degrees(expect), 3))
    say("fixed centre of mass: the fist sags as predicted", np.abs(sag[False] - expect)[3:].max() < 0.25 * np.abs(expect)[3:].max(), f"joints 4-6 within {np.degrees(np.abs(sag[False] - expect)[3:].max()):.3f} deg")
    say("following: the fist makes no difference", np.degrees(np.abs(sag[True])).max() < 0.03, f"largest {np.degrees(np.abs(sag[True])).max():.3f} deg")

def virtual_bus(ch):
    import can, mujoco
    import can_lock, live_view as lv
    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
    mass, inertia = g.ee_parameters("right", g.load_theta("right"))
    pm = mujoco.MjModel.from_xml_path(combine_arm_and_gripper_xml(ArmType.YAM_ULTRA_2, GripperType.NO_GRIPPER, ee_mass=mass, ee_inertia=inertia)); pm.opt.timestep = 5e-4; pm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    pm.dof_frictionloss[:6] = [.3, .3, .3, .3, .06, .06]; pd = mujoco.MjData(pm); pd.qpos[:6] = np.radians([-1.5, 1.0, 0.5, -3.3, -2.4, -91]); q0 = pd.qpos[:6].copy()
    V, TQ = [10] * 4 + [30] * 2, [28] * 4 + [10] * 2
    f = lambda x: struct.pack("<f", x); u = lambda x: struct.pack("<I", x)
    on, last, cmd, mute, run, seen = [False] * 6, [0.0] * 6, np.zeros((6, 5)), set(), [True], []
    regs = lambda i: {9: u(8000), 10: u(1), 13: u(1445998643), 14: u(925970741 if i < 4 else 925970485), 20: f(40 if i < 4 else 10), 21: f(12.5), 22: f(V[i]), 23: f(TQ[i]), 81: f(pd.qpos[i])}
    dec = lambda x, a, b, n: a + x * (b - a) / (2**n - 1)
    enc = lambda x, a, b, n: int(np.clip((x - a) * (2**n - 1) / (b - a), 0, 2**n - 1))
    def feedback(bus, i):
        p, v, t = enc(pd.qpos[i], -12.5, 12.5, 16), enc(pd.qvel[i], -V[i], V[i], 12), enc(0, -TQ[i], TQ[i], 12)
        bus.send(can.Message(arbitration_id=0x11 + i, is_extended_id=False, data=[(1 if on[i] else 0) << 4 | (i + 1), p >> 8, p & 255, v >> 4, (v & 15) << 4 | t >> 8, t & 255, 30, 30]))
    def motors():
        bus = can.Bus(channel=ch, interface="socketcan")
        while run[0]:
            r = bus.recv(0.05)
            if r is None: continue
            x = bytes(r.data); seen.append((time.monotonic(), r.arbitration_id, x))
            if r.arbitration_id == 0x7FF and len(x) == 8 and x[2] == 0x33 and 1 <= x[0] <= 6:
                i = x[0] - 1; bus.send(can.Message(arbitration_id=0x11 + i, is_extended_id=False, data=x[:4] + regs(i).get(x[3], f(0.0))))
            elif r.arbitration_id == 0x7FF: seen.append((0, "WRITE", x))
            elif 1 <= r.arbitration_id <= 6 and r.arbitration_id not in mute:
                i = r.arbitration_id - 1; last[i] = time.monotonic()
                if x[:7] == b"\xff" * 7: on[i] = x[7] == 0xFC or (on[i] and x[7] != 0xFD); feedback(bus, i); continue
                cmd[i] = dec(x[0] << 8 | x[1], -12.5, 12.5, 16), dec(x[2] << 4 | x[3] >> 4, -V[i], V[i], 12), dec((x[3] & 15) << 8 | x[4], 0, 500, 12), dec(x[5] << 4 | x[6] >> 4, 0, 5, 12), dec((x[6] & 15) << 8 | x[7], -TQ[i], TQ[i], 12); feedback(bus, i)
    def physics():
        nxt = time.monotonic()
        while run[0]:
            for i in range(6):
                if on[i] and time.monotonic() - last[i] > 0.4: on[i] = False        # the motors' own time-out
            for _ in range(4):
                pd.qfrc_applied[:6] = [(cmd[i][2] * (cmd[i][0] - pd.qpos[i]) + cmd[i][3] * (cmd[i][1] - pd.qvel[i]) + cmd[i][4]) if on[i] else -1.0 * pd.qvel[i] for i in range(6)]; mujoco.mj_step(pm, pd)
            nxt = max(nxt + 0.002, time.monotonic() - 0.02); time.sleep(max(0, nxt - time.monotonic()))
    for fn in (motors, physics): threading.Thread(target=fn, daemon=True).start()
    viewer = lv.ArmReader(ch, lim); viewer.start(); t0 = time.monotonic()
    while not (viewer.live() and viewer.sent > 50) and time.monotonic() - t0 < 4: time.sleep(0.05)
    say("viewer reads before anyone controls", viewer.live() and viewer.sent > 50)
    fd = can_lock.claim(ch); time.sleep(0.4)
    try: can_lock.claim(ch); say("a second controller is refused", False)
    except RuntimeError as e: say("a second controller is refused", True, str(e))
    n, mark = viewer.sent, len(seen)
    d = Driver("right", ch, limits=lim); d.power_arm(); start = d.arm_cmd.copy(); time.sleep(1.5)
    say("real start-up path works, arm holds still", d.arm_state == "holding" and np.degrees(np.abs(pd.qpos[:6] - start)).max() < 1.0, f"moved {np.degrees(np.abs(pd.qpos[:6] - start)).max():.2f} deg")
    say("viewer asked nothing during start-up, still shows the arm", viewer.sent == n and viewer.live() and np.degrees(np.abs(viewer.q - pd.qpos[:6])).max() < 0.5, viewer.mode)
    say("no motor setting was written", not any(i == "WRITE" for _, i, _ in seen))
    goal = np.radians([15, 30, 35, 5, -10, -60]); T = d.move(goal, None, math.radians(30), math.radians(80)); t0 = time.monotonic(); k = len(seen); t, q, c = record(d, T + 0.6)
    rate = sum(1 for _, i, _ in seen[k:] if i == 1) / (time.monotonic() - t0); say("moves over the bus", np.degrees(np.abs(pd.qpos[:6] - goal)).max() < 2, f"within {np.degrees(np.abs(pd.qpos[:6] - goal)).max():.2f} deg, {rate:.0f} commands per second and motor"); say("control rate", rate > 150)
    T = d.move(np.radians([0, 0, 0, 0, 0, -60]), None, math.radians(30), math.radians(80)); record(d, 0.8); mute.add(3); t0 = time.monotonic()
    while d.arm_state != "fault" and time.monotonic() - t0 < 3: time.sleep(0.01)
    say("a silent motor is noticed", d.arm_state == "fault", f"after {time.monotonic() - t0:.2f} s: {d.arm_fault}"); time.sleep(0.8); say("all motors let go afterwards", not any(on))
    mute.clear(); time.sleep(1.0); d.power_arm(); time.sleep(0.5); say("can be powered again after the fault", d.arm_state == "holding"); d.shutdown(); run[0] = False

if len(sys.argv) > 1: virtual_bus(sys.argv[1])
else: simulated(); com_follows_fingers()
print("ALL OK" if ok else "FAILED", flush=True)
import os; os._exit(0 if ok else 1)
