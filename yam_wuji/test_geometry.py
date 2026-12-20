"""Offline checks: python test_geometry.py"""
import math
import mujoco
import numpy as np
import geometry as g

rng = np.random.default_rng(0)
for side in ("right", "left"):
    worst = 0
    for _ in range(40):
        true = rng.uniform(-math.pi, math.pi)
        m = g.build_model(side, true) if _ == 0 else m
        g.set_theta(m, true)
        d = mujoco.MjData(m)
        arm = [m.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        # random arm pose, then turn joint 6 so that the REAL palm (from the hand's own URDF frame) points up
        while True:
            d.qpos[arm] = rng.uniform(m.jnt_range[:6, 0], m.jnt_range[:6, 1])
            mujoco.mj_forward(m, d)
            if abs(d.body("gripper").xmat.reshape(3, 3)[2, 2]) < 0.5:
                break
        q6 = np.linspace(-math.pi, math.pi, 721)
        up = []
        for a in q6:
            d.qpos[arm[5]] = a
            mujoco.mj_kinematics(m, d)
            up.append((d.body(f"{side[0]}_mount").xmat.reshape(3, 3) @ g.PALM_HAND[side])[2])
        d.qpos[arm[5]] = q6[int(np.argmax(up))]
        mujoco.mj_kinematics(m, d)
        s = g.solve_theta(d.body("gripper").xmat.reshape(3, 3), side)
        worst = max(worst, abs(g.wrap(s["theta"] - true)))
    # model pose of the hand root must equal T_flange_hand
    T = g.T_flange_hand(true); F = d.body("gripper"); H = d.body(f"{side[0]}_mount")
    R = F.xmat.reshape(3, 3)
    assert np.allclose(R.T @ (H.xpos - F.xpos), T[:3, 3], atol=1e-6) and np.allclose(R.T @ H.xmat.reshape(3, 3), T[:3, :3], atol=1e-6)
    mass, inertia = g.ee_parameters(side)
    print(f"{side}: worst angle error {math.degrees(worst):.2f} deg (joint-6 search step 0.5 deg); "
          f"end effector {mass:.3f} kg, centre {np.round(inertia[:3]*1000,1)} mm from joint 6")
    assert math.degrees(worst) < 0.3
    hand_kg = float(sum(m.body_mass[b] for b in range(m.nbody) if m.body(b).name.startswith(f"{side[0]}_")))
    assert abs(mass - (sum(g.masses().values()) + hand_kg)) < 1e-3, "a part is missing from the end-effector mass"
try:
    g.solve_theta(np.eye(3), "right"); raise SystemExit("vertical hand was not refused")
except ValueError as e:
    print("refuses vertical hand:", e)
print("ALL OK")
