"""Geometry of YAM Ultra 2 + printed mount v0.8 + Wuji Hand 2.2, and the palm-up calibration.

Frames (metres; every transform below was measured on the CAD / model files, 2026-12-19):

  flange  i2rt's `gripper` body: origin on joint 6, +Z = approach (joint 6 axis).
  mount   construct_v08.py's frame: z=0 is the front face of the gripper motor's black housing.
          In the linear_4310 gripper mesh that face is a 57 mm disc, coaxial with joint 6, at flange z = 45.0 mm.
  hand    Wuji URDF root (r_mount / l_mount): z=0 is the back of the metal X plate (mount z = 24.8 mm),
          fingers along -Z, palm normal +Y (right hand) / -Y (left hand).

The one unknown is theta, the rotation of the mount about joint 6: it depends on which holes were used.
Palm-up calibration: with the palm facing straight up, R_world_flange(q) * Rz(theta) * palm = up, so
theta follows from the joint reading alone. It is only observable when the hand is roughly horizontal.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "config"
MOTOR_FACE_Z = 0.045       # flange -> mount
X_PLATE_SEAT_Z = 0.0248    # mount -> hand root
R_MOUNT_HAND = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)  # hand x,y,z = mount +Y,+X,-Z
PALM_HAND = {"right": np.array([0.0, 1.0, 0.0]), "left": np.array([0.0, -1.0, 0.0])}

# Estimates, NOT weighed. Replace with scale readings (config/masses.json overrides them).
MASSES_KG = {"gripper_motor": 0.300, "mount_base": 0.066, "mount_cap": 0.096, "screws": 0.050}
MIN_OBSERVABLE = math.cos(math.radians(60))  # refuse when the hand axis is >60 deg off horizontal


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def masses():
    f = CONFIG_DIR / "masses.json"
    return {**MASSES_KG, **(json.loads(f.read_text()) if f.exists() else {})}


def palm_in_mount(side):
    return R_MOUNT_HAND @ PALM_HAND[side]


def T_flange_hand(theta):
    """4x4 pose of the hand URDF root in the arm's flange frame."""
    T = np.eye(4)
    T[:3, :3] = rz(theta) @ R_MOUNT_HAND
    T[:3, 3] = [0, 0, MOTOR_FACE_Z + X_PLATE_SEAT_Z]
    return T


# ------------------------------------------------------------ calibration ----
def solve_theta(R_world_flange, side, up=(0.0, 0.0, 1.0)):
    """One palm-up sample -> dict(theta, tilt_deg, error_gain). Raises if theta is not observable."""
    u = np.asarray(R_world_flange).T @ (np.asarray(up, float) / np.linalg.norm(up))
    horiz = math.hypot(u[0], u[1])
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, u[2]))))
    if horiz < MIN_OBSERVABLE:
        raise ValueError(f"hand axis is {abs(tilt):.0f} deg off horizontal; bring the hand closer to level first")
    p = palm_in_mount(side)
    return {"theta": wrap(math.atan2(u[1], u[0]) - math.atan2(p[1], p[0])), "tilt_deg": tilt, "error_gain": 1 / horiz}


def combine(thetas):
    """Circular mean and the largest deviation from it, in radians."""
    t = np.asarray(thetas, float)
    m = math.atan2(np.sin(t).mean(), np.cos(t).mean())
    return m, float(max(abs(wrap(x - m)) for x in t))


def config_path(side):
    return CONFIG_DIR / f"mount_{side}.json"


def save(side, theta, spread, samples, source, joint6_ends=None):
    CONFIG_DIR.mkdir(exist_ok=True)
    f = config_path(side)
    if f.exists():  # keep every earlier calibration
        f.rename(f.with_name(f"mount_{side}.{time.strftime('%Y%m%d_%H%M%S')}.bak.json"))
    f.write_text(json.dumps({
        "side": side, "theta_rad": theta, "theta_deg": math.degrees(theta), "spread_deg": math.degrees(spread),
        "source": source, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "T_flange_hand": T_flange_hand(theta).tolist(),
        "joint6_ends_deg": joint6_ends, "samples": samples}, indent=2, ensure_ascii=False))
    return f


def load_theta(side, allow_sim=False):
    """Calibrated mount angle (rad). A result recorded in simulation is refused unless allow_sim."""
    c = json.loads(config_path(side).read_text())
    if c["source"] != "real" and not allow_sim:
        raise RuntimeError(f"{config_path(side)} was recorded in {c['source']} mode, not on the real arm")
    return c["theta_rad"]


def load_extrinsic(role, allow_sim=False):
    """Camera pose from handeye_app.py: T_flange_cam for wrist_* roles, T_base_cam for fixed_* roles (4x4, colour optical frame)."""
    c = json.loads((CONFIG_DIR / f"handeye_{role}.json").read_text())
    if c["source"] != "real" and not allow_sim:
        raise RuntimeError(f"the {role} result was recorded in simulation, not on the real setup")
    return np.array(c["T"])


# ------------------------------------------------------------------ model ----
def build_model(side="right", theta=0.0):
    """MuJoCo model of arm + gripper motor + mount + hand with the mount at `theta`."""
    from i2rt.robots.utils import ArmType

    ms = masses()
    arm_xml = Path(ArmType.YAM_ULTRA_2.get_xml_path())
    spec = mujoco.MjSpec.from_file(str(arm_xml))
    spec.option.impratio, spec.option.integrator = 10, mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # as the hand model
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.meshdir = ""
    for m in spec.meshes:
        m.file = str(arm_xml.parent / "assets" / Path(m.file).name)
    for name, file in (("mount_base", "YAM_Base_v08_5mm_Posts.stl"), ("mount_cap", "Wuji_Cap_v08_M5.stl")):
        spec.add_mesh(name=name, file=str(HERE / "assets/mount" / file), scale=[0.001] * 3)

    flange = spec.body("gripper")
    vis = dict(contype=0, conaffinity=0, group=1)
    # Own body: the flange body has an explicit (placeholder) inertial, so a geom mass on it would be ignored.
    motor = flange.add_body(name="gripper_motor")
    motor.add_geom(name="gripper_motor", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0285, MOTOR_FACE_Z / 2, 0],
                    pos=[0, 0, MOTOR_FACE_Z / 2], rgba=[.15, .15, .17, 1], mass=ms["gripper_motor"], **vis)
    mount = flange.add_body(name="hand_mount", pos=[0, 0, MOTOR_FACE_Z], quat=quat(rz(theta)))
    # STLs are exported with their lowest point at z=0: base -10 mm, cap +14 mm in the mount frame.
    mount.add_geom(name="mount_base", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="mount_base", pos=[0, 0, -0.010],
                   rgba=[.21, .48, .62, 1], mass=ms["mount_base"], **vis)
    mount.add_geom(name="mount_cap", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="mount_cap", pos=[0, 0, 0.014],
                   rgba=[.22, .65, .65, 1], mass=ms["mount_cap"], **vis)
    mount.add_geom(name="screws", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.002, 0, 0], pos=[0, 0, 0.015],
                   rgba=[0, 0, 0, 0], mass=ms["screws"], **vis)

    hand = mujoco.MjSpec.from_file(str(HERE / f"assets/hand/mjcf/{side}.xml"))
    hand.meshdir = ""
    for m in hand.meshes:
        m.file = str(HERE / f"assets/hand/meshes/{side}" / Path(m.file).name)
    frame = mount.add_frame(pos=[0, 0, X_PLATE_SEAT_Z], quat=quat(R_MOUNT_HAND))
    frame.attach_body(hand.body(f"{side[0]}_mount"), "", "")
    return spec.compile()


def set_theta(model, theta):
    model.body("hand_mount").quat[:] = quat(rz(theta))


def ee_parameters(side="right", theta=0.0):
    """(ee_mass, ee_inertia) for get_yam_robot(gripper_type=NO_GRIPPER): everything beyond joint 6, hand open.

    ee_mass alone is not enough: the SDK would then put that mass at joint 6 instead of at its real centre.
    """
    m = build_model(side, theta)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    f = m.body("gripper").id
    R, o = d.xmat[f].reshape(3, 3), d.xpos[f]
    ids = [b for b in range(m.nbody) if b == f or _has_ancestor(m, b, f)]
    total = float(m.body_mass[ids].sum())
    com = sum(m.body_mass[b] * d.xipos[b] for b in ids) / total
    I = np.zeros((3, 3))
    for b in ids:
        Rb, r = d.ximat[b].reshape(3, 3), d.xipos[b] - com
        I += Rb @ np.diag(m.body_inertia[b]) @ Rb.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    w, V = np.linalg.eigh(R.T @ I @ R)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    return total, np.concatenate([R.T @ (com - o), quat(V), w])


class FingerMoment:
    """sum(m * p) of everything beyond joint 6, in the flange frame, for the 20 finger angles (SDK order).

    The arm's gravity model holds the end effector as one rigid body. When the fingers bend, its centre of mass moves by
    (moment(q) - moment(open)) / mass; for gravity this is exact (all that matters is total mass and centre of mass).
    """

    def __init__(self, side="right", theta=0.0):
        self.m = build_model(side, theta)
        self.d = mujoco.MjData(self.m)
        self.f = self.m.body("gripper").id
        self.ids = [b for b in range(self.m.nbody) if b == self.f or _has_ancestor(self.m, b, self.f)]
        self.mass = self.m.body_mass[self.ids].copy()
        self.adr = [self.m.jnt_qposadr[j] for j in range(self.m.njnt) if self.m.joint(j).name[:2] in ("r_", "l_")]
        assert len(self.adr) == 20, len(self.adr)

    def __call__(self, q_hand):
        d = self.d
        d.qpos[:] = 0
        d.qpos[self.adr] = q_hand
        mujoco.mj_kinematics(self.m, d)
        R, o = d.xmat[self.f].reshape(3, 3), d.xpos[self.f]
        return R.T @ (self.mass @ d.xipos[self.ids] - self.mass.sum() * o)


def _has_ancestor(m, b, a):
    while b:
        b = m.body_parentid[b]
        if b == a:
            return True
    return False
