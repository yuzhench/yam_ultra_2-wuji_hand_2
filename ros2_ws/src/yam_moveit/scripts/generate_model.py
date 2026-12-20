#!/usr/bin/env python3
"""Builds urdf/yam_dual.urdf, its meshes and config/yam_dual.srdf (without the collision matrix).

  python generate_model.py [--spacing 0.60]

Run again after calibrating a hand's mount angle (~/yam_wuji/config/mount_*.json) or measuring where the arms stand.
world: midway between the arm bases on the table top, x forward, y to the left, z up.
palm frame: origin in the palm, x = towards the fingertips, z = out of the palm.
"""
import argparse, copy, math, sys
import xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
import trimesh

sys.path.insert(0, str(Path.home() / "yam_wuji"))
import geometry as g  # noqa: E402
from i2rt.robots.utils import ArmType  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--spacing", type=float, default=0.60); a = ap.parse_args()
ARM = Path(ArmType.YAM_ULTRA_2.get_xml_path()).with_suffix(".urdf"); HAND = g.HERE / "assets/hand"
VEL, ACC = [1.5, 1.5, 1.5, 2.0, 2.0, 2.0], 0
out = PKG / "meshes"; out.mkdir(exist_ok=True)


def rpy(R):
    return " ".join(f"{v:.9g}" for v in (math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2])), math.atan2(R[1, 0], R[0, 0])))


def export(src, name, faces, hull):
    """Light visual mesh and collision mesh (convex hull for the small hand parts)."""
    m = trimesh.load(src); v = m if len(m.faces) <= 4000 else m.simplify_quadric_decimation(face_count=4000)
    v.export(out / f"{name}.stl")
    c = m.convex_hull if hull else m
    c = c if len(c.faces) <= faces else c.simplify_quadric_decimation(face_count=faces)
    (c.convex_hull if hull else c).export(out / f"{name}_col.stl")


def mesh(tag, name, scale=None):
    e = E.Element("geometry"); E.SubElement(e, "mesh", filename=f"package://yam_moveit/meshes/{name}{'_col' if tag == 'collision' else ''}.stl", **({"scale": scale} if scale else {}))
    return e


robot = E.Element("robot", name="yam_dual"); E.SubElement(robot, "link", name="world")
def fixed(name, parent, child, xyz="0 0 0", r="0 0 0"):
    j = E.SubElement(robot, "joint", name=name, type="fixed"); E.SubElement(j, "origin", xyz=xyz, rpy=r); E.SubElement(j, "parent", link=parent); E.SubElement(j, "child", link=child)
def color(v, rgba):
    E.SubElement(E.SubElement(v, "material", name="c" + rgba.replace(" ", "_")), "color", rgba=rgba)

arm = E.parse(ARM).getroot()
for n in ("base", "link1", "link2", "link3", "link4", "link5"):
    export(ARM.parent / "assets" / f"{n}.stl", f"arm_{n}", 600, False)
export(g.HERE / "assets/mount/YAM_Base_v08_5mm_Posts.stl", "mount_base", 300, False); export(g.HERE / "assets/mount/Wuji_Cap_v08_M5.stl", "mount_cap", 300, False)
table = E.SubElement(robot, "link", name="table")
for t in ("visual", "collision"):
    e = E.SubElement(table, t); E.SubElement(e, "origin", xyz="0.25 0 -0.021"); E.SubElement(E.SubElement(e, "geometry"), "box", size="1.2 1.8 0.04")
    if t == "visual": color(e, "0.82 0.80 0.76 1")
fixed("world_table", "world", "table")

hands = {}
for side, y in (("right", -a.spacing / 2), ("left", a.spacing / 2)):
    fixed(f"{side}_mounting", "world", f"{side}_base", f"0 {y:.6f} 0")
    for l in arm.findall("link"):
        n = l.get("name")
        if n.startswith("tip"): continue
        new = E.SubElement(robot, "link", name=f"{side}_{'flange' if n == 'gripper' else n}")
        if n == "gripper": continue
        new.append(copy.deepcopy(l.find("inertial"))); o = l.find("visual/origin")
        for t in ("visual", "collision"):
            e = E.SubElement(new, t); e.append(copy.deepcopy(o)); e.append(mesh(t, f"arm_{n}"))
            if t == "visual": color(e, "0.90 0.91 0.92 1" if n in ("link2", "link3", "base") else "0.25 0.27 0.30 1")
    for j in arm.findall("joint"):
        if j.get("type") != "revolute": continue
        k = copy.deepcopy(j); i = int(j.get("name")[-1]); k.set("name", f"{side}_joint{i}")
        for t in ("parent", "child"): k.find(t).set("link", f"{side}_{k.find(t).get('link').replace('gripper', 'flange')}")
        k.find("limit").set("velocity", str(VEL[i - 1])); k.find("limit").set("effort", "28" if i < 5 else "10"); robot.append(k)
    try: theta = g.load_theta(side); print(side, "mount angle from calibration: %.1f deg" % math.degrees(theta))
    except (FileNotFoundError, RuntimeError): theta = 0.0; print(side, "mount angle NOT calibrated, using 0")
    m = E.SubElement(robot, "link", name=f"{side}_mount")
    for t in ("visual", "collision"):
        e = E.SubElement(m, t); E.SubElement(e, "origin", xyz=f"0 0 {-g.MOTOR_FACE_Z / 2}"); E.SubElement(E.SubElement(e, "geometry"), "cylinder", radius="0.0285", length=str(g.MOTOR_FACE_Z))
        if t == "visual": color(e, "0.15 0.15 0.17 1")
    for nm, z in (("mount_base", -0.010), ("mount_cap", 0.014)):
        e = E.SubElement(m, "visual"); E.SubElement(e, "origin", xyz=f"0 0 {z}"); e.append(mesh("visual", nm, "0.001 0.001 0.001")); color(e, "0.22 0.55 0.63 1")
    e = E.SubElement(m, "collision"); E.SubElement(e, "origin", xyz="0 0 0.0125"); E.SubElement(E.SubElement(e, "geometry"), "box", size="0.08 0.08 0.035")
    fixed(f"{side}_mount_fixed", f"{side}_flange", f"{side}_mount", f"0 0 {g.MOTOR_FACE_Z}", rpy(g.rz(theta)))
    h = E.parse(HAND / "urdf" / f"{side}.urdf").getroot(); p = side[0]; keep = set()
    for l in h.findall("link"):
        n = l.get("name"); new = E.SubElement(robot, "link", name=n); keep.add(n)
        if l.find("inertial") is not None: new.append(copy.deepcopy(l.find("inertial")))
        c = l.find("collision")
        if c is None or c.find("geometry/mesh") is None: continue
        src = HAND / "urdf" / c.find("geometry/mesh").get("filename"); export(src, n, 60, True)
        for t in ("visual", "collision"):
            e = E.SubElement(new, t); o = c.find("origin")
            if o is not None: e.append(copy.deepcopy(o))
            e.append(mesh(t, n))
            if t == "visual": color(e, "0.30 0.31 0.34 1" if n in (f"{p}_mount", f"{p}_wrist") else "0.72 0.74 0.78 1")
    hands[side] = []
    for j in h.findall("joint"):
        robot.append(copy.deepcopy(j))
        if j.get("type") == "revolute": hands[side].append(j.get("name"))
    fixed(f"{side}_hand_fixed", f"{side}_mount", f"{p}_mount", f"0 0 {g.X_PLATE_SEAT_Z}", rpy(g.R_MOUNT_HAND))
    n = g.PALM_HAND[side]; x = np.array([0, 0, -1.0]); E.SubElement(robot, "link", name=f"{side}_palm")
    fixed(f"{side}_palm_fixed", f"{p}_mount", f"{side}_palm", " ".join(f"{v:.6g}" for v in np.array([0, 0, -0.11]) + 0.02 * n), rpy(np.stack([x, np.cross(n, x), n], 1)))

READY = [0, 1.5, 1.5, 0, 0, 0]
rc = E.SubElement(robot, "ros2_control", name="mock", type="system"); E.SubElement(E.SubElement(rc, "hardware"), "plugin").text = "mock_components/GenericSystem"
arms = {s: [f"{s}_joint{i}" for i in range(1, 7)] for s in hands}
for s in hands:
    for k, jn in enumerate(arms[s] + hands[s]):
        j = E.SubElement(rc, "joint", name=jn); E.SubElement(j, "command_interface", name="position")
        si = E.SubElement(j, "state_interface", name="position"); E.SubElement(si, "param", name="initial_value").text = str(float(READY[k]) if k < 6 else 0.0); E.SubElement(j, "state_interface", name="velocity")
E.indent(robot); (PKG / "urdf/yam_dual.urdf").write_text('<?xml version="1.0"?>\n' + E.tostring(robot, "unicode"))

s = E.Element("robot", name="yam_dual")
for sd in hands:
    gr = E.SubElement(s, "group", name=f"{sd}_arm"); E.SubElement(gr, "chain", base_link=f"{sd}_base", tip_link=f"{sd}_palm")
    gr = E.SubElement(s, "group", name=f"{sd}_hand"); [E.SubElement(gr, "joint", name=n) for n in hands[sd]]
gr = E.SubElement(s, "group", name="both_arms"); [E.SubElement(gr, "group", name=f"{sd}_arm") for sd in hands]
for sd in hands:
    st = E.SubElement(s, "group_state", name="ready", group=f"{sd}_arm"); [E.SubElement(st, "joint", name=n, value=str(v)) for n, v in zip(arms[sd], READY)]
    st = E.SubElement(s, "group_state", name="open", group=f"{sd}_hand"); [E.SubElement(st, "joint", name=n, value="0") for n in hands[sd]]
E.indent(s); (PKG / "config/yam_dual.srdf").write_text('<?xml version="1.0"?>\n' + E.tostring(s, "unicode"))

import yaml
lim = {"default_velocity_scaling_factor": 0.3, "default_acceleration_scaling_factor": 0.3, "joint_limits": {}}
for sd in hands:
    for n, v, ac, jk in zip(arms[sd], VEL, [6, 6, 6, 10, 10, 10], [80, 80, 80, 120, 120, 120]):
        lim["joint_limits"][n] = dict(has_velocity_limits=True, max_velocity=float(v), has_acceleration_limits=True, max_acceleration=float(ac), has_jerk_limits=True, max_jerk=float(jk))
    for n in hands[sd]:
        lim["joint_limits"][n] = dict(has_velocity_limits=True, max_velocity=4.0, has_acceleration_limits=True, max_acceleration=40.0, has_jerk_limits=True, max_jerk=800.0)
(PKG / "config/joint_limits.yaml").write_text(yaml.safe_dump(lim, sort_keys=False))
ctl = {"controller_manager": {"ros__parameters": {"update_rate": 250, "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"}}}}
mc = {"moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager", "moveit_simple_controller_manager": {"controller_names": []}}
for sd in hands:
    for part, js in (("arm", arms[sd]), ("hand", hands[sd])):
        c = f"{sd}_{part}_controller"; ctl["controller_manager"]["ros__parameters"][c] = {"type": "joint_trajectory_controller/JointTrajectoryController"}
        ctl[c] = {"ros__parameters": {"joints": js, "command_interfaces": ["position"], "state_interfaces": ["position", "velocity"], "allow_nonzero_velocity_at_trajectory_end": False}}
        mc["moveit_simple_controller_manager"]["controller_names"].append(c); mc["moveit_simple_controller_manager"][c] = {"type": "FollowJointTrajectory", "action_ns": "follow_joint_trajectory", "default": True, "joints": js}
(PKG / "config/ros2_controllers.yaml").write_text(yaml.safe_dump(ctl, sort_keys=False)); (PKG / "config/moveit_controllers.yaml").write_text(yaml.safe_dump(mc, sort_keys=False))
print("links", len(robot.findall("link")), "moving joints", sum(j.get("type") == "revolute" for j in robot.findall("joint")), "arm bases %.2f m apart" % a.spacing)
