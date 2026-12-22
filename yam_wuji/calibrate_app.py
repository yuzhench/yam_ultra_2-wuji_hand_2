"""Palm-up calibration of the mount angle between YAM joint 6 and the Wuji hand, in the browser.

  python calibrate_app.py                              simulation, no hardware (default)
  python calibrate_app.py --real --channel can_right   real arm, angles are only read: the motors stay without power,
                                                       turn the wrist by hand
  python calibrate_app.py --real --powered             real arm in zero gravity; powered once the button is pressed

Open http://localhost:8090 (from another computer: ssh -L 8090:localhost:8090 <user>@<nuc>).
"""
from __future__ import annotations

import argparse
import math
import os
import time

import mujoco
import numpy as np
import trimesh
import viser

import can_lock
import geometry as g


class Scene:
    """Draws one MuJoCo model in viser and moves it."""

    def __init__(self, server, model, root, only=None, rgba=None):
        self.m, self.d, self.nodes = model, mujoco.MjData(model), {}
        self.fingers = [model.jnt_qposadr[j] for j in range(model.njnt) if model.joint(j).name[:2] in ("r_", "l_")]
        for b in range(model.nbody):
            name = model.body(b).name
            if only and not only(name):
                continue
            geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == b and model.geom_group[i] in (0, 1)
                     and model.geom_rgba[i][3] > 0.01]
            if not geoms:
                continue
            self.nodes[b] = server.scene.add_frame(f"{root}/{name}", show_axes=False)
            for i in geoms:
                if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                    k = model.geom_dataid[i]
                    v = model.mesh_vert[model.mesh_vertadr[k]:][: model.mesh_vertnum[k]]
                    f = model.mesh_face[model.mesh_faceadr[k]:][: model.mesh_facenum[k]]
                elif model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    c = trimesh.creation.cylinder(model.geom_size[i][0], 2 * model.geom_size[i][1])
                    v, f = c.vertices, c.faces
                else:
                    continue
                mat = model.geom_matid[i]
                col = np.array(rgba if rgba is not None else (model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]))
                if rgba is None and col[:3].max() < 0.12:
                    col = np.array([0.22, 0.22, 0.25, col[3]])  # pure black hides the shape
                server.scene.add_mesh_simple(
                    f"{root}/{name}/g{i}", np.asarray(v, np.float32), np.asarray(f, np.uint32),
                    color=tuple(int(255 * x) for x in col[:3]), opacity=None if col[3] > 0.99 else float(col[3]),
                    flat_shading=True, position=model.geom_pos[i], wxyz=model.geom_quat[i])

    def update(self, q_arm, q_hand=None):
        for i, v in enumerate(q_arm):
            self.d.joint(f"joint{i + 1}").qpos[0] = v
        if q_hand is not None:  # 20 values in SDK order: thumb, index, middle, ring, pinky, each S1..S4
            self.d.qpos[self.fingers] = q_hand
        mujoco.mj_kinematics(self.m, self.d)
        for b, n in self.nodes.items():
            n.position, n.wxyz = self.d.xpos[b], self.d.xquat[b]


class RealArm:
    def __init__(self, channel, side):
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType

        self.lock = can_lock.claim(channel)
        mass, inertia = g.ee_parameters(side)
        self.r = get_yam_robot(channel=channel, arm_type=ArmType.YAM_ULTRA_2, gripper_type=GripperType.NO_GRIPPER,
                               zero_gravity_mode=True, ee_mass=mass, ee_inertia=inertia)

    def q(self):
        return np.asarray(self.r.get_joint_pos(), float)[:6]

    def close(self):
        self.r.close()
        os.close(self.lock)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["right", "left"], default="right")
    ap.add_argument("--real", action="store_true", help="use the real arm instead of the simulation")
    ap.add_argument("--powered", action="store_true", help="with --real: zero-gravity mode, the motors carry the arm")
    ap.add_argument("--channel", default=None, help="default: can_right or can_left from the side (fixed names by adapter serial, see udev/)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    a.channel = a.channel or f"can_{a.side}"

    server = viser.ViserServer(host=a.host, port=a.port, verbose=False)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=1.6, height=1.6, cell_size=0.1)
    server.initial_camera.position, server.initial_camera.look_at = (0.75, -0.55, 0.5), (0.2, 0.0, 0.15)

    try:
        theta0, note = g.load_theta(a.side, allow_sim=not a.real), "Loaded the last calibration"
    except (FileNotFoundError, RuntimeError):
        theta0, note = 0.0, "Not calibrated yet"
    st = {"theta": theta0, "samples": [], "ends": {}, "arm": None, "q": np.zeros(6)}
    model = Scene(server, g.build_model(a.side, theta0), "/model")
    lo, hi = model.m.jnt_range[:6, 0], model.m.jnt_range[:6, 1]
    root = f"{a.side[0]}_mount"
    ghost = None
    if not a.real:
        true0 = math.radians(-60)
        ghost = Scene(server, g.build_model(a.side, true0), "/true", rgba=(1.0, 0.55, 0.1, 0.45),
                      only=lambda n: n.startswith(f"{a.side[0]}_"))

    server.gui.add_markdown(f"### Wrist mount angle calibration ({'right hand' if a.side == 'right' else 'left hand'}, {'real arm' if a.real else 'simulation'})")
    status = server.gui.add_markdown("")
    if a.real and not a.powered:
        from live_view import ArmReader
        st["arm"] = ArmReader(a.channel, np.stack([lo, hi], 1))
        st["arm"].start()
        server.gui.add_markdown("**Motors unpowered, angles are only read.** Put the arm in the folded pose with the hand roughly level. Turn the wrist slowly by hand; directions are as **seen from behind the arm towards the fingers**:\n\n"
                                "1. Turn clockwise to the end, hold still, press ①\n2. Turn back; the first time the palm faces straight up, hold still and press ②\n"
                                "3. Keep turning counter-clockwise to the end, hold still, press ③\n4. Save")
        b_cw = server.gui.add_button("① Record: clockwise end", color="orange")
    elif a.real:
        server.gui.add_markdown("**Connecting powers the motors** in zero-gravity mode. Hold the arm first and keep a hand near the power switch.")
        held = server.gui.add_checkbox("I am holding the arm", False)
        b_conn = server.gui.add_button("Connect the arm (zero gravity)", color="orange")
        b_disc = server.gui.add_button("Disconnect (the motors stop holding: hold the arm first)", disabled=True)
    else:
        server.gui.add_markdown("Translucent orange is the **real hand** (its angle is assumed by the first slider below); solid is the **model**. "
                                "Turn the joints until the orange hand's palm (short orange line) faces up, then press Confirm: the two hands should coincide.")
        s_true = server.gui.add_slider("Assumed real mount angle (°)", -180, 180, 1, -60)
        with server.gui.add_folder("Joint angles (°)"):
            sl = [server.gui.add_slider(f"Joint {i + 1}", math.ceil(math.degrees(lo[i])), math.floor(math.degrees(hi[i])),
                                        0.5, 0.0) for i in range(6)]
    ref = server.gui.add_dropdown("Reference pose", ("Palm up", "Palm down"), hint="If joint 6 cannot turn the palm up, use palm down: the result is the same")
    pre = "② " if a.real and not a.powered else ""
    b_ok = server.gui.add_button(f"{pre}Confirm: palm is up", color="green")
    b_ccw = server.gui.add_button("③ Record: counter-clockwise end", color="orange") if pre else None

    @ref.on_update
    def _(_e):
        b_ok.label = f"{pre}Confirm: palm is {ref.value.split()[-1]}"

    b_clear = server.gui.add_button("Clear and start over")
    b_save = server.gui.add_button("Save calibration", disabled=True)
    result = server.gui.add_markdown("")
    arrow_kw = dict(line_width=6)

    def palm_arrow(name, sc, color):
        H = sc.d.body(root)
        R = H.xmat.reshape(3, 3)
        p = H.xpos + R @ np.array([0, 0, -0.11])
        tip = p + 0.12 * (R @ g.PALM_HAND[a.side])
        server.scene.add_line_segments(name, points=np.array([[p, tip]], np.float32), colors=color, **arrow_kw)

    def show_result(msg=""):
        n = len(st["samples"])
        if n:
            mean, spread = g.combine([s["theta"] for s in st["samples"]])
            st["theta"], st["spread"] = mean, spread
            g.set_theta(model.m, mean)
            rows = "\n".join(f"| {i + 1} | {math.degrees(s['theta']):.1f}° | {s['tilt_deg']:+.0f}° |" for i, s in enumerate(st["samples"]))
            msg = (f"**Mount angle {math.degrees(mean):.1f}°**, largest deviation over {n} samples {math.degrees(spread):.1f}°\n\n"
                   f"| Sample | Mount angle | Hand tilt from level |\n|---|---|---|\n{rows}\n\n" + (msg or (
                       "You can save. For more accuracy, turn away and back and record palm up a few more times." if pre and n < 3 else "Do it 2 more times from other poses to see whether the results agree." if n < 3 else
                       "Deviation above 5°: the palm may not have been level. Clear and redo." if math.degrees(spread) > 5 else "The results agree; you can save.")))
        b_save.disabled = n == 0
        result.content = ends_text() + msg

    def ends_text():
        e = st["ends"]
        if not e:
            return ""
        out = "**Measured joint 6 range**: " + (f"counter-clockwise {e['ccw']:.1f}°" if "ccw" in e else "counter-clockwise not recorded yet") + ", " + (
            f"clockwise {e['cw']:.1f}°" if "cw" in e else "clockwise not recorded yet")
        if len(e) == 2:
            mid, span = (e["cw"] + e["ccw"]) / 2, e["cw"] - e["ccw"]
            out += f" ({span:.0f}° in total, midpoint {mid:+.1f}°; official -120 to 120°, 240° in total, midpoint 0°)\n\n"
            out += ("⚠ The clockwise angle should be larger than the counter-clockwise one. Were the ends swapped?" if span <= 0 else
                    "⚠ The palm-up angle is not between the two ends. Please check." if any(not e["ccw"] <= math.degrees(s["q_rad"][5]) <= e["cw"] for s in st["samples"]) else
                    "The ends are symmetric; the motor zero looks fine." if abs(mid) <= 5 else
                    "⚠ The ends are not symmetric: a cable or the mount may block one side, or the motor zero may be off.")
        return out + "\n\n"

    def still_q(tol_deg=0.5):
        """Joint angles averaged over 0.4 s, or None (and a message) if there is nothing to record."""
        if a.real and st["arm"] is None:
            result.content = "Connect the arm first."
            return None
        if a.real and not a.powered and not st["arm"].live():
            result.content = f"⚠ Cannot read the arm angles: {st['arm'].mode}"
            return None
        qs = np.array([read() for _ in range(40) if time.sleep(0.01) is None])
        if np.degrees(np.ptp(qs, axis=0)).max() > tol_deg:
            show_result("⚠ The arm is still moving; nothing recorded. Wait until it is still, then press again.")
            return None
        return qs.mean(0)

    def record_end(which):
        q = still_q(1.5)                       # held against the end by hand, so a little movement is fine
        if q is not None:
            st["ends"][which] = math.degrees(q[5])
            show_result()

    if b_ccw:
        b_cw.on_click(lambda _e: record_end("cw"))
        b_ccw.on_click(lambda _e: record_end("ccw"))

    @b_ok.on_click
    def _(_e):
        q = still_q()
        if q is None:
            return
        d = mujoco.MjData(model.m)
        for i, v in enumerate(q):
            d.joint(f"joint{i + 1}").qpos[0] = v
        mujoco.mj_kinematics(model.m, d)
        try:
            s = g.solve_theta(d.body("gripper").xmat.reshape(3, 3), a.side, up=(0, 0, 1 if ref.value == "Palm up" else -1))
        except ValueError:
            show_result("⚠ The hand is too far from level to compute this pose accurately; nothing recorded. Hold the hand more level.")
            return
        st["samples"].append({**s, "reference": ref.value, "q_rad": q.tolist()})
        show_result()

    @b_clear.on_click
    def _(_e):
        st["samples"].clear()
        st["ends"].clear()
        show_result("Cleared.")

    @b_save.on_click
    def _(_e):
        f = g.save(a.side, st["theta"], st["spread"], st["samples"], "real" if a.real else "sim", st["ends"] or None)
        show_result(f"✅ Saved to `{f}`" + ("" if a.real else " (simulation result: it is not used to control the real arm)"))

    if a.real and a.powered:
        @b_conn.on_click
        def _(_e):
            if not held.value:
                result.content = "Hold the arm first and tick the box above."
                return
            b_conn.disabled = True
            result.content = "Connecting…"
            try:
                st["arm"] = RealArm(a.channel, a.side)
                b_disc.disabled, result.content = False, "Connected. Push the arm by hand into a palm-up pose."
            except Exception as e:  # noqa: BLE001 - shown to the user
                b_conn.disabled, result.content = False, f"Connection failed: `{e}`"

        @b_disc.on_click
        def _(_e):
            arm, st["arm"] = st["arm"], None
            b_disc.disabled = True
            if arm:
                arm.close()
            b_conn.disabled, held.value, result.content = False, False, "Disconnected."

    def read():
        if a.real and not a.powered:
            return st["arm"].q.copy()
        if a.real:
            return st["arm"].q() if st["arm"] else st["q"]
        return np.radians([s.value for s in sl])

    print(f"open http://localhost:{a.port}  ({'REAL ARM on ' + a.channel if a.real else 'simulation'})", flush=True)
    drawn = None
    try:
        while True:
            time.sleep(0.05)
            st["q"] = read()
            live = not a.real or a.powered or st["arm"].live()
            key = (live, *np.round(st["q"], 3 if a.real else 4), round(st["theta"], 5), 0 if a.real else s_true.value, len(st["samples"]))
            if key == drawn:  # nothing moved: leave the browser and the CPU alone
                continue
            drawn = key
            model.update(st["q"])
            palm_arrow("/palm_model", model, (40, 160, 90))
            up_z = (model.d.body(root).xmat.reshape(3, 3) @ g.PALM_HAND[a.side])[2]
            if ghost:
                g.set_theta(ghost.m, math.radians(s_true.value))
                ghost.update(st["q"])
                palm_arrow("/palm_true", ghost, (240, 130, 20))
            tilt = math.degrees(math.asin(max(-1, min(1, model.d.body("gripper").xmat.reshape(3, 3)[2, 2]))))
            lim = (f" · joint 6: **{math.degrees(st['q'][5]):.0f}°** (limits {math.degrees(lo[5]):.0f} to {math.degrees(hi[5]):.0f}°)"
                   f" · hand tilt from level **{tilt:+.0f}°**" + ("\n\n⚠ **More than 10° beyond the official limit: stop turning, mind the hand's cables**"
                   if abs(math.degrees(st["q"][5])) > 130 else "")) if a.real else ""
            status.content = ("⚠ Cannot read the arm angles: check the 24 V supply and the USB-CAN adapter" if not live else f"{note if not st['samples'] else 'Calibrating'} · in the model the palm is off straight up by "
                              f"**{math.degrees(math.acos(max(-1, min(1, up_z)))):.0f}°**" + lim)
    except KeyboardInterrupt:
        pass
    finally:
        if a.real and not a.powered:
            st["arm"].stop = True
        elif st["arm"]:
            st["arm"].close()


if __name__ == "__main__":
    main()
