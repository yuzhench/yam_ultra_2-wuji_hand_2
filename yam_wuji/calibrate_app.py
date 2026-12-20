"""Palm-up calibration of the mount angle between YAM joint 6 and the Wuji hand, in the browser.

  python calibrate_app.py                              simulation, no hardware (default)
  python calibrate_app.py --real --channel can0        real arm, angles are only read: the motors stay without power,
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
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()

    server = viser.ViserServer(host=a.host, port=a.port, verbose=False)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=1.6, height=1.6, cell_size=0.1)
    server.initial_camera.position, server.initial_camera.look_at = (0.75, -0.55, 0.5), (0.2, 0.0, 0.15)

    try:
        theta0, note = g.load_theta(a.side, allow_sim=not a.real), "已载入上次的校准"
    except (FileNotFoundError, RuntimeError):
        theta0, note = 0.0, "还没校准"
    st = {"theta": theta0, "samples": [], "ends": {}, "arm": None, "q": np.zeros(6)}
    model = Scene(server, g.build_model(a.side, theta0), "/model")
    lo, hi = model.m.jnt_range[:6, 0], model.m.jnt_range[:6, 1]
    root = f"{a.side[0]}_mount"
    ghost = None
    if not a.real:
        true0 = math.radians(-60)
        ghost = Scene(server, g.build_model(a.side, true0), "/true", rgba=(1.0, 0.55, 0.1, 0.45),
                      only=lambda n: n.startswith(f"{a.side[0]}_"))

    server.gui.add_markdown(f"### 手腕安装角校准({'右手' if a.side == 'right' else '左手'},{'真实手臂' if a.real else '仿真'})")
    status = server.gui.add_markdown("")
    if a.real and not a.powered:
        from live_view import ArmReader
        st["arm"] = ArmReader(a.channel, np.stack([lo, hi], 1))
        st["arm"].start()
        server.gui.add_markdown("**电机不通电,只读角度。** 手臂放在收起的姿势,手大致水平。用手慢慢转手腕,方向都是**从手臂后面往手指方向看**:\n\n"
                                "1. 顺时针转到底,停住,点 ①\n2. 往回转,第一次掌心朝正上方时停住,点 ②\n"
                                "3. 继续逆时针转到底,停住,点 ③\n4. 保存")
        b_cw = server.gui.add_button("① 记录:顺时针到底", color="orange")
    elif a.real:
        server.gui.add_markdown("**连接后电机会通电**,进入零重力模式。请先扶住手臂,手离电源开关近一点。")
        held = server.gui.add_checkbox("我已扶住手臂", False)
        b_conn = server.gui.add_button("连接手臂(零重力)", color="orange")
        b_disc = server.gui.add_button("断开(电机不再出力,先扶住)", disabled=True)
    else:
        server.gui.add_markdown("橙色半透明是**真实的手**(角度由下面第一个滑块假定),实色是**模型**。"
                                "转动关节,让橙色手的掌心(橙色短线)朝上,再点确定,两只手应该重合。")
        s_true = server.gui.add_slider("假定的真实安装角(°)", -180, 180, 1, -60)
        with server.gui.add_folder("关节角(°)"):
            sl = [server.gui.add_slider(f"关节 {i + 1}", math.ceil(math.degrees(lo[i])), math.floor(math.degrees(hi[i])),
                                        0.5, 0.0) for i in range(6)]
    ref = server.gui.add_dropdown("参考姿势", ("掌心朝上", "掌心朝下"), hint="第 6 关节转不到掌心朝上时,用掌心朝下,结果一样")
    pre = "② " if a.real and not a.powered else ""
    b_ok = server.gui.add_button(f"{pre}确定:掌心已朝上", color="green")
    b_ccw = server.gui.add_button("③ 记录:逆时针到底", color="orange") if pre else None

    @ref.on_update
    def _(_e):
        b_ok.label = f"{pre}确定:{ref.value[:2]}已{ref.value[2:]}"

    b_clear = server.gui.add_button("清空重来")
    b_save = server.gui.add_button("保存校准", disabled=True)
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
            msg = (f"**安装角 {math.degrees(mean):.1f}°**,{n} 次之间最大偏差 {math.degrees(spread):.1f}°\n\n"
                   f"| 次数 | 安装角 | 手偏离水平 |\n|---|---|---|\n{rows}\n\n" + (msg or (
                       "可以保存;想更准就转开再转回来,多记几次掌心朝上。" if pre and n < 3 else "建议换个姿势再做 2 次,看结果是否一致。" if n < 3 else
                       "偏差超过 5°,掌心可能没放平,建议清空重做。" if math.degrees(spread) > 5 else "结果一致,可以保存。")))
        b_save.disabled = n == 0
        result.content = ends_text() + msg

    def ends_text():
        e = st["ends"]
        if not e:
            return ""
        out = "**关节 6 实测范围**:" + (f"逆时针 {e['ccw']:.1f}°" if "ccw" in e else "逆时针还没记录") + "," + (
            f"顺时针 {e['cw']:.1f}°" if "cw" in e else "顺时针还没记录")
        if len(e) == 2:
            mid, span = (e["cw"] + e["ccw"]) / 2, e["cw"] - e["ccw"]
            out += f"(共 {span:.0f}°,中点 {mid:+.1f}°;官方 -120~120°,共 240°,中点 0°)\n\n"
            out += ("⚠ 顺时针的角度应该比逆时针大,两端是不是记反了?" if span <= 0 else
                    "⚠ 掌心朝上的角度不在两端之间,请检查。" if any(not e["ccw"] <= math.degrees(s["q_rad"][5]) <= e["cw"] for s in st["samples"]) else
                    "两端对称,电机零点看起来没问题。" if abs(mid) <= 5 else
                    "⚠ 两端不对称:可能是线或安装座挡住了一边,也可能是电机零点偏了。")
        return out + "\n\n"

    def still_q(tol_deg=0.5):
        """Joint angles averaged over 0.4 s, or None (and a message) if there is nothing to record."""
        if a.real and st["arm"] is None:
            result.content = "先连接手臂。"
            return None
        if a.real and not a.powered and not st["arm"].live():
            result.content = f"⚠ 读不到手臂角度:{st['arm'].mode}"
            return None
        qs = np.array([read() for _ in range(40) if time.sleep(0.01) is None])
        if np.degrees(np.ptp(qs, axis=0)).max() > tol_deg:
            show_result("⚠ 手臂还在动,没有记录。等它停稳再点。")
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
            s = g.solve_theta(d.body("gripper").xmat.reshape(3, 3), a.side, up=(0, 0, 1 if ref.value == "掌心朝上" else -1))
        except ValueError:
            show_result("⚠ 手离水平太远,这个姿势算不准,没有记录。请把手放得更平。")
            return
        st["samples"].append({**s, "reference": ref.value, "q_rad": q.tolist()})
        show_result()

    @b_clear.on_click
    def _(_e):
        st["samples"].clear()
        st["ends"].clear()
        show_result("已清空。")

    @b_save.on_click
    def _(_e):
        f = g.save(a.side, st["theta"], st["spread"], st["samples"], "real" if a.real else "sim", st["ends"] or None)
        show_result(f"✅ 已保存到 `{f}`" + ("" if a.real else "(仿真结果,控制真实手臂时不会被采用)"))

    if a.real and a.powered:
        @b_conn.on_click
        def _(_e):
            if not held.value:
                result.content = "请先扶住手臂,并勾选上面的选项。"
                return
            b_conn.disabled = True
            result.content = "正在连接……"
            try:
                st["arm"] = RealArm(a.channel, a.side)
                b_disc.disabled, result.content = False, "已连接。用手把手臂推到掌心朝上的姿势。"
            except Exception as e:  # noqa: BLE001 - shown to the user
                b_conn.disabled, result.content = False, f"连接失败:`{e}`"

        @b_disc.on_click
        def _(_e):
            arm, st["arm"] = st["arm"], None
            b_disc.disabled = True
            if arm:
                arm.close()
            b_conn.disabled, held.value, result.content = False, False, "已断开。"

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
            lim = (f" · 关节 6:**{math.degrees(st['q'][5]):.0f}°**(极限 {math.degrees(lo[5]):.0f}~{math.degrees(hi[5]):.0f}°)"
                   f" · 手偏离水平 **{tilt:+.0f}°**" + ("\n\n⚠ **已经超过官方极限 10° 以上,先别再转,小心扯到手的线**"
                   if abs(math.degrees(st["q"][5])) > 130 else "")) if a.real else ""
            status.content = ("⚠ 读不到手臂角度,检查 24V 电源和 USB-CAN" if not live else f"{note if not st['samples'] else '校准中'} · 模型里掌心与正上方相差 "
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
