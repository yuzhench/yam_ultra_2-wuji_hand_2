"""Hand-eye calibration with a ChArUco board, in the browser.

  python handeye_app.py --role wrist_right                    simulation
  python handeye_app.py --role wrist_right --real             camera on the right wrist, board flat on the table
  python handeye_app.py --role fixed_1 --real --serial <SN>   camera on a stand, board fixed to the arm's end

Open http://localhost:8093. Result: config/handeye_<role>.json, read it with geometry.load_extrinsic(role).
"""
from __future__ import annotations

import argparse
import json
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("--role", choices=["wrist_right", "wrist_left", "fixed_1", "fixed_2"], default="wrist_right")
ap.add_argument("--real", action="store_true")
ap.add_argument("--serial", help="RealSense serial number, needed when several cameras are connected")
ap.add_argument("--channel", default="can0")
ap.add_argument("--side", choices=["right", "left"], default=None, help="which arm moves (default: from the role, else right)")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8093)
a = ap.parse_args()
if not a.real:
    os.environ["HANDEYE_SIM"] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import viser  # noqa: E402

import geometry as g  # noqa: E402
import handeye_io as io  # noqa: E402
from handeye import solver as H  # noqa: E402
from handeye.camcal import CamCal  # noqa: E402
from handeye.config import CFG  # noqa: E402
from calibrate_app import RealArm, Scene  # noqa: E402
from live_view import ArmReader  # noqa: E402

SIDE = a.side or ("left" if a.role.endswith("left") else "right")
IN_HAND = io.in_hand(a.role)
GATE = {"BOARD": "看到的角点", "PNP": "单帧位姿", "CAM": "画面静止", "TRK": "手臂静止", "NEW": "和之前的姿势不同"}
WARN = {"The rotations": "⚠ 转动几乎都绕同一个轴,**结果不可信**。请增加朝别的方向倾斜的姿势。",
        "The board stayed": "⚠ 板子总在画面同一处,请让它也出现在边缘和角落,远近都拍一些。",
        "The data fit": "⚠ 数据推出的格子边长和设置不一致,请用卡尺量板子,改 print_scale。",
        "Samples that": "⚠ 个别样本误差明显偏大:"}


def result_md(r, saved):
    if r.get("kind") == "verify":
        return (f"**验证 {r['n_views']} 个姿势**\n\n板子位置的离散度:中位 {r['board_spread_mm']['median']:.1f} mm,最大 {r['board_spread_mm']['max']:.1f} mm;"
                f"角度最大 {r['board_spread_deg']['max']:.2f}°\n\n相机没松动时应该只有几毫米。")
    p, sq, tc = np.array(r["pos_m"]) * 1000, r["square_length_m"], r["tracker_correction"]
    out = [f"**{r['n_samples']} 个样本的结果**" + (" ✅ 已保存" if saved else "(还没保存)"), "",
           "| 项目 | 数值 |", "|---|---|",
           f"| {'相机在第 6 关节坐标系' if IN_HAND else '相机在手臂底座坐标系'} | {p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f} mm |",
           f"| 重投影误差 | 中位 {r['reproj_px']['median']:.2f} px,最大 {r['reproj_px']['max']:.2f} px |",
           f"| 手臂读数修正量 | 中位 {tc['mm_median']:.2f} mm / {tc['deg_median']:.2f}° |",
           f"| 转轴覆盖(要 ≥ 0.30) | {r['axis_coverage'][0]:.2f} |",
           f"| 格子边长:设置 / 数据推出 | {sq['configured'] * 1000:.2f} / {sq['free_fit'] * 1000:.2f} mm |"]
    if r.get("leave_one_out"):
        out.append(f"| 去掉任一样本,结果最多变化 | {r['leave_one_out']['trans_mm_max']:.2f} mm / {r['leave_one_out']['rot_deg_max']:.2f}° |")
    for w in r["warnings"]:
        zh = next((v for k, v in WARN.items() if w.startswith(k)), w)
        out += ["", zh + (w.split("rest:")[-1].split("—")[0] if w.startswith("Samples") else "")]
    return "\n".join(out)


def main():
    cfg = CFG.get("camcal")
    if a.real:
        reader = ArmReader(a.channel, io.ArmFK().lim)
        cam = io.RealSenseColor(a.serial)
        cam.start()
    else:
        reader = cam = io.SimRig(a.role, cfg["board"])
    reader.start()
    station = io.ArmStation(a.role, CFG.get("station")["trackers"][a.role], reader)
    station.start()
    cal, arm = CamCal(io.Cams(a.role, cam), lambda: station), {"r": None}

    sv = viser.ViserServer(host=a.host, port=a.port, verbose=False)
    sv.scene.set_up_direction("+z")
    sv.scene.add_grid("/grid", width=2, height=2, cell_size=0.1)
    sv.initial_camera.position, sv.initial_camera.look_at = (1.2, -1.0, 0.8), (0.3, 0.0, 0.2)
    sv.gui.configure_theme(control_width="large")
    try:
        theta = g.load_theta(SIDE)
    except (FileNotFoundError, RuntimeError):
        theta = 0.0
    sc = Scene(sv, g.build_model(SIDE, theta), "/arm")

    sv.gui.add_markdown(f"### 手眼标定 · {a.role}{'' if a.real else ' · 仿真'}")
    sv.gui.add_markdown(("相机装在手腕上,**板子平放在桌上不动**。" if IN_HAND else "相机固定不动,**板子固定在手臂末端**。") +
                        "每换一个姿势就停一下,五项都变绿会自动记录。朝**前后左右**都倾斜 30° 左右,远近都拍。" + (f"\n\n⚠ {cam.note}" if cam.note else ""))
    picture = sv.gui.add_image(np.zeros((270, 480, 3), np.uint8), format="jpeg")
    gates = sv.gui.add_markdown("")
    if a.real:
        held = sv.gui.add_checkbox("我已扶住手臂", False)
        b_arm = sv.gui.add_button("手臂进入零重力(电机会通电)", color="orange")
        b_off = sv.gui.add_button("断开手臂(先扶住)", disabled=True)
    b_start = sv.gui.add_button("开始标定", color="green")
    b_take = sv.gui.add_button("手动记录一张")
    b_drop = sv.gui.add_button("删掉上一张")
    b_solve = sv.gui.add_button("现在就求解")
    b_save = sv.gui.add_button("保存结果", disabled=True)
    b_ver = sv.gui.add_button("验证已保存的结果")
    note, result = sv.gui.add_markdown(""), sv.gui.add_markdown("")
    msg = {"t": ""}

    def guard(fn):
        def run(_e):
            msg["t"] = ""
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - shown to the user
                msg["t"] = f"⚠ {e}"
        return run

    b_start.on_click(guard(lambda: cal.start(a.role)))
    b_ver.on_click(guard(lambda: cal.start(a.role, "verify")))
    b_take.on_click(guard(cal.capture))
    b_drop.on_click(guard(cal.drop_last))
    b_solve.on_click(guard(cal.solve))

    def save():
        r = cal.result or cal.last
        cal.apply()
        g.CONFIG_DIR.mkdir(exist_ok=True)
        f = g.CONFIG_DIR / f"handeye_{a.role}.json"
        if f.exists():
            f.rename(f.with_name(f"{f.stem}.{time.strftime('%Y%m%d_%H%M%S')}.bak.json"))
        f.write_text(json.dumps({"role": a.role, "meaning": "T_flange_cam" if IN_HAND else "T_base_cam", "T": r["T_tracker_cam"],
                                 "source": "real" if a.real else "sim", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "arm": SIDE,
                                 "camera_serial": r["camera_serial"], "n_samples": r["n_samples"], "degenerate": r["degenerate"],
                                 "reproj_px_median": r["reproj_px"]["median"], "axis_coverage": r["axis_coverage"],
                                 "print_scale": cfg["board"]["print_scale"], "data": r["dir"]}, indent=2, ensure_ascii=False))
        msg["t"] = f"✅ 已保存到 `config/{f.name}`"
    b_save.on_click(guard(save))

    if a.real:
        def connect():
            if not held.value:
                raise RuntimeError("请先扶住手臂,并勾选上面的选项")
            reader.ask = False                         # leave the bus to the control program
            time.sleep(0.2)
            b_arm.disabled = True
            try:
                arm["r"] = RealArm(a.channel, SIDE)
                b_off.disabled = False
            except Exception:
                reader.ask, b_arm.disabled = True, False
                raise

        def disconnect():
            r, arm["r"] = arm["r"], None
            if r:
                r.close()
            reader.ask, b_arm.disabled, b_off.disabled, held.value = True, False, True, False
        b_arm.on_click(guard(connect))
        b_off.on_click(guard(disconnect))

    sq = H.square_m(cfg["board"])
    tex = cv2.cvtColor(H.make_board(cfg["board"]).generateImage((480, 480)), cv2.COLOR_GRAY2RGB)
    board = sv.scene.add_image("/board", tex, 6 * sq, 6 * sq, visible=False)
    i = cam.intrinsics["color"]
    frustum = sv.scene.add_camera_frustum("/camera", fov=2 * np.arctan(i["height"] / 2 / i["fy"]), aspect=i["width"] / i["height"],
                                          scale=0.08, color=(40, 120, 220), visible=False)
    shown = last = None
    print(f"open http://localhost:{a.port}  ({'REAL' if a.real else 'simulation'}, {a.role})", flush=True)
    try:
        while True:
            time.sleep(0.12)
            q = np.array(reader.q)
            sc.update(q)
            s = cal.status()
            run, res = s["run"], (s["run"] or {}).get("result") or s["last"]
            jpg = cal.jpeg() if run else None
            if jpg is not None and jpg is not last:
                last = jpg
                picture.image = cv2.resize(cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), 1), cv2.COLOR_BGR2RGB), (480, 270))
            elif not run and cam.latest()[0] is not None:
                picture.image = cv2.resize(cv2.cvtColor(cam.latest()[0], cv2.COLOR_BGR2RGB), (480, 270))
            if run:
                gates.content = (f"**已记录 {run['n']} / {run['target']}**" + (" · 正在计算……" if run["solving"] else "") + "\n\n" +
                                 "\n".join(f"- {'🟢' if k['ok'] else '🔴'} {GATE[k['name']]}:{k['text']}" for k in run["gates"] if k["name"] in GATE))
            else:
                gates.content = "手臂读数:" + ("正常" if reader.live() else f"**没有**({reader.mode})")
            note.content = msg["t"]
            b_save.disabled = not (res and res.get("kind") == "solve") or bool(res.get("applied"))
            key = (id(res), bool(res and res.get("applied")))
            if res and key != shown:
                shown, result.content = key, result_md(res, res.get("applied"))
            if res and res.get("kind") == "solve":
                F = station.fk(q)
                Tc = (F if IN_HAND else np.eye(4)) @ np.array(res["T_tracker_cam"])
                Tb = (np.eye(4) if IN_HAND else F) @ np.array(res["T_world_board"]) @ H.make_T(np.diag([1.0, -1.0, -1.0]), [3 * sq, 3 * sq, 0])  # printed side towards the viewer
                for node, T in ((frustum, Tc), (board, Tb)):
                    node.position, node.wxyz, node.visible = T[:3, 3], g.quat(T[:3, :3]), True
    except KeyboardInterrupt:
        pass
    finally:
        cal.stop()
        if arm["r"]:
            arm["r"].close()


if __name__ == "__main__":
    main()
