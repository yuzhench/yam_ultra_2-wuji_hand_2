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
ap.add_argument("--channel", default=None, help="default: can_right or can_left from the side (fixed names by adapter serial, see udev/)")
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
a.channel = a.channel or f"can_{SIDE}"
IN_HAND = io.in_hand(a.role)
GATE = {"BOARD": "corners seen", "PNP": "single-frame pose", "CAM": "image still", "TRK": "arm still", "NEW": "different from earlier poses"}
WARN = {"The rotations": "⚠ Almost all rotations are about the same axis: **the result cannot be trusted**. Add poses tilted in other directions.",
        "The board stayed": "⚠ The board is always in the same part of the image. Also put it near the edges and corners, near and far.",
        "The data fit": "⚠ The square size implied by the data does not match the setting. Measure the board with calipers and change print_scale.",
        "Samples that": "⚠ Some samples have clearly larger errors: "}


def result_md(r, saved):
    if r.get("kind") == "verify":
        return (f"**Verified {r['n_views']} poses**\n\nSpread of the board position: median {r['board_spread_mm']['median']:.1f} mm, max {r['board_spread_mm']['max']:.1f} mm; "
                f"angle max {r['board_spread_deg']['max']:.2f}°\n\nIf the camera has not moved this should be a few millimetres.")
    p, sq, tc = np.array(r["pos_m"]) * 1000, r["square_length_m"], r["tracker_correction"]
    out = [f"**Result from {r['n_samples']} samples**" + (" ✅ saved" if saved else " (not saved yet)"), "",
           "| Item | Value |", "|---|---|",
           f"| {'Camera in the joint 6 frame' if IN_HAND else 'Camera in the arm base frame'} | {p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f} mm |",
           f"| Reprojection error | median {r['reproj_px']['median']:.2f} px, max {r['reproj_px']['max']:.2f} px |",
           f"| Correction to the arm reading | median {tc['mm_median']:.2f} mm / {tc['deg_median']:.2f}° |",
           f"| Rotation axis coverage (needs ≥ 0.30) | {r['axis_coverage'][0]:.2f} |",
           f"| Square size: set / from data | {sq['configured'] * 1000:.2f} / {sq['free_fit'] * 1000:.2f} mm |"]
    if r.get("leave_one_out"):
        out.append(f"| Largest change when leaving out one sample | {r['leave_one_out']['trans_mm_max']:.2f} mm / {r['leave_one_out']['rot_deg_max']:.2f}° |")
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

    sv.gui.add_markdown(f"### Hand-eye calibration · {a.role}{'' if a.real else ' · simulation'}")
    sv.gui.add_markdown(("Camera on the wrist, **board lying still on the table**. " if IN_HAND else "Camera fixed, **board fixed on the end of the arm**. ") +
                        "Pause at each new pose; a sample is recorded automatically when all five checks turn green. Tilt about 30° **forwards, backwards, left and right**, near and far." + (f"\n\n⚠ {cam.note}" if cam.note else ""))
    picture = sv.gui.add_image(np.zeros((270, 480, 3), np.uint8), format="jpeg")
    gates = sv.gui.add_markdown("")
    if a.real:
        held = sv.gui.add_checkbox("I am holding the arm", False)
        b_arm = sv.gui.add_button("Arm to zero gravity (powers the motors)", color="orange")
        b_off = sv.gui.add_button("Disconnect the arm (hold it first)", disabled=True)
    b_start = sv.gui.add_button("Start calibration", color="green")
    b_take = sv.gui.add_button("Record one manually")
    b_drop = sv.gui.add_button("Delete the last one")
    b_solve = sv.gui.add_button("Solve now")
    b_save = sv.gui.add_button("Save result", disabled=True)
    b_ver = sv.gui.add_button("Verify the saved result")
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
        msg["t"] = f"✅ Saved to `config/{f.name}`"
    b_save.on_click(guard(save))

    if a.real:
        def connect():
            if not held.value:
                raise RuntimeError("Hold the arm first and tick the box above")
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
                gates.content = (f"**Recorded {run['n']} / {run['target']}**" + (" · computing…" if run["solving"] else "") + "\n\n" +
                                 "\n".join(f"- {'🟢' if k['ok'] else '🔴'} {GATE[k['name']]}:{k['text']}" for k in run["gates"] if k["name"] in GATE))
            else:
                gates.content = "Arm reading: " + ("OK" if reader.live() else f"**none** ({reader.mode})")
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
