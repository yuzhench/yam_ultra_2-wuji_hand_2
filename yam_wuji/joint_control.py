"""Move every joint of one arm and its hand from the browser: set a target, look at it, press the button, then it moves.

  ~/yam_wuji/joint_control.sh               real arm on can0 + right hand; nothing has power until the buttons are pressed
  ~/yam_wuji/joint_control.sh --sim         simulated motors

Open http://localhost:8092. Grey/coloured = where the robot really is, orange = the target.
The way to the target is checked for collisions by MoveIt (arm, hand, table), which must be running (~/yam_ws/restart_demo.sh).
"""
from __future__ import annotations

import argparse
import math
import signal
import threading
import time

import numpy as np
import viser

import can_lock
import geometry as g
from arm_driver import Driver, arm_limits
from calibrate_app import Scene
from live_view import FINGERS, ArmReader, HandReader

FOLDED = math.radians(12)                       # joints 2 and 3 below this: the arm rests on itself and cannot fall


class Checker:
    """Asks MoveIt whether robot states collide."""

    def __init__(self, side, hand_names):
        import rclpy
        from moveit_msgs.srv import GetStateValidity
        from rclpy.executors import SingleThreadedExecutor
        self.names = [f"{side}_joint{i}" for i in range(1, 7)] + hand_names
        self.Req, self.lock = GetStateValidity.Request, threading.Lock()
        rclpy.init()
        self.node = rclpy.create_node("joint_control")
        self.cli = self.node.create_client(GetStateValidity, "check_state_validity")
        ex = SingleThreadedExecutor()
        ex.add_node(self.node)
        threading.Thread(target=ex.spin, daemon=True).start()

    def contacts(self, rows):
        """One {(part, part): depth} per row of 26 angles. The other arm is left out while it is not installed."""
        out = []
        for i in range(0, len(rows), 6):                          # a ROS service queues about 10 requests and drops the rest
            todo = []
            for r in rows[i:i + 6]:
                q = self.Req()
                q.robot_state.is_diff = True
                q.robot_state.joint_state.name, q.robot_state.joint_state.position = self.names, [float(v) for v in r]
                done = threading.Event()
                f = self.cli.call_async(q)
                f.add_done_callback(lambda _f, e=done: e.set())
                todo.append((f, done))
            for f, done in todo:
                if not done.wait(3.0):
                    raise TimeoutError
                c = {}
                for k in f.result().contacts:
                    a, b = sorted((k.contact_body_1, k.contact_body_2))
                    if not any(n.startswith(("left_", "l_")) for n in (a, b)):
                        c[a, b] = max(c.get((a, b), 0.0), abs(k.depth))
                out.append(c)
        return out

    def path(self, a0, a1, h0, h1):
        """None if the straight way in joint space is free, otherwise a sentence."""
        if not self.cli.service_is_ready():
            return "碰撞检查没有运行(MoveIt 没启动)"
        n = 2 + int(max(np.degrees(np.abs(a1 - a0)).max() / 2.5, np.degrees(np.abs(h1 - h0)).max() / 6))
        s = np.linspace(0, 1, n)[:, None]
        try:
            with self.lock:
                c = self.contacts(np.hstack([a0 + s * (a1 - a0), h0 + s * (h1 - h0)]))
        except TimeoutError:
            return "碰撞检查没有回应"
        for k, now in enumerate(c[1:], 1):
            for pair, depth in now.items():                        # touching at the start is allowed, pressing in deeper is not
                if depth > c[0].get(pair, -1.0) + 0.003:
                    return f"走到 {100 * k // (n - 1)}% 时,{part(pair[0])}会碰到{part(pair[1])}"
        return None


def part(n):
    if n in ("table", "world"):
        return "桌面"
    for k, v in (("thumb", "拇指"), ("index", "食指"), ("middle_finger", "中指"), ("ring", "无名指"), ("pinky", "小指"), ("wrist", "手腕"),
                 ("r_mount", "手的底座"), ("l_mount", "手的底座"), ("_mount", "安装座"), ("flange", "末端电机"), ("base", "手臂底座"), ("palm", "手掌")):
        if k in n:
            return v
    return f"手臂第 {n[-1]} 节" if "link" in n else n


class Fixed:
    """Stands in for the readers in simulation."""
    hand, mode = None, "仿真"

    def __init__(self, q):
        self.q = np.array(q, float)

    def live(self):
        return True


CSS = """<style>.jc{font:13px/1.5 system-ui,sans-serif;padding:0 10px}.jc table{border-collapse:collapse;width:100%}
.jc td,.jc th{padding:1px 4px;text-align:right;font-variant-numeric:tabular-nums}.jc th{font-weight:500;opacity:.6}
.jc td:first-child,.jc th:first-child{text-align:left}.jc .on{color:#1a8f7a;font-weight:600}.jc .off{opacity:.6}.jc .bad{color:#c22;font-weight:600}
.jc .go{color:#2563eb;font-weight:600}.jc .ch td{color:#c2570c;font-weight:600}</style>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["right", "left"], default="right")
    ap.add_argument("--channel", default="can0")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8092)
    a = ap.parse_args()
    zh = "右" if a.side == "right" else "左"

    lock = None if a.sim else can_lock.claim(a.channel)            # noqa: F841 - kept until the program ends
    server = viser.ViserServer(host=a.host, port=a.port, verbose=False)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=1.6, height=1.6, cell_size=0.1)
    server.initial_camera.position, server.initial_camera.look_at = (0.85, -0.75, 0.6), (0.2, 0.0, 0.2)
    server.gui.configure_theme(control_width="large")
    theta = g.load_theta(a.side, allow_sim=a.sim)
    real = Scene(server, g.build_model(a.side, theta), "/robot")
    ghost = Scene(server, g.build_model(a.side, theta), "/target", rgba=(1.0, 0.55, 0.1, 0.35))
    lim = arm_limits(real.m, a.side)
    full = [tuple(real.m.joint(f"joint{i}").range) for i in range(1, 7)]
    hj = [j for j in range(real.m.njnt) if real.m.joint(j).name[:2] in ("r_", "l_")]
    hlim, hand_names = np.array([real.m.jnt_range[j] for j in hj]), [real.m.joint(j).name for j in hj]
    check = Checker(a.side, hand_names)

    q0 = np.radians([0, 2, 2, -5, 0, -90])
    st = {"arm": Fixed(q0) if a.sim else ArmReader(a.channel, full, owner=True), "note": "", "way": ("off", ""), "busy": False, "relax_t": 0.0}
    hand = Fixed(np.zeros(20)) if a.sim else HandReader(a.side)
    if not a.sim:
        st["arm"].start(), hand.start()
    drv = Driver(a.side, a.channel, a.sim, lim, q0)

    def arm_now():
        q = drv.arm_q()
        return q if q is not None else st["arm"].q.copy()

    def hand_now():
        return drv.hand.q.copy() if a.sim and drv.hand else hand.q.copy()

    # ---------------------------------------------------------------- panel
    server.gui.add_markdown(f"### 关节控制({zh}臂 + {zh}手{',仿真' if a.sim else ''})\n拖滑块改**橙色的目标**,点 **执行** 才会动。")
    b_go = server.gui.add_button("执行", color="green")
    b_stop = server.gui.add_button("停止", color="red")
    b_relax = server.gui.add_button("完全放松", hint="手臂和手都断电,电机不再出力")
    msg = server.gui.add_html("")
    with server.gui.add_folder("速度"):
        v = server.gui.add_slider("手臂最快速度 °/s", 5, 60, 1, 15)
        acc = server.gui.add_slider("手臂最大加速度 °/s²", 10, 200, 5, 60)
        vh = server.gui.add_slider("手指最快速度 °/s", 10, 180, 5, 60)
        safe_way = server.gui.add_checkbox("执行前检查碰撞", True)
    with server.gui.add_folder("手臂 °"):
        sa = [server.gui.add_slider(f"关节 {i + 1}", math.ceil(math.degrees(lim[i][0])), math.floor(math.degrees(lim[i][1])), 0.5, 0.0) for i in range(6)]
    sh = []
    for f, name in enumerate(FINGERS):
        with server.gui.add_folder(f"{name} °"):
            for k in range(4):
                lo, hi = np.degrees(hlim[4 * f + k])
                sh.append(server.gui.add_slider(f"S{k + 1}", math.ceil(lo), math.floor(hi), 1, 0))

    def target():
        return np.radians([s.value for s in sa]), np.radians([s.value for s in sh])

    def put(sliders, q, step):
        for s, x in zip(sliders, np.degrees(q)):
            s.value = min(s.max, max(s.min, round(float(x) / step) * step))

    def ends():
        """Start and end of the move. Everything gets power on 执行, so both parts move."""
        ta, th = target()
        a0 = drv.arm_cmd if drv.arm else arm_now()
        h0 = drv.hand_cmd if drv.hand else hand_now()
        return a0, ta, h0, th

    def say(text):
        st["note"], drv.message = text, ""

    def read_again():
        if not a.sim:
            st["arm"] = ArmReader(a.channel, full, owner=True)
            st["arm"].start()

    def power_up():
        """Power whatever is still off; both hold where they are. Returns a note about a part that could not be powered."""
        if not drv.arm:
            if not st["arm"].live():
                raise RuntimeError(f"读不到手臂角度({st['arm'].mode})")
            if not a.sim:
                st["arm"].stop = True
                st["arm"].join(2)                                  # the bus must be silent before i2rt starts the motors
                time.sleep(0.1)
            try:
                drv.power_arm()
            except BaseException:
                read_again()
                raise
        if not drv.hand:
            if not a.sim and hand.hand is None:
                return "手没有连上,只动手臂。"
            drv.power_hand(hand.q.copy() if a.sim else hand.hand)
        return ""

    # ---------------------------------------------------------------- buttons
    @b_go.on_click
    def _(_e):
        if st["busy"] or drv.moving:
            return
        st["busy"], st["relax_t"] = True, 0.0
        try:
            a0, a1, h0, h1 = ends()
            if safe_way.value:
                why = check.path(a0, a1, h0, h1)
                if why:
                    say(f"没有执行:{why}。")
                    return
            extra = power_up()
            T = drv.move(a1, h1 if drv.hand else None, math.radians(v.value), math.radians(acc.value), math.radians(vh.value))
            say(f"{extra}执行中,约 {T:.1f} 秒。")
        except BaseException as e:  # noqa: BLE001 - shown to the user
            say(f"没有执行:{e}")
            print("go:", repr(e), flush=True)
        finally:
            st["busy"] = False

    @b_stop.on_click
    def _(_e):
        drv.stop("已停止")
        st["relax_t"] = 0.0

    @b_relax.on_click
    def _(_e):
        if not drv.arm and not drv.hand:
            say("已经是放松的。")
            return
        q = arm_now()
        if drv.arm and (q[1] > FOLDED or q[2] > FOLDED) and time.monotonic() - st["relax_t"] > 3:
            st["relax_t"] = time.monotonic()
            say("⚠ 手臂没有收起,放松后会掉下来。扶住手臂后,3 秒内再点一次「完全放松」。")
            return
        st["relax_t"] = 0.0
        if drv.moving:
            drv.stop()
            time.sleep(0.4)
        if a.sim:
            st["arm"].q, hand.q = q, hand_now()
        was_arm = drv.arm is not None
        drv.release_hand()
        drv.release_arm()
        say("已完全放松,可以用手掰动。")
        if was_arm:
            time.sleep(0.6)                                        # the motors let go by themselves 0.4 s after the last command
            read_again()
        st["resync"] = True                                       # the arm may now be moved by hand: the target starts again at the real pose

    @server.on_client_disconnect
    def _(_c):
        if drv.moving and not server.get_clients():
            drv.stop("网页断开了,已自动停下")

    # ---------------------------------------------------------------- collision check of the current target, in the background
    def watch():
        seen = None
        while True:
            time.sleep(0.15)
            if drv.moving or st["busy"]:
                continue
            e = ends()
            key = tuple(np.round(np.concatenate(e), 2))
            if key == seen:
                continue
            time.sleep(0.15)                                       # wait until the slider rests
            if key != tuple(np.round(np.concatenate(ends()), 2)):
                continue
            why = check.path(*e)
            st["way"] = ("bad", f"⚠ {why}") if why else ("on", "✓ 这条路线没有碰撞")
            seen = None if why and "没有" in why else key            # MoveIt not there: ask again
    threading.Thread(target=watch, daemon=True).start()

    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    print(f"open http://localhost:{a.port}  ({'simulation' if a.sim else 'REAL arm on ' + a.channel})", flush=True)
    synced, drawn, drawn_t, last = False, None, None, 0.0
    try:
        while True:
            time.sleep(0.04)
            qa, qh = arm_now(), hand_now()
            if (not synced or st.get("resync")) and st["arm"].live() and (hand.live() or a.sim):   # the target starts at the real pose
                put(sa, qa, 0.5), put(sh, qh, 1)
                synced, st["resync"] = True, False
            k = np.round(np.r_[qa, qh], 3).tobytes()
            if k != drawn:
                drawn = k
                real.update(qa, qh)
            ta, th = target()
            k = np.r_[ta, th].tobytes()
            if k != drawn_t:
                drawn_t = k
                ghost.update(ta, th)
            if time.monotonic() - last < 0.15:
                continue
            last = time.monotonic()
            if drv.arm_state == "fault" and not a.sim and st["arm"].stop:
                read_again()
            note = drv.message or ("到达。" if st["note"].startswith(("执行中", "手没有连上")) and not drv.moving else st["note"])
            if drv.arm_fault or drv.hand_fault:
                note = "故障:" + ";".join(x for x in (drv.arm_fault and "手臂" + drv.arm_fault, drv.hand_fault and "手" + drv.hand_fault) if x)
            way = st["way"][1] if st["way"][0] == "bad" and not drv.moving else ""
            html = f'{CSS}<div class=jc>' + (f'<span class=bad>{way}</span><br>' if way else "") + (f"<b>{note}</b>" if note else "") + "</div>"
            if not (note or way):
                html = ""
            if msg.content != html:
                msg.content = html
    except KeyboardInterrupt:
        pass
    finally:
        print("shutting down", flush=True)
        drv.shutdown()


if __name__ == "__main__":
    main()
