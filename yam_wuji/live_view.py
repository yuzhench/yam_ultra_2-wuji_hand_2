"""Live view of the arm and the hand: current pose in 3-D plus every joint angle. It only reads, it never moves anything.

  python live_view.py                         right side: arm on can_right + right hand
  python live_view.py --sides right left      both sides (left arm on can_left)
  python live_view.py --demo                  made-up motion, no hardware

Open http://localhost:8091 (from another computer: ssh -L 8091:localhost:8091 <user>@<nuc>).

Arm: while another program is talking to the motors this one only listens on the CAN bus. When the bus is silent it asks
each motor for its output-shaft angle (a register read, which does not enable the motor).
Hand: subscribes to joint_states; never enables, never sends a command.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import viser

import can_lock
import geometry as g
from calibrate_app import Scene

os.environ.setdefault("WUJI_TELEMETRY_DISABLE", "1")
FRESH_S = 0.6          # older than this = not live
QUIET_S = 0.5          # bus must be silent this long before we ask anything
REG_XOUT = 81          # DM register: output-shaft position, rad, read-only
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
IPS = {"left": "192.168.1.110", "right": "192.168.1.111"}


def into_limits(x, lo, hi):
    """Motors report modulo one turn at start-up; pick the turn that lies in (or nearest to) the joint's range."""
    c = [x + 2 * math.pi * k for k in range(-2, 3)]
    return min(c, key=lambda v: (max(lo - v, v - hi, 0.0), abs(v)))


class ArmReader(threading.Thread):
    def __init__(self, channel, limits, owner=False):  # owner: this program itself holds can_lock
        super().__init__(daemon=True)
        self.owner, self.locked, self.looked = owner, False, 0.0
        self.channel, self.limits = channel, limits
        self.q, self.t = np.zeros(6), np.zeros(6)
        self.mode, self.sent, self.stop, self.ask = "", 0, False, True  # ask=False: listen only

    def live(self):
        return bool((time.monotonic() - self.t < FRESH_S).all())

    def ever(self):
        return bool((self.t > 0).any())

    def _put(self, i, raw):
        if math.isfinite(raw):
            self.q[i], self.t[i] = into_limits(raw, *self.limits[i]), time.monotonic()

    def run(self):
        while not self.stop:
            try:
                self._session()
            except Exception as e:  # noqa: BLE001 - adapter missing or unplugged: say so and keep trying
                self.mode = f"no {self.channel}: check the USB-CAN adapter" if "No such device" in str(e) else str(e)[:60]
                time.sleep(1.0)

    def _session(self):
        import can

        bus = can.Bus(channel=self.channel, interface="socketcan")  # does not receive its own frames
        try:
            others, asked, motor = time.monotonic(), None, 0
            quiet = QUIET_S * random.uniform(1, 2)  # two readers must not start asking at the same moment
            while not self.stop:
                m, now = bus.recv(0.004), time.monotonic()
                if m is not None and not m.is_error_frame:
                    d = m.data
                    angle = len(d) == 8 and d[1] == 0 and d[2] == 0x33 and d[3] == REG_XOUT  # a question or its answer
                    query = m.arbitration_id == 0x7FF  # another reader's question, never an answer
                    if asked and angle and not query and d[0] == asked:
                        self._put(asked - 1, struct.unpack("<f", d[4:8])[0])
                        asked = None
                    else:
                        others, asked = now, None  # somebody else is using the bus: go silent at once
                        self.mode = "read-only polling (motors not enabled)" if angle else "listening (another program is in control)"
                        if angle:
                            if not query and 1 <= d[0] <= 6:
                                self._put(d[0] - 1, struct.unpack("<f", d[4:8])[0])
                        elif 17 <= m.arbitration_id <= 22 and len(d) == 8 and (d[0] & 0x0F) == m.arbitration_id - 16:
                            self._put(m.arbitration_id - 17, ((d[1] << 8) | d[2]) * 25.0 / 65535 - 12.5)
                    continue
                if now - self.looked > 0.1:
                    self.looked, self.locked = now, not self.owner and can_lock.claimed(self.channel)
                if self.locked or now - others < quiet or not self.ask:
                    if self.locked and not self.live():
                        self.mode = "the arm is in use by another program, listening only"
                    continue
                self.mode = "read-only polling (motors not enabled)" if self.live() else "the motors do not answer: check the 24 V supply"
                motor = motor % 6 + 1
                bus.send(can.Message(arbitration_id=0x7FF, is_extended_id=False,
                                     data=[motor, 0, 0x33, REG_XOUT, 0, 0, 0, 0]), timeout=0.05)
                self.sent += 1
                asked = motor
                if not self.live():
                    time.sleep(0.02)
        finally:
            bus.shutdown()


class HandReader(threading.Thread):
    lock = threading.Lock()  # one SdkManager per process

    def __init__(self, side):
        super().__init__(daemon=True)
        self.side, self.q, self.t, self.mode, self.stop = side, np.zeros(20), 0.0, "", False
        self.hand = None  # the open connection, so that one program does not connect twice

    def live(self):
        return time.monotonic() - self.t < FRESH_S

    def ever(self):
        return self.t > 0

    def run(self):
        try:
            import wuji_hand as hc
        except ImportError as e:
            self.mode = f"hand software missing: {e}"
            return
        link = Path("/sys/class/net/br-hands/carrier")
        while not self.stop:
            try:
                if link.exists() and link.read_text().strip() != "1":  # do not search the campus network
                    raise RuntimeError("the hand's network cable is not connected")
                with self.lock:
                    mgr = hc.SdkManager.instance()
                    sn = [d.sn for d in mgr.scan() if d.device_type == hc.DeviceType.WujiHand2 and IPS[self.side] in str(d.address)]
                    if not sn:
                        raise RuntimeError("not found")
                    hand = mgr.connect(sn=sn[0], device_name=f"live_view_{self.side}")
                self.hand = hand
                sub = hand.joint_states().subscribe()
                self.mode, self.t = "read only", time.monotonic()
                while not self.stop and time.monotonic() - self.t < 3:
                    q = hc.frame_positions(hc.drain_latest(sub))
                    if q is not None:
                        self.q, self.t = np.asarray(q), time.monotonic()
                    time.sleep(0.01)
                sub.close()
                self.hand, self.mode = None, "disconnected"
            except Exception as e:  # noqa: BLE001
                self.mode = str(e)[:60]
            time.sleep(3)


class Demo:
    mode = "demo data, not the real state"

    def __init__(self, n, limits, phase):
        self.lim, self.ph, self.n = np.asarray(limits), phase, n

    def live(self):
        return True

    ever = live

    @property
    def q(self):
        t = time.monotonic() * 0.6 + self.ph
        if self.n == 6:
            return np.array([0.4 * math.sin(t), 1.0 + 0.25 * math.sin(t * .7), 1.1 + 0.25 * math.sin(t * .9),
                             0.3 * math.sin(t * .8), 0.4 * math.sin(t * .6), 1.0 * math.sin(t * .5)])
        out = np.zeros(20)
        for f in range(5):
            c = 0.5 - 0.5 * math.cos(t * 1.6 - f * 0.5)
            out[4 * f: 4 * f + 4] = [0.9 * c, 0.1 * math.sin(t), 1.1 * c, 0.7 * c]
        return np.clip(out, self.lim[:, 0], self.lim[:, 1])


CSS = """<style>.lv{font:13px/1.5 system-ui,sans-serif;padding:0 10px}.lv table{border-collapse:collapse;width:100%}
.lv td,.lv th{padding:2px 4px;text-align:right;font-variant-numeric:tabular-nums}.lv th{font-weight:500;opacity:.6}
.lv td:first-child,.lv th:first-child{text-align:left}.lv .b{width:45%}.lv .t{position:relative;height:6px;border-radius:3px;background:#8884}
.lv .d{position:absolute;top:-2px;width:4px;height:10px;border-radius:2px;margin-left:-2px;background:#1a8f7a}.lv .w{color:#c2570c;font-weight:600}
.lv .w .d,.lv .d.w{background:#c2570c}.lv .s{margin:6px 0 2px;font-weight:600}.lv .on{color:#1a8f7a}.lv .off{color:#c2570c}.lv .x{opacity:.35}</style>"""


def near(v, lim, margin=math.radians(5)):
    return v < lim[0] + margin or v > lim[1] - margin


def head(name, src):
    live = src.live()
    word = "live" if live else ("disconnected, showing the last pose read" if src.ever() else "not connected")
    return f'<div class="s">{name} <span class="{"on" if live else "off"}">● {word}</span></div><div style="opacity:.6">{src.mode}</div>'


def arm_html(src, lim):
    rows = ""
    for i, v in enumerate(src.q):
        p = 100 * min(1, max(0, (v - lim[i][0]) / (lim[i][1] - lim[i][0])))
        w = " class=w" if near(v, lim[i]) and src.live() else ""
        rows += (f"<tr{w}><td>Joint {i + 1}</td><td>{math.degrees(v):.1f}°</td><td class=b><div class=t>"
                 f'<div class="d{" w" if w else ""}" style="left:{p:.0f}%"></div></div></td></tr>')
    return f'<table class="{"" if src.ever() else "x"}">{rows}</table>'


def hand_html(src, lim):
    rows = ""
    for f, name in enumerate(FINGERS):
        cells = "".join(f'<td{" class=w" if near(src.q[4 * f + k], lim[4 * f + k], math.radians(2)) and src.live() else ""}>'
                        f"{round(math.degrees(src.q[4 * f + k]))}°</td>" for k in range(4))
        rows += f"<tr><td>{name}</td>{cells}</tr>"
    return f'<table class="{"" if src.ever() else "x"}"><tr><th></th><th>S1</th><th>S2</th><th>S3</th><th>S4</th></tr>{rows}</table>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", nargs="+", choices=["right", "left"], default=["right"])
    ap.add_argument("--can-right", default="can_right")
    ap.add_argument("--can-left", default="can_left")
    ap.add_argument("--spacing", type=float, default=0.6, help="distance between the two arm bases, for drawing only (m)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()

    server = viser.ViserServer(host=a.host, port=a.port, verbose=False)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=2, height=2, cell_size=0.1)
    server.initial_camera.position, server.initial_camera.look_at = (1.1, -0.9, 0.75), (0.2, 0.0, 0.25)
    server.gui.configure_theme(control_width="large")
    server.gui.add_markdown("### Arm and hand, live" + (" (demo)" if a.demo else ""))
    server.gui.add_markdown("Display only, no control. Numbers turn orange near a joint limit.")

    views = []
    for n, side in enumerate(a.sides):
        try:
            theta, warn = g.load_theta(side), ""
        except (FileNotFoundError, RuntimeError):
            theta, warn = 0.0, '<div class="off">⚠ The mount angle of the hand has not been calibrated on the real arm, so the rotation of the hand about the wrist is not accurate here</div>'
        y = 0.0 if len(a.sides) == 1 else (-a.spacing / 2 if side == "right" else a.spacing / 2)
        server.scene.add_frame(f"/{side}", position=(0, y, 0), show_axes=False)
        sc = Scene(server, g.build_model(side, theta), f"/{side}")
        al = [tuple(sc.m.joint(f"joint{i}").range) for i in range(1, 7)]
        hl = [tuple(sc.m.jnt_range[j]) for j in range(sc.m.njnt) if sc.m.joint(j).name[:2] in ("r_", "l_")]
        if a.demo:
            arm, hand = Demo(6, al, n), Demo(20, hl, n)
        else:
            arm, hand = ArmReader(a.can_right if side == "right" else a.can_left, al), HandReader(side)
            arm.start(), hand.start()
        zh = "Right" if side == "right" else "Left"
        with server.gui.add_folder(f"{zh} side"):
            views.append((zh, sc, arm, hand, al, hl, warn, server.gui.add_html("")))

    print(f"open http://localhost:{a.port}", flush=True)
    last = 0.0
    try:
        while True:
            time.sleep(0.04)
            for zh, sc, arm, hand, *_ in views:
                key = (np.round(arm.q, 3).tobytes(), np.round(hand.q, 3).tobytes())
                if getattr(sc, "key", None) != key:
                    sc.key = key
                    sc.update(arm.q, hand.q)
            if time.monotonic() - last > 0.15:
                last = time.monotonic()
                for zh, sc, arm, hand, al, hl, warn, box in views:
                    html = f'{CSS}<div class="lv">{head(zh + " arm", arm)}{arm_html(arm, al)}{head(zh + " hand", hand)}{hand_html(hand, hl)}{warn}</div>'
                    if box.content != html:
                        box.content = html
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
