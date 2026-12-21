"""Feeds the calibration code (handeye/camcal.py) with an arm and a RealSense colour stream.

The solver solves  T_world_tracker(i) . X = Z . T_board_cam(i).  Here the "tracker pose" comes from the arm's joint angles:
  wrist_*  camera on the arm, board on the table:   tracker = T_base_flange   ->  X = T_flange_cam,  Z = T_base_board
  fixed_*  camera on a stand, board on the arm:     tracker = T_flange_base   ->  X = T_base_cam,    Z = T_flange_board
"""
from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from handeye import solver as H  # noqa: E402
from handeye.clock import now_us  # noqa: E402


def in_hand(role):
    return role.startswith("wrist")


class ArmFK:
    def __init__(self):
        from i2rt.robots.utils import ArmType
        self.m = mujoco.MjModel.from_xml_path(str(ArmType.YAM_ULTRA_2.get_xml_path()))
        self.d, self.lim = mujoco.MjData(self.m), self.m.jnt_range[:6].copy()

    def __call__(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        b = self.d.body("gripper")
        return H.make_T(b.xmat.reshape(3, 3), b.xpos)


class ArmStation(threading.Thread):
    """What camcal expects from the tracker station: snapshot() -> {name: {t_us, valid, mat}}."""

    def __init__(self, role, name, reader):
        super().__init__(daemon=True)
        self.role, self.name_, self.reader, self.fk, self.snap = role, name, reader, ArmFK(), {}
        self.stop = False

    def run(self):
        while not self.stop:
            ok = bool((time.monotonic() - self.reader.t < 0.15).all())   # every joint answered just now
            T = self.fk(self.reader.q)
            self.snap = {self.name_: {"t_us": now_us(), "valid": ok, "mat": (T if in_hand(self.role) else H.inv_T(T))[:3]}}
            time.sleep(0.01)

    def snapshot(self):
        return self.snap


class RealSenseColor(threading.Thread):
    render_hook = None

    def __init__(self, serial=None):
        super().__init__(daemon=True)
        import pyrealsense2 as rs
        self.rs, found = rs, {}
        for d in rs.context().query_devices():
            found[d.get_info(rs.camera_info.serial_number)] = (d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.usb_type_descriptor))
        if not found:
            raise RuntimeError("no RealSense camera found")
        if serial is None and len(found) > 1:
            raise RuntimeError("several cameras are connected; pick one with --serial: " + ", ".join(f"{s} ({n})" for s, (n, _) in found.items()))
        self.serial = serial or next(iter(found))
        if self.serial not in found:
            raise RuntimeError(f"no camera with serial {self.serial}; found: {', '.join(found)}")
        self.name, usb = found[self.serial]
        w, h = (1280, 720) if usb.startswith("3") else (640, 480)
        self.note = "" if usb.startswith("3") else f"the camera is on USB {usb}: only 640×480, lower accuracy"
        self.pipe, c = rs.pipeline(), rs.config()
        c.enable_device(self.serial)
        c.enable_stream(rs.stream.color, w, h, rs.format.bgr8, 30)
        i = self.pipe.start(c).get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = {"color": {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
                                     "model": str(i.model), "coeffs": list(i.coeffs)}}
        self._latest, self.stop = (None, None, 0, None), False

    def run(self):
        while not self.stop:
            try:
                f = self.pipe.wait_for_frames(2000).get_color_frame()
            except RuntimeError:
                continue
            hw = f.get_frame_timestamp_domain() == self.rs.timestamp_domain.global_time
            self._latest = (np.asanyarray(f.get_data()).copy(), None, int(f.get_timestamp() * 1000) if hw else now_us(), f.get_frame_number())
        self.pipe.stop()

    def latest(self):
        return self._latest


class Cams:
    def __init__(self, role, cam):
        self.cams = {role: cam}


# --------------------------------------------------------------- simulation ----
class SimRig(threading.Thread):
    """Arm that visits joint poses from which the camera sees the board (hold, then move on) and the picture it would take.
    Serves both as the arm reader (q, t) and as the camera."""

    HOLD_S, MOVE_S = 1.1, 0.5
    render_hook, name, note, mode = None, "simulated D435i", "", "simulation"

    def __init__(self, role, spec, seed=1, n=45, noise_deg=0.02):
        super().__init__(daemon=True)
        rng = np.random.default_rng(seed)
        self.role, self.serial, self.rng, self.noise = role, "SIM", rng, math.radians(noise_deg)
        self.intrinsics = {"color": {"width": 1280, "height": 720, "fx": 912.0, "fy": 912.0, "ppx": 640.0, "ppy": 360.0, "model": "sim", "coeffs": [0.0] * 5}}
        self.K, _ = H.camera_matrix(self.intrinsics["color"])
        board = H.make_board(spec)
        self.P0 = H.board_points(board)
        ppm, margin, sq = 8, 60, H.square_m(spec) * 1000
        side = (int(round(spec["squares_x"] * sq * ppm)) + 2 * margin,) * 2
        self.img = cv2.cvtColor(board.generateImage(side, marginSize=margin, borderBits=1), cv2.COLOR_GRAY2BGR)
        k = 1 / (1000 * ppm)
        self.px2m = np.array([[k, 0, -margin * k], [0, k, -margin * k], [0, 0, 1.0]])
        c = self.P0.mean(0)
        down = np.diag([1.0, -1.0, -1.0])                                 # board z points into the paper
        tilt = H.rvec_to_T(np.radians(rng.uniform(-12, 12, 3)), [0, 0, 0])[:3, :3]
        if in_hand(role):
            self.X = H.make_T(tilt, [0.01, -0.075, 0.03])                  # T_flange_cam: beside the wrist, looking forward
            self.Z = H.make_T(down, np.array([0.45, 0.0, 0.0]) - down @ c)  # T_base_board: flat on the table
        else:
            eye, tgt = np.array([0.95, -0.35, 0.55]), np.array([0.35, 0.0, 0.3])
            z = (tgt - eye) / np.linalg.norm(tgt - eye)
            x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
            self.X = H.make_T(np.stack([x, np.cross(z, x), z], 1), eye)    # T_base_cam
            self.Z = H.make_T(down @ tilt, np.array([0, 0, 0.12]) - down @ tilt @ c)  # T_flange_board: facing away from the flange
        self.fk, self.q, self.t = ArmFK(), np.zeros(6), np.zeros(6)
        self.poses = self._poses(n)
        self.t0, self.fn, self._latest, self.stop = time.monotonic(), 0, (None, None, 0, None), False

    def T_cam_board(self, q):
        F = self.fk(q)
        return H.inv_T(self.X) @ H.inv_T(F) @ self.Z if in_hand(self.role) else H.inv_T(self.X) @ F @ self.Z

    def _view_goal(self):
        """How a careful operator varies the view: tilted 20-45 deg towards any side, rolled up to 50 deg."""
        th, ph, ro = math.radians(self.rng.uniform(20, 45)), self.rng.uniform(0, 2 * math.pi), math.radians(self.rng.uniform(-50, 50))
        z = -np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th)])
        x = np.cross([0.0, 1.0, 0.0], z); x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z], 1) @ np.array([[math.cos(ro), -math.sin(ro), 0], [math.sin(ro), math.cos(ro), 0], [0, 0, 1.0]])

    def _cost(self, q, R_board_cam):
        T = self.T_cam_board(q)
        P = self.P0 @ T[:3, :3].T + T[:3, 3]
        if self.fk.d.body("gripper").xpos[2] < 0.12 or (P[:, 2] < 0.05).any():
            return 10 + max(0.0, 0.2 - P[:, 2].min())
        uv = (P @ self.K.T)[:, :2] / P[:, 2:]
        out = np.maximum(0, np.maximum(20 - uv, uv - [1260, 700])).max() / 300
        off = max(0.0, H.rot_deg(T[:3, :3].T, R_board_cam) - 10) / 60
        return out + off + max(0, np.linalg.norm(T[:3, 3]) - 0.75) * 3

    def _poses(self, n):
        out, seen, lo, hi = [], [], self.fk.lim[:, 0] + 0.05, self.fk.lim[:, 1] - 0.05
        while len(out) < n:
            q = self.rng.uniform(lo, hi) if not out or self.rng.random() < 0.5 else np.clip(out[self.rng.integers(len(out))] + self.rng.normal(0, 0.5, 6), lo, hi)
            tgt = self._view_goal()
            c, s = self._cost(q, tgt), 0.5
            for _ in range(400):
                if c <= 0:
                    break
                p = np.clip(q + self.rng.normal(0, s, 6), lo, hi)
                cp = self._cost(p, tgt)
                if cp < c:
                    q, c = p, cp
                else:
                    s = max(0.02, s * 0.985)
            F = self.fk(q)                                                # as different from each other as the NEW gate asks
            if c <= 0 and all(H.rot_deg(F[:3, :3], G[:3, :3]) > 11 for G in seen):
                out.append(q)
                seen.append(F)
        return out

    def _at(self, t):
        k, r = divmod(t - self.t0, self.HOLD_S + self.MOVE_S)
        a, b = self.poses[int(k) % len(self.poses)], self.poses[(int(k) + 1) % len(self.poses)]
        return a if r <= self.HOLD_S else a + (b - a) * (r - self.HOLD_S) / self.MOVE_S

    def live(self):
        return True

    ever = live

    def run(self):
        nxt = 0.0
        while not self.stop:
            t = time.monotonic()
            q = self._at(t)
            self.q, self.t = q + self.rng.normal(0, self.noise, 6), np.full(6, t)
            if t >= nxt:
                nxt, stamp = t + 1 / 15, now_us()
                T = self.T_cam_board(q)
                im = cv2.warpPerspective(self.img, self.K @ np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]]) @ self.px2m, (1280, 720), borderValue=(70, 78, 86))
                self.fn += 1
                self._latest = (im, None, stamp, self.fn)
            time.sleep(0.004)

    def latest(self):
        return self._latest
