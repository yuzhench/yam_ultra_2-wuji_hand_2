"""Camera calibration mode: camera optical frame → the Vive tracker it is bolted to.

One procedure for all three cameras — the head D435i with the head tracker,
each wrist D405 with that wrist's tracker (`config.CAMERA_TRACKER`). The
operator carries the camera + tracker around a ChArUco board lying on the
table; whenever everything is still a paired sample is taken:

    the frame the board was detected in      (corners, single-view board pose)
    the tracker pose averaged over the still window

and `handeye.solve` turns 20–30 of those into T_tracker_cam.

A sample is taken only while every gate holds:

    BOARD   enough of the board's corners are visible
    PNP     the single-view pose reprojects well and is not the ambiguous kind
    CAM     the corners are not moving in the image
    TRK     the tracker was valid and still for the whole window, which runs
            from before the frame's capture time until now
    NEW     the pose differs from every sample already kept

Nothing here synchronises the two devices; it does not have to, because both
are required to be still across the moment the frame was captured. That is
also why this says nothing about the camera↔tracker time offset during
motion — the clap check is the tool for that.

`verify` mode takes a few views with the stored extrinsic and reports how
well they agree, to tell whether a mount has shifted since it was calibrated.

In mock mode the selected mock camera renders the board from wherever the
mock tracker is, around a hidden true extrinsic, so the whole flow — and the
solver — can be exercised without hardware; the result then also reports its
error against that truth.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import zlib
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import solver as H
from .clock import now_us
from .config import CAMERA_ROLES, CAMERA_TRACKER, CFG, DATA_ROOT, ROOT

GATES = ("BOARD", "PNP", "CAM", "TRK", "NEW", "ANGLE")

# Rotation mix of a calibration set. A pose is binned by how the camera has turned since the
# run's first sample (from the board pose, so it needs no calibration): under ANGLE_MIN_DEG it
# is "straight", otherwise the camera axis it mostly turned about decides — camera x (right):
# tilt, y (down): pan, z (optical axis): roll. Each bin has a quota and auto-capture skips poses
# whose bin is full, so a set cannot end up turned about one axis only (handeye: degenerate).
ANGLE_BINS = ("straight", "pan_left", "pan_right", "tilt_up", "tilt_down", "roll_cw", "roll_ccw")


def angle_quota(target: int) -> dict:
    """Per-bin counts for `target` samples: ~80 % spread over the six turns, the rest straight
    (30 → 6 straight + 4 per turn, 20 → 2 + 3)."""
    k = max(1, round(0.8 * target / 6))
    return {"straight": max(1, target - 6 * k), **{b: k for b in ANGLE_BINS[1:]}}


def angle_bins(rvec_ref, rvec, min_deg: float) -> tuple[list[str], float]:
    """(candidate bins, degrees turned) of a camera pose against the reference one; both are
    board → camera rotation vectors from PnP. R_c0_ci = R_c0b · R_cib⁻¹ is camera i's orientation
    in camera 0's frame (x right, y down, z forward): about +y the view swings right, about +x up,
    about +z the camera rolls clockwise as seen from behind it. Under `min_deg` in all the pose is
    "straight"; otherwise every axis turned by at least `min_deg` is a candidate, largest first
    (a natural move turns about more than one axis, and any of them may still need samples)."""
    R0, _ = cv2.Rodrigues(np.asarray(rvec_ref, float))
    Ri, _ = cv2.Rodrigues(np.asarray(rvec, float))
    v = np.degrees(cv2.Rodrigues(R0 @ Ri.T)[0].ravel())
    ang = float(np.linalg.norm(v))
    if ang < min_deg:
        return ["straight"], ang
    names = (("tilt_up", "tilt_down"), ("pan_right", "pan_left"), ("roll_cw", "roll_ccw"))
    order = [a for a in np.argsort(-np.abs(v)) if abs(v[a]) >= min_deg] or [int(np.argmax(np.abs(v)))]
    return [names[a][0 if v[a] > 0 else 1] for a in order], ang


def angle_bin(rvec_ref, rvec, min_deg: float) -> tuple[str, float]:
    """The pose's main bin (the axis it turned about most); see angle_bins."""
    c, ang = angle_bins(rvec_ref, rvec, min_deg)
    return c[0], ang


def assign_bin(cands: list[str], have: dict, need: dict) -> str:
    """The first candidate that still has room, else the main one (which is then full)."""
    return next((b for b in cands if have.get(b, 0) < need[b]), cands[0])


_OK, _BAD = (125, 208, 76), (90, 90, 239)                 # BGR of the page's --ok / --bad


def _distortion_note(intr: dict) -> str | None:
    """librealsense's "Inverse Brown Conrady" is not OpenCV's model. With zero
    coefficients (the D435i colour stream) the difference vanishes; with
    non-zero ones (reported for the D405) it has to be checked on real data."""
    if any(abs(c) > 1e-9 for c in intr.get("coeffs") or []) and "Inverse" in str(intr.get("model", "")):
        return (f"distortion model is {intr['model']} with non-zero coefficients — they are passed to "
                f"OpenCV's Brown-Conrady as they are, which is unverified. Watch the single-view "
                f"reprojection: if it will not drop below ~1 px near the image edges, this is why.")
    return None


def _solver(op: str, **args) -> dict:
    """Run handeye.solve / .verify in a process of its own (see handeye.__main__)."""
    p = subprocess.run([sys.executable, "-m", "handeye.solver"], cwd=ROOT, capture_output=True,
                       text=True, input=json.dumps({"op": op, "args": args}), timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"solver process failed: {p.stderr.strip()[-400:]}")
    out = json.loads(p.stdout)
    if not out["ok"]:
        raise ValueError(out["error"])
    return out["result"]


class _MockRig:
    """Mock mode: a tracker that visits a list of poses (hold, then glide to the
    next) and the frame the camera would see from there, for a hidden X."""

    HOLD_S, MOVE_S = 1.1, 0.5

    def __init__(self, role: str, intr: dict, spec: dict):
        rng = np.random.default_rng(zlib.crc32(role.encode()))
        self.K, _ = H.camera_matrix(intr)
        self.size = (intr["width"], intr["height"])
        board = H.make_board(spec)
        P0 = H.board_points(board)
        ppm, margin = 8, 60                                # board image: px per mm, white border px
        sq = H.square_m(spec) * 1000
        side = (int(round(spec["squares_x"] * sq * ppm)) + 2 * margin,
                int(round(spec["squares_y"] * sq * ppm)) + 2 * margin)
        self.board_img = cv2.cvtColor(board.generateImage(side, marginSize=margin, borderBits=1),
                                      cv2.COLOR_GRAY2BGR)
        k = 1.0 / (1000 * ppm)
        self.px_to_m = np.array([[k, 0, -margin * k], [0, k, -margin * k], [0, 0, 1.0]])
        v = rng.normal(size=3)
        self.X = H.rvec_to_T(v / np.linalg.norm(v) * np.radians(rng.uniform(20, 120)),
                             rng.uniform(-0.08, 0.08, size=3))             # the hidden truth
        # board flat on a table in the OpenVR world (Y up), printed side up
        self.Z = H.make_T(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), [0.0, 0.75, -0.45])
        center, self.poses = P0.mean(axis=0), []
        near = role != "ego"                               # the wrist cameras work close up
        while len(self.poses) < 60:
            th, ph = np.radians(rng.uniform(8, 50)), rng.uniform(0, 2 * np.pi)
            d = rng.uniform(0.22, 0.4) if near else rng.uniform(0.3, 0.7)
            c = center + d * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
            z = center + rng.normal(scale=0.3 * d * 0.4, size=3) * [1, 1, 0] - c   # board off-centre
            z /= np.linalg.norm(z)
            x = np.cross([0.0, 1.0, 0.0], z)
            x /= np.linalg.norm(x)
            r = np.radians(rng.uniform(-70, 70))
            Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1.0]])
            Tbc = H.make_T(np.stack([x, np.cross(z, x), z], axis=1) @ Rz, c)
            Tcb = H.inv_T(Tbc)
            uv, _ = cv2.projectPoints(P0, H.rotvec(Tcb[:3, :3]), Tcb[:3, 3], self.K, None)
            uv = uv.reshape(-1, 2)
            if (uv > 12).all() and (uv[:, 0] < self.size[0] - 12).all() and (uv[:, 1] < self.size[1] - 12).all():
                self.poses.append(self.Z @ Tbc @ H.inv_T(self.X))
        self.t0 = time.time()

    def _pose(self, t: float) -> np.ndarray:
        k, r = divmod(max(t - self.t0, 0.0), self.HOLD_S + self.MOVE_S)
        A = self.poses[int(k) % len(self.poses)]
        if r <= self.HOLD_S:
            return A
        B = self.poses[(int(k) + 1) % len(self.poses)]
        a = (r - self.HOLD_S) / self.MOVE_S
        R = A[:3, :3] @ H.rvec_to_T(a * H.rotvec(A[:3, :3].T @ B[:3, :3]), [0, 0, 0])[:3, :3]
        return H.make_T(R, (1 - a) * A[:3, 3] + a * B[:3, 3])

    def tracker_pose(self, t: float) -> np.ndarray:
        return self._pose(t)[:3, :]

    def render(self, t: float) -> np.ndarray:
        Tcb = H.inv_T(self.X) @ H.inv_T(self._pose(t)) @ self.Z
        Hm = self.K @ np.column_stack([Tcb[:3, 0], Tcb[:3, 1], Tcb[:3, 3]]) @ self.px_to_m
        return cv2.warpPerspective(self.board_img, Hm, self.size, flags=cv2.INTER_LINEAR,
                                   borderValue=(70, 78, 86))


class CamCal:
    def __init__(self, cams, get_station, mock: bool = False):
        self.cams, self.get_station, self.mock = cams, get_station, mock
        self._lock = threading.Lock()
        self._gen = 0                  # bumped on start/stop; worker threads of an older run exit
        self.role: str | None = None
        self.mode = "calibrate"
        self.auto = True
        self.dir: Path | None = None
        self.samples: list[dict] = []
        self.gates: list[dict] = []
        self.message = ""
        self.note: str | None = None
        self.result: dict | None = None        # last solve / verify of this run
        self.last: dict | None = None          # the most recent result of any run; outlives the run
        self.corners = (0, 0)                  # (seen, on the board) in the newest frame
        self.solving = False
        self.intr: dict = {}
        self.tracker: str | None = None
        self.camera_serial: str | None = None
        self.started_us = 0
        self._want_capture = False
        self._jpeg: bytes | None = None
        self._trk: deque = deque(maxlen=2000)  # (t_us, valid, pos, rot) of the tracker in use
        self._rig: _MockRig | None = None

    @property
    def active(self) -> bool:
        return self.role is not None

    # ------------------------------------------------------------- control
    def start(self, role: str, mode: str = "calibrate") -> dict:
        if role not in CAMERA_ROLES:
            raise ValueError(f"unknown camera role {role}")
        if mode not in ("calibrate", "verify"):
            raise ValueError(f"unknown mode {mode}")
        cam = self.cams.cams.get(role)
        if cam is None or not cam.intrinsics.get("color"):
            raise RuntimeError(f"the {role} camera is not running")
        key = CAMERA_TRACKER[role]
        serial = CFG.get("station")["trackers"].get(key)
        if not serial:
            raise RuntimeError(f"no tracker is assigned to “{key}” — pick one in the station config")
        cfg = CFG.get("camcal")
        if mode == "verify" and not cfg["extrinsics"].get(role):
            raise RuntimeError(f"{role} has no stored calibration to verify")
        self.stop()
        with self._lock:
            self._gen += 1
            gen = self._gen
            self.role, self.mode, self.auto = role, mode, True
            self.samples, self.gates, self.result, self._jpeg = [], [], None, None
            self._want_capture = False
            self._trk.clear()
            self.intr = dict(cam.intrinsics["color"])
            self.tracker, self.camera_serial = serial, cam.serial
            self.note = _distortion_note(self.intr)
            self.started_us = now_us()
            self.message = "move the camera around the board; hold still to take a sample"
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ("_verify" if mode == "verify" else "")
            self.dir = DATA_ROOT / "calibration" / role / stamp
        if self.mock:
            self._rig = _MockRig(role, self.intr, cfg["board"])
            cam.render_hook = self._rig.render
            type(self.get_station()).pose_hooks[serial] = self._rig.tracker_pose
        threading.Thread(target=self._track_loop, args=(gen,), daemon=True).start()
        threading.Thread(target=self._frame_loop, args=(gen,), daemon=True).start()
        return self.status()

    def stop(self) -> dict:
        with self._lock:
            role, serial = self.role, self.tracker
            self._gen += 1
            self.role = None
        if self._rig is not None:
            cam = self.cams.cams.get(role)
            if cam is not None:
                cam.render_hook = None
            st = self.get_station()
            if st is not None:
                getattr(type(st), "pose_hooks", {}).pop(serial, None)
            self._rig = None
        return self.status()

    def capture(self) -> None:
        self._want_capture = True

    def set_auto(self, on: bool) -> None:
        self.auto = bool(on)

    def drop_last(self) -> dict:
        with self._lock:
            if self.samples:
                s = self.samples.pop()
                self._rewrite()
                self.message = f"dropped sample #{s['idx']}"
        return self.status()

    # ------------------------------------------------------------- workers
    def _track_loop(self, gen: int) -> None:
        """The station only keeps the latest pose; the stillness window needs a
        short history, so poll it faster than it updates and keep what is new."""
        last = 0
        while self._gen == gen:
            st = self.get_station()
            d = st.snapshot().get(self.tracker) if st is not None else None
            if d and d.get("t_us", 0) != last:
                last = d["t_us"]
                if d.get("valid") and d.get("mat") is not None:
                    m = np.asarray(d["mat"], dtype=float)
                    self._trk.append((last, True, m[:, 3].copy(), m[:, :3].copy()))
                else:
                    self._trk.append((last, False, None, None))
            time.sleep(0.004)

    def _frame_loop(self, gen: int) -> None:
        role = self.role
        cfg = CFG.get("camcal")
        board = H.make_board(cfg["board"])
        detector = cv2.aruco.CharucoDetector(board)
        P0 = H.board_points(board)
        K, dist = H.camera_matrix(self.intr)
        last_fn, prev, flash_until = None, None, 0.0
        while self._gen == gen:
            cam = self.cams.cams.get(role)
            color, _, t_cap, fn = cam.latest() if cam is not None else (None, None, 0, None)
            if color is None or fn == last_fn:
                time.sleep(0.004)
                continue
            last_fn = fn
            try:
                cfg = CFG.get("camcal")                    # thresholds can be edited while running
                det = H.detect(detector, color)
                pose = H.board_pose(P0, det["ids"], det["corners"], K, dist)

                speed = None                               # mean corner displacement / frame interval
                if prev is not None and det["n_corners"] and t_cap > prev[0]:
                    _, i0, i1 = np.intersect1d(prev[1], det["ids"], return_indices=True)
                    if len(i0) >= 4:
                        speed = float(np.linalg.norm(det["corners"][i1] - prev[2][i0], axis=1).mean()
                                      / ((t_cap - prev[0]) / 1e6))
                prev = (t_cap, det["ids"], det["corners"]) if det["n_corners"] else None

                self.corners = (det["n_corners"], len(P0))
                gates, T_mean, stats = self._evaluate(cfg, role, det, pose, speed, t_cap, len(P0))
                ok = {g["name"]: g["ok"] for g in gates}
                base = ok["BOARD"] and ok["PNP"] and ok["CAM"] and ok["TRK"]
                manual, self._want_capture = self._want_capture, False
                target = cfg["verify_views"] if self.mode == "verify" else cfg["target_samples"][role]
                # a calibration run keeps collecting past the target; a check stops at its count
                room = self.mode != "verify" or len(self.samples) < target
                if base and (manual or (self.auto and ok["NEW"] and ok["ANGLE"] and room)):
                    self._add(color, det, pose, T_mean, stats, speed, t_cap)
                    flash_until = time.monotonic() + 0.35
                    n = len(self.samples)
                    if self.auto and (n % target == 0 if self.mode != "verify" else not manual and n >= target):
                        threading.Thread(target=self._finish, args=(gen,), daemon=True).start()
                elif manual:
                    self.message = "not taken: " + "; ".join(
                        f"{g['name']} {g['text']}" for g in gates if not g["ok"] and g["name"] != "NEW")
                self.gates = gates
                self._jpeg = self._overlay(color, det, gates, time.monotonic() < flash_until)
            except Exception as e:                 # a detector or solver hiccup must not kill the run
                self.message = f"frame skipped: {type(e).__name__}: {e}"
                time.sleep(0.05)

    def _evaluate(self, cfg, role, det, pose, speed, t_cap, n_total):
        gates = []
        need = max(H.MIN_CORNERS, math.ceil(cfg["min_frac"][role] * n_total))
        gates.append({"name": "BOARD", "ok": det["n_corners"] >= need,
                      "text": f"{det['n_corners']}/{n_total} corners (need {need})"})
        if pose is None:
            gates.append({"name": "PNP", "ok": False, "text": "no pose"})
        else:
            gates.append({"name": "PNP",
                          "ok": pose["err_px"] < cfg["max_reproj_px"] and pose["ambiguity"] >= cfg["min_ambiguity"],
                          "text": f"reproj {pose['err_px']:.2f} px · ambiguity ×{min(pose['ambiguity'], 99):.1f}"})
        gates.append({"name": "CAM", "ok": speed is not None and speed < cfg["still_px_s"],
                      "text": "–" if speed is None else f"{speed:.0f} px/s"})

        T_mean, stats = None, None
        # from before the frame was exposed until now: the tracker has to have
        # been still across the capture instant, whatever the two latencies are
        t_from = min(t_cap, now_us()) - int(cfg["window_s"] * 1e6)
        win = [s for s in list(self._trk) if s[0] >= t_from]
        valid = [s for s in win if s[1]]
        if not win:
            gates.append({"name": "TRK", "ok": False, "text": f"no data from {self.tracker}"})
        elif len(valid) < len(win) or len(valid) < 8:
            gates.append({"name": "TRK", "ok": False, "text": f"valid {len(valid)}/{len(win)} in window"})
        elif valid[-1][0] - valid[0][0] < 0.7 * cfg["window_s"] * 1e6:
            gates.append({"name": "TRK", "ok": False, "text": "window not full yet"})
        else:
            T, dev_mm, dev_deg = H.window_pose([(s[2], s[3]) for s in valid])
            still = dev_mm < cfg["still_mm"] and dev_deg < cfg["still_deg"]
            gates.append({"name": "TRK", "ok": still,
                          "text": f"{dev_mm:.2f} mm · {dev_deg:.2f}° over {len(valid)} poses"})
            if still:
                T_mean, stats = T, {"n": len(valid), "pos_dev_mm": dev_mm, "rot_dev_deg": dev_deg,
                                    "span_s": (valid[-1][0] - valid[0][0]) / 1e6}
        if T_mean is None:
            gates.append({"name": "NEW", "ok": False, "text": "–"})
        else:
            new = all(H.rot_deg(T_mean[:3, :3], np.asarray(s["T_world_tracker"])[:3, :3]) > cfg["min_rot_deg"]
                      or np.linalg.norm(T_mean[:3, 3] - np.asarray(s["T_world_tracker"])[:3, 3]) > cfg["min_trans_m"]
                      for s in self.samples)
            gates.append({"name": "NEW", "ok": new, "text": "new pose" if new else "too close to a kept sample"})
        if self.mode == "verify" or not cfg.get("angle_mix", False):
            gates.append({"name": "ANGLE", "ok": True, "text": "off"})
        elif pose is None:
            gates.append({"name": "ANGLE", "ok": False, "text": "–"})
        else:
            cands, ang = self._bins(pose["rvec"])
            quota = angle_quota(cfg["target_samples"][role])
            counts = self._bin_counts()
            b = assign_bin(cands, counts, quota)
            have, need = counts.get(b, 0), quota[b]
            gates.append({"name": "ANGLE", "ok": have < need, "bin": b,
                          "text": f"{b.replace('_', ' ')} {ang:.0f}° · {have}/{need}" + ("" if have < need else " full")})
        return gates, T_mean, stats

    def _bins(self, rvec) -> tuple[list[str], float]:
        ref = self.samples[0]["rvec_cam_board"] if self.samples else None
        if ref is None:
            return ["straight"], 0.0
        return angle_bins(ref, rvec, CFG.get("camcal").get("angle_min_deg", 15.0))

    def _bin(self, rvec) -> tuple[str, float]:
        """The bin a new pose goes into: its best-fitting candidate that still has room."""
        cands, ang = self._bins(rvec)
        quota = angle_quota(CFG.get("camcal")["target_samples"][self.role])
        return assign_bin(cands, self._bin_counts(), quota), ang

    def _bin_counts(self) -> dict:
        """Kept samples per bin, against the current first sample (dropping it re-bins the rest).
        Samples are placed in capture order, each into its first candidate that still had room,
        the same rule that let it in."""
        out = {b: 0 for b in ANGLE_BINS}
        quota = angle_quota(CFG.get("camcal")["target_samples"][self.role]) if self.role else None
        for s in self.samples:
            cands, _ = self._bins(s["rvec_cam_board"])
            out[assign_bin(cands, out, quota) if quota else cands[0]] += 1
        return out

    def _add(self, color, det, pose, T_mean, stats, speed, t_cap) -> None:
        with self._lock:
            idx = (self.samples[-1]["idx"] + 1) if self.samples else 0
            rec = {"idx": idx, "t_us": int(t_cap), "image": f"img_{idx:03d}.png",
                   "T_world_tracker": T_mean.tolist(), "tracker_window": stats,
                   "ids": det["ids"].tolist(), "corners_px": det["corners"].round(3).tolist(),
                   "n_corners": det["n_corners"],
                   "rvec_cam_board": pose["rvec"].tolist(), "tvec_cam_board": pose["tvec"].tolist(),
                   "reproj_err_px": pose["err_px"], "pnp_ambiguity": min(pose["ambiguity"], 1e6),
                   "cam_speed_px_s": speed, "angle_bin": self._bin(pose["rvec"])[0]}
            first = not self.samples
            self.samples.append(rec)
            self.dir.mkdir(parents=True, exist_ok=True)
            if first:
                (self.dir / "meta.json").write_text(json.dumps(self._meta(), indent=1))
            cv2.imwrite(str(self.dir / rec["image"]), color)
            with open(self.dir / "samples.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.message = (f"sample #{idx}: {det['n_corners']} corners, reproj {pose['err_px']:.2f} px, "
                            f"tracker still to {stats['pos_dev_mm']:.2f} mm / {stats['rot_dev_deg']:.2f}°")

    def _finish(self, gen: int) -> None:
        """Another full batch of samples came in on auto: solve it and leave the
        run open. Whether to store that answer is the operator's call — the page
        offers it as a button — so nothing is applied or closed here. A check
        run has nothing to store and simply ends."""
        try:
            res = self.solve()
            if self._gen != gen:
                return
            if res["kind"] == "solve":
                n = res["n_samples"]
                self.message = (f"{n} samples solved — save this result, or keep collecting "
                                f"(solved again at {n + self._target()})")
                return
            self.stop()
        except Exception as e:                              # noqa: BLE001 — report, keep the run open
            self.message = f"solve failed: {type(e).__name__}: {e}"

    def _meta(self) -> dict:
        return {"schema": "camcal_meta/v1", "role": self.role, "mode": self.mode,
                "t_open_us": self.started_us, "tracker_serial": self.tracker,
                "camera_serial": self.camera_serial, "intrinsics": self.intr,
                "board": CFG.get("camcal")["board"], "mock": self.mock,
                "universe": CFG.get("station")["universe"]}

    def _rewrite(self) -> None:
        if self.dir and self.dir.exists():
            (self.dir / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in self.samples))

    def _overlay(self, color, det, gates, flash) -> bytes | None:
        img = color.copy()
        if det["n_corners"]:
            for (u, v) in det["corners"]:
                cv2.circle(img, (int(round(u)), int(round(v))), max(3, img.shape[1] // 320), _OK, -1)
        scale = min(1.0, 960.0 / img.shape[1])
        if scale < 1.0:
            img = cv2.resize(img, (960, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
        if flash:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), _OK, 14)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return bytes(buf) if ok else None

    def jpeg(self) -> bytes | None:
        return self._jpeg

    # ------------------------------------------------------------- solve / apply
    def solve(self, exclude=(), use_scale: bool = False) -> dict:
        with self._lock:
            if not self.active:
                raise RuntimeError("no calibration run is open")
            raw, intr, role, mode = list(self.samples), dict(self.intr), self.role, self.mode
            self.solving = True
        cfg = CFG.get("camcal")
        try:
            if mode == "verify":
                res = _solver("verify", raw=raw, X=cfg["extrinsics"][role]["T_tracker_cam"],
                              intr=intr, spec=cfg["board"])
                res["kind"] = "verify"
            else:
                res = _solver("solve", raw=raw, intr=intr, spec=cfg["board"], exclude=list(exclude),
                              use_scale=use_scale, sig=cfg["sigma"])
                res["kind"] = "solve"
                if self._rig is not None:              # mock only: how far from the hidden truth
                    X = np.asarray(res["T_tracker_cam"])
                    res["mock_truth_error"] = {
                        "trans_mm": float(np.linalg.norm(X[:3, 3] - self._rig.X[:3, 3]) * 1000),
                        "rot_deg": H.rot_deg(X[:3, :3], self._rig.X[:3, :3])}
            hw, hh = intr["width"] / (2 * intr["fx"]), intr["height"] / (2 * intr["fy"])
            res["fov_deg"] = [round(2 * math.degrees(math.atan(hw)), 1), round(2 * math.degrees(math.atan(hh)), 1)]
            res["applied"] = False
            res.update(role=role, t_us=now_us(), tracker_serial=self.tracker, solved_idx=[r["idx"] for r in raw],
                       camera_serial=self.camera_serial, dir=str(self.dir),
                       resolution=[intr["width"], intr["height"]])
            if self.dir and self.dir.exists():
                (self.dir / "result.json").write_text(json.dumps(res, indent=1))
            with self._lock:
                self.result = self.last = res
                self.message = "solved" if mode == "calibrate" else "verified"
            return res
        finally:
            self.solving = False

    def _target(self) -> int:
        return int(CFG.get("camcal")["target_samples"][self.role])

    def apply(self) -> dict:
        with self._lock:
            # with no run open, the last solve of any run can still be saved
            res = self.result or (self.last if self.role is None else None)
        if not res or res.get("kind") != "solve":
            raise RuntimeError("solve first — there is no result to apply")
        # the role comes from the result, not from self.role: the run may have been
        # closed since, and self.role is None then (it used to store `extrinsics[None]`)
        role = res.get("role")
        if role not in CAMERA_ROLES:
            raise RuntimeError(f"the result does not belong to a camera role ({role})")
        # a one-axis ("degenerate") set is stored too when the operator asks for it; the flag
        # goes into the entry so the record says what it was solved from
        keep = ("degenerate", "T_tracker_cam", "pos_m", "quat_xyzw", "t_us", "n_samples", "tracker_serial",
                "camera_serial", "resolution", "dir", "reproj_px", "tracker_correction",
                "pairwise_rot_deg", "axis_coverage", "square_length_m", "leave_one_out", "fov_deg")
        entry = {k: res[k] for k in keep}
        entry["reproj_px"] = {k: v for k, v in res["reproj_px"].items() if k != "per_sample"}
        entry["date"] = datetime.fromtimestamp(res["t_us"] / 1e6).strftime("%Y-%m-%d %H:%M:%S")
        cfg = CFG.get("camcal")
        cfg["extrinsics"][role] = entry                 # replace whole: no merging with the old one
        CFG.replace("camcal", cfg)
        with self._lock:
            res["applied"] = True
            self.message = f"applied to {role}"
        return self.status()

    # ------------------------------------------------------------- status
    def status(self) -> dict:
        cfg = CFG.get("camcal")
        st_cfg = CFG.get("station")
        roles = {}
        for r in CAMERA_ROLES:
            cam = self.cams.cams.get(r)
            e = cfg["extrinsics"].get(r)
            serial = st_cfg["trackers"].get(CAMERA_TRACKER[r])
            stale = None
            if e:
                if cam is not None and e.get("camera_serial") != cam.serial:
                    stale = f"was calibrated with camera {e.get('camera_serial')}, now {cam.serial}"
                elif e.get("tracker_serial") != serial:
                    stale = f"was calibrated with tracker {e.get('tracker_serial')}, now {serial or 'none'}"
            roles[r] = {"camera_online": cam is not None, "camera": getattr(cam, "name", None),
                        "tracker_key": CAMERA_TRACKER[r], "tracker": serial,
                        "target": cfg["target_samples"][r], "extrinsic": e, "stale": stale}
        with self._lock:
            poses = [np.asarray(s["T_world_tracker"]) for s in self.samples]
            run = None
            if self.active:
                view = None
                if self.samples:
                    K, _ = H.camera_matrix(self.intr)
                    view = H.view_coverage(
                        [{"T_cam_board": H.rvec_to_T(s["rvec_cam_board"], s["tvec_cam_board"])}
                         for s in self.samples], K, self.intr["width"], self.intr["height"],
                        H.board_center(cfg["board"]))
                run = {"role": self.role, "mode": self.mode, "auto": self.auto,
                       "n": len(self.samples), "corners": list(self.corners),
                       "target": cfg["verify_views"] if self.mode == "verify" else cfg["target_samples"][self.role],
                       "gates": self.gates, "message": self.message, "note": self.note,
                       "tracker": self.tracker, "dir": str(self.dir), "solving": self.solving,
                       "pairwise_rot_deg": H.pairwise_rot(poses), "view_coverage": view,
                       "angles": None if self.mode == "verify" or not cfg.get("angle_mix", False) else {
                           "have": self._bin_counts(), "need": angle_quota(cfg["target_samples"][self.role]),
                           "current": next((g.get("bin") for g in self.gates if g["name"] == "ANGLE"), None),
                           "min_deg": cfg.get("angle_min_deg", 15.0)},
                       "samples": [{"idx": s["idx"], "n_corners": s["n_corners"],
                                    "reproj_err_px": round(s["reproj_err_px"], 2)} for s in self.samples],
                       "intrinsics": {k: self.intr.get(k) for k in ("width", "height", "fx", "fy", "model", "coeffs")},
                       "result": self.result,
                       # samples were added or dropped since: the result is of an older set
                       "result_stale": bool(self.result) and
                       self.result.get("solved_idx") != [s["idx"] for s in self.samples]}
        return {"active": self.active, "run": run, "last": self.last, "roles": roles, "mock": self.mock,
                "board": {**cfg["board"], "square_mm": round(H.square_m(cfg["board"]) * 1000, 3)},
                "gate_names": list(GATES)}
