"""Wuji Hand 2 helpers on top of the official wuji-sdk: joint order and limits, enabling, reading, fault watching.

Joint order (flat index 0..19) = thumb S1..S4, index S1..S4, middle, ring, pinky.
Positions are rad; effort is motor current in A (NOT N*m); effort hard max 2.0 A.
"""
from __future__ import annotations

import math
import time

from wuji_sdk import DeviceType, JointCommand, SdkManager, WujiHand2  # noqa: F401 - DeviceType, SdkManager used by callers


N_JOINTS = 20


FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


JOINT_NAMES = [f"{f}_S{k}" for f in FINGERS for k in (1, 2, 3, 4)]


# Per-joint range in degrees from the official control guide (symmetric L/R).
_THUMB_LIM = [(-68, 74), (-85, 40), (-60, 90), (-60, 90)]


_FINGER_LIM = [(-60, 90), (-40, 40), (-60, 120), (-60, 90)]


JOINT_LIMITS_RAD = [
    (math.radians(lo), math.radians(hi))
    for lims in ([_THUMB_LIM] + [_FINGER_LIM] * 4)
    for lo, hi in lims
]


# Conservative gains from the official examples (2.publish.py / quick start).
DEFAULT_KP = 3.0


DEFAULT_KD = 0.05


DEFAULT_EFFORT_A = 1.5


def nid_to_index(nid: int) -> int:
    """Stream `nid` -> flat joint index 0..19. Raises on a tactile/unknown nid."""
    fn = getattr(WujiHand2, "nid_to_joint_index", None)  # sdk >= 2026.9.22
    if fn is not None:
        return int(fn(nid))
    bus, node = divmod(int(nid) - 1, 5)  # 5 slots per bus, 5th = tactile
    if 0 <= bus < 5 and 0 <= node < 4:
        return bus * 4 + node
    raise ValueError(f"nid {nid} is not a finger joint")


def frame_positions(frame):
    """JointStateFrame -> list of 20 positions, or None if any joint is missing."""
    if frame is None or not frame.joints:
        return None
    q = [None] * N_JOINTS
    for e in frame.joints:
        try:
            i = nid_to_index(e.nid)
        except Exception:
            return None
        if q[i] is not None or e.position is None:
            return None
        q[i] = float(e.position)
    return None if any(v is None for v in q) else q


def drain_latest(sub):
    """Return the newest queued frame (recv() yields oldest first), or None."""
    latest = None
    while True:
        f = sub.recv()
        if f is None:
            return latest
        latest = f


def check_ready(hand, timeout=3.0):
    """All 20 joints online and no active error code. Raises otherwise."""
    n = int(hand.online_joints_count().get())
    if n != N_JOINTS:
        raise RuntimeError(f"only {n}/{N_JOINTS} joints online — fix before moving anything")
    sub = hand.joint_diagnostics().subscribe()
    try:
        deadline = time.monotonic() + timeout
        frame = None
        while time.monotonic() < deadline and frame is None:
            frame = drain_latest(sub)
            if frame is None:
                time.sleep(0.05)
        if frame is None:
            raise RuntimeError("no joint_diagnostics frame received")
        faults = [(e.nid, e.error_code_current) for e in frame.joints if e.error_code_current]
        if faults:
            lines = [f"  nid {nid}: {describe(code)}" for nid, code in faults]
            raise RuntimeError("active joint faults:\n" + "\n".join(lines))
    finally:
        sub.close()


def enable_and_wait(hand, kp=DEFAULT_KP, kd=DEFAULT_KD, effort_a=DEFAULT_EFFORT_A, timeout=5.0):
    """Set gains, enable all joints, block until all 20 report Enabled (ext_state==2)."""
    hand.effort_limit().set(float(effort_a))
    hand.mit_params().set((float(kp), float(kd)))
    hand.enable()
    sub = hand.joint_diagnostics().subscribe()
    try:
        deadline = time.monotonic() + timeout
        seen = enabled = 0
        while time.monotonic() < deadline:
            time.sleep(0.1)
            frame = drain_latest(sub)
            if frame is None:
                continue
            seen = len(frame.joints)
            enabled = sum(1 for e in frame.joints if e.status_word.ext_state == 2)
            if seen == N_JOINTS and enabled == N_JOINTS:
                return
        raise TimeoutError(f"enable timeout: {enabled}/{seen} enabled (need {N_JOINTS}/{N_JOINTS})")
    finally:
        sub.close()


def read_pose(hand, timeout=2.0):
    """One complete joint_states frame -> 20 positions (rad)."""
    sub = hand.joint_states().subscribe()
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            q = frame_positions(drain_latest(sub))
            if q is not None:
                return q
            time.sleep(0.005)
        raise TimeoutError("no complete joint_states frame")
    finally:
        sub.close()


WARNING_SEVERITIES = {"Warning", "Info"}


def is_warning(code) -> bool:
    """Vendor error codes carry a severity; 'Warning' ones (e.g. code 7 Stall:
    motor at low speed with high current, expected while pressing on an object)
    auto-clear and must not abort a grasp. Anything else (ImmediateStop, ...) does."""
    d = describe(code)
    return str(d.get("severity", "")) in WARNING_SEVERITIES


class FaultWatch:
    """Keep a diagnostics subscription open; poll() returns active *fatal* faults.
    Warning-severity codes are collected in .warnings (nid, code, name) instead."""

    def __init__(self, hand):
        self._sub = hand.joint_diagnostics().subscribe()
        self.warnings = {}

    def poll(self):
        frame = drain_latest(self._sub)
        if frame is None:
            return []
        fatal = []
        for e in frame.joints:
            code = e.error_code_current
            if not code:
                continue
            if is_warning(code):
                self.warnings[e.nid] = (code, describe(code).get("name"))
            else:
                fatal.append((e.nid, code))
        return fatal

    def close(self):
        try:
            self._sub.close()
        except Exception:
            pass


def send(pub, q):
    pub.send([JointCommand(float(p), 0.0, 0.0) for p in q])


def describe(code):
    try:
        d = WujiHand2.describe_error(code)
    except Exception:
        d = None
    return d if d else {"name": f"code {code}"}
