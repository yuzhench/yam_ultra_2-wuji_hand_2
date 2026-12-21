"""Speed profile of a planned motion: how fast to go along a path that is already decided.

MoveIt's TOTG adapter gives a profile that respects speed and acceleration but switches acceleration instantly. Its own
jerk smoothing (AddRuckigTrajectorySmoothing) went up to 1.9x over the acceleration limit in our measurement, so it is not
used. Here the progress along the path is averaged over a short time window, which makes the acceleration change gradually,
and the result is then measured: if any joint is over any limit, the whole motion is slowed down by exactly that much.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

HARD_VELOCITY = np.array([1.5, 1.5, 1.5, 2.0, 2.0, 2.0])          # rad/s     nobody can go above these
HARD_ACCELERATION = np.array([6.0, 6.0, 6.0, 10.0, 10.0, 10.0])   # rad/s^2
JERK = np.array([80.0, 80.0, 80.0, 120.0, 120.0, 120.0])          # rad/s^3
DEFAULT_VELOCITY, DEFAULT_ACCELERATION = 1.0, 3.0
WINDOW_S, DT = 0.16, 0.01


def limits(value, default, hard, name):
    """None / empty -> default; one number -> all joints; six numbers -> per joint. Never above the hard limit."""
    v = np.atleast_1d(np.asarray(default if value is None or np.size(value) == 0 else value, float))
    if v.size not in (1, 6) or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError(f"{name} must be 1 or 6 positive numbers")
    return np.minimum(np.broadcast_to(v, 6), hard)


def retime(t, q, velocity, acceleration, jerk=JERK, hand=None, hand_speed=0.0, speedup=1.0):
    """(t, q) as planned -> (t, q, qd, qdd) every 10 ms. speedup: the plan was timed this much slower on purpose.
    hand(q) -> position, only needed for hand_speed (m/s)."""
    t, q = np.asarray(t, float) / speedup, np.asarray(q, float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(s) > 1e-7])
    if keep.sum() < 2:
        return np.array([0.0, DT]), np.stack([q[0], q[-1]]), np.zeros((2, q.shape[1])), np.zeros((2, q.shape[1]))
    s, qk, tk = s[keep], q[keep], t[keep]
    qk[-1], s_end = q[-1], s[-1]
    path = CubicSpline(s, qk) if len(s) > 3 else (lambda x: np.stack([np.interp(x, s, qk[:, j]) for j in range(q.shape[1])], 1))
    fine = 0.001
    g = np.arange(-WINDOW_S, tk[-1] + WINDOW_S + fine, fine)
    prog = np.clip(PchipInterpolator(tk, s)(np.clip(g, tk[0], tk[-1])), 0, s_end)
    for w in (WINDOW_S * 0.6, WINDOW_S * 0.4):                     # two averages: the jerk itself has no jumps either
        n = max(3, int(w / fine) | 1)
        prog = np.convolve(np.pad(prog, n // 2, "edge"), np.ones(n) / n, "valid")
    a, b = np.argmax(prog > 1e-6 * s_end), len(prog) - np.argmax(prog[::-1] < (1 - 1e-6) * s_end)
    prog = prog[max(a - 1, 0):b + 1]; prog[0], prog[-1] = 0.0, s_end
    x = path(prog)
    d1 = np.gradient(x, fine, axis=0); d2 = np.gradient(d1, fine, axis=0)
    c = np.diff(np.pad(x[::10], ((3, 3), (0, 0)), "edge"), axis=0) / DT           # measured in 10 ms steps, as it is sent;
    c2 = np.diff(c, axis=0) / DT; c3 = np.diff(c2, axis=0) / DT                   # 1 ms differences would only show rounding noise
    k = max((np.abs(c) / velocity).max(), np.sqrt((np.abs(c2) / acceleration).max()), np.cbrt((np.abs(c3) / jerk).max())) * 1.01
    if hand is not None and hand_speed > 0:
        step = max(1, len(x) // 80)
        p = np.array([hand(v) for v in x[::step]])
        k = max(k, np.linalg.norm(np.diff(p, axis=0), axis=1).max() / (step * fine) / hand_speed)
    T = np.arange(len(x)) * fine * k                               # k < 1 speeds up until the first limit is reached
    n = max(2, int(np.ceil(T[-1] / DT)) + 1); out = np.linspace(0, T[-1], n)
    f = lambda y: np.stack([np.interp(out, T, y[:, j]) for j in range(y.shape[1])], 1)
    v, c = f(d1 / k), f(d2 / k**2)
    v[0] = v[-1] = c[0] = c[-1] = 0
    return out, f(x), v, c


class HandFK:
    """Position of the palm from the robot description, for one arm."""

    def __init__(self, urdf, side):
        import xml.etree.ElementTree as E
        from scipy.spatial.transform import Rotation as R
        self.R, joints = R, {j.find("child").get("link"): j for j in E.fromstring(urdf).findall("joint")}
        self.chain, link = [], f"{side}_palm"
        while link in joints:
            j = joints[link]; o = j.find("origin"); get = lambda k: [float(v) for v in (o.get(k) if o is not None and o.get(k) else "0 0 0").split()]
            T = np.eye(4); T[:3, :3], T[:3, 3] = R.from_euler("xyz", get("rpy")).as_matrix(), get("xyz")
            self.chain.insert(0, (T, None if j.get("type") == "fixed" else np.array([float(v) for v in j.find("axis").get("xyz").split()])))
            link = j.find("parent").get("link")

    def __call__(self, q):
        T, i = np.eye(4), 0
        for M, axis in self.chain:
            T = T @ M
            if axis is not None:
                T[:3, :3] = T[:3, :3] @ self.R.from_rotvec(axis * q[i]).as_matrix(); i += 1
        return T[:3, 3]
