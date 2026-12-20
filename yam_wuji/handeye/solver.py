"""Camera ↔ Vive-tracker extrinsic (eye-in-hand, board fixed on the table).

Pure maths: board detection, single-view pose, the hand-eye solve and its
quality checks. No devices, no threads — `camcal.py` feeds it samples.

Frames:  W = Lighthouse world    T = tracker body
         C = camera colour optical frame (z forward, x right, y down)
         B = calibration board
`T_a_b` maps points in b to a (= the pose of b in a).

Each sample i gives  T_world_tracker(i)  and the board as the camera saw it.
With the board fixed in the world and the camera rigid on the tracker:

    T_world_tracker(i) · X = Z · T_board_cam(i)
    X = T_tracker_cam   what we want (independent of the world origin)
    Z = T_world_board   solved along the way

1. Start: Shah's closed-form Kronecker-SVD solution.
2. Refine: joint least squares over X, Z and a 6-DoF correction δ_i to every
   tracker reading, with residuals
       [corner pixels / σ_px,  δ_i rotation / σ_deg,  δ_i translation / σ_mm].
   Minimising pixels alone assumes the tracker is exact; the tracker's
   rotation noise times the camera-to-board lever arm then gets absorbed into
   X. On synthetic data with 1 mm / 0.2° tracker noise that gave 0.67° error in
   X against 0.06° for the joint form (and 0.08° for the closed form alone).

What the numbers cannot tell you: a degenerate set — rotation about one axis
only — reprojects just as well as a good one while X is off by tens of cm.
That is why `solve` reports rotation-axis and image coverage separately, and
flags them instead of the residual.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

MIN_CORNERS = 6                                   # fewer than this: no single-view pose
SIGMA = {"px": 0.3, "mm": 1.0, "deg": 0.1}        # corner noise, tracker position / rotation error


# ----------------------------------------------------------------- board
def square_m(spec: dict) -> float:
    """Square size of the physical print: nominal × print_scale (measured / nominal)."""
    return spec["square_length_m"] * spec.get("print_scale", 1.0)


def make_board(spec: dict):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    k = spec.get("print_scale", 1.0)
    board = cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]),
                                   spec["square_length_m"] * k, spec["marker_length_m"] * k, d)
    if spec.get("legacy_pattern"):
        board.setLegacyPattern(True)
    return board


def board_points(board) -> np.ndarray:
    """All ChArUco corners in the board frame, (N, 3); row index = corner id."""
    return np.asarray(board.getChessboardCorners(), dtype=float).reshape(-1, 3)


def detect(detector, img) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    cc, ci, mc, mi = detector.detectBoard(gray)
    n = 0 if ci is None else len(ci)
    return {"n_corners": n, "n_markers": 0 if mi is None else len(mi),
            "ids": None if n == 0 else ci.ravel().astype(int),
            "corners": None if n == 0 else cc.reshape(-1, 2).astype(float)}


def board_pose(P_board: np.ndarray, ids, corners, K, dist) -> dict | None:
    """Camera ← board from one view: {rvec, tvec, err_px, ambiguity}.

    A planar target has two candidate poses; seen head-on from far away their
    reprojection errors are close and the wrong one can win. IPPE returns
    both: `ambiguity` = error of the runner-up / error of the best."""
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    obj = np.ascontiguousarray(P_board[ids], dtype=np.float64)
    img = np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 1, 2)
    try:
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not n:
        return None
    errs = np.asarray(errs, dtype=float).ravel()
    ambiguity = float(errs[1] / max(errs[0], 1e-9)) if n > 1 else float("inf")
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvecs[0].copy(), tvecs[0].copy(),
                                  useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    return {"rvec": rvec.ravel(), "tvec": tvec.ravel(), "err_px": err, "ambiguity": ambiguity}


# ----------------------------------------------------------------- SE(3)
def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).ravel()
    return T


def inv_T(T) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rvec_to_T(rvec, tvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return make_T(R, tvec)


def rotvec(R) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(R, dtype=float))[0].ravel()


def rot_deg(Ra, Rb) -> float:
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def proj_so3(M) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def mat_to_quat_xyzw(R) -> list[float]:
    v = rotvec(R)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    q = np.append(v / a * np.sin(a / 2), np.cos(a / 2))
    return [float(x) for x in q]


def window_pose(samples) -> tuple[np.ndarray, float, float]:
    """[(pos (3,), rot (3,3)), …] over a short still window →
    (mean pose 4×4, worst position deviation mm, worst rotation deviation deg)."""
    P = np.array([s[0] for s in samples], dtype=float)
    Rs = np.array([s[1] for s in samples], dtype=float)
    p_mean, R_mean = P.mean(axis=0), proj_so3(Rs.sum(axis=0))
    dev_mm = float(np.linalg.norm(P - p_mean, axis=1).max() * 1000.0)
    dev_deg = max(rot_deg(R_mean, R) for R in Rs)
    return make_T(R_mean, p_mean), dev_mm, dev_deg


# ----------------------------------------------------------------- closed form
def shah(A, B) -> tuple[np.ndarray, np.ndarray]:
    """A_i X = Z B_i  →  (X, Z).   (Shah 2013)

    Rotation: min Σ‖R_A R_X − R_Z R_B‖ is the top singular pair of Σ R_B ⊗ R_A.
    Translation: R_A t_X − t_Z = R_Z t_B − t_A, linear least squares."""
    M = np.zeros((9, 9))
    for a, b in zip(A, B):
        M += np.kron(b[:3, :3], a[:3, :3])
    u, _, vt = np.linalg.svd(M)
    Rx = vt[0].reshape(3, 3, order="F")
    Rz = u[:, 0].reshape(3, 3, order="F")
    if np.linalg.det(Rx) < 0:
        Rx = -Rx
    if np.linalg.det(Rz) < 0:
        Rz = -Rz
    Rx, Rz = proj_so3(Rx), proj_so3(Rz)
    Aeq, rhs = [], []
    for a, b in zip(A, B):
        Aeq.append(np.hstack([a[:3, :3], -np.eye(3)]))
        rhs.append(Rz @ b[:3, 3] - a[:3, 3])
    sol = np.linalg.lstsq(np.vstack(Aeq), np.concatenate(rhs), rcond=None)[0]
    return make_T(Rx, sol[:3]), make_T(Rz, sol[3:])


def closed_form(samples):
    return shah([s["A"] for s in samples], [inv_T(s["T_cam_board"]) for s in samples])


# ----------------------------------------------------------------- joint refinement
def _pack(X, Z, n, scale=None):
    x = np.concatenate([rotvec(X[:3, :3]), X[:3, 3], rotvec(Z[:3, :3]), Z[:3, 3]])
    if scale is not None:
        x = np.append(x, scale)
    return np.concatenate([x, np.zeros(6 * n)])


def _unpack(x, n):
    """→ X, Z, board scale ratio, δ (n, 6). The length of x says whether the scale is free."""
    o = len(x) - 6 * n
    X, Z = rvec_to_T(x[0:3], x[3:6]), rvec_to_T(x[6:9], x[9:12])
    return X, Z, (float(x[12]) if o == 13 else 1.0), x[o:].reshape(n, 6)


def pixel_residuals(X, Z, s, D, samples, K, dist, P0) -> list[np.ndarray]:
    """Per-sample corner residuals. D=None: no tracker correction — the honest
    figure for held-out samples and for anything reported as "reprojection"."""
    Xi, out = inv_T(X), []
    for k, smp in enumerate(samples):
        A = smp["A"] if D is None else smp["A"] @ rvec_to_T(D[k, :3], D[k, 3:])
        T = Xi @ inv_T(A) @ Z                                        # predicted T_cam_board
        uv, _ = cv2.projectPoints(P0[smp["ids"]] * s, rotvec(T[:3, :3]), T[:3, 3], K, dist)
        out.append((uv.reshape(-1, 2) - smp["uv"]).ravel())
    return out


def _residuals(x, samples, K, dist, P0, sig):
    n = len(samples)
    X, Z, s, D = _unpack(x, n)
    px = np.concatenate(pixel_residuals(X, Z, s, D, samples, K, dist, P0)) / sig["px"]
    w = np.tile([1.0 / np.radians(sig["deg"])] * 3 + [1000.0 / sig["mm"]] * 3, n)
    return np.concatenate([px, D.ravel() * w])


def _sparsity(samples, o):
    n = len(samples)
    n_px = sum(2 * len(s["ids"]) for s in samples)
    J = lil_matrix((n_px + 6 * n, o + 6 * n), dtype=int)
    r = 0
    for k, smp in enumerate(samples):
        m = 2 * len(smp["ids"])
        J[r:r + m, :o] = 1
        J[r:r + m, o + 6 * k:o + 6 * k + 6] = 1
        r += m
    for j in range(6 * n):
        J[n_px + j, o + j] = 1
    return J


def refine(samples, K, dist, P0, X0, Z0, free_scale=False, sig=SIGMA):
    x0 = _pack(X0, Z0, len(samples), 1.0 if free_scale else None)
    return least_squares(_residuals, x0, args=(samples, K, dist, P0, sig), method="trf", x_scale="jac",
                         jac_sparsity=_sparsity(samples, 13 if free_scale else 12), max_nfev=100)


def px_rms_per_sample(X, Z, s, samples, K, dist, P0) -> np.ndarray:
    return np.array([float(np.sqrt((r.reshape(-1, 2) ** 2).sum(1).mean()))
                     for r in pixel_residuals(X, Z, s, None, samples, K, dist, P0)])


# ----------------------------------------------------------------- coverage
def pairwise_rot(Ts) -> tuple[float, float] | None:
    a = [rot_deg(Ti[:3, :3], Tj[:3, :3]) for Ti, Tj in itertools.combinations(Ts, 2)]
    return (float(np.median(a)), float(np.max(a))) if a else None


def rotation_coverage(samples) -> tuple[float, float, float, float]:
    """(median, max pairwise angle; axis coverage s2/s1, s3/s1).

    Stack every pairwise relative rotation as a rotation vector and take the
    SVD: rotating about one axis only gives s2 ≈ 0, and the component of X's
    translation along that axis is then unobservable."""
    Rs = [s["A"][:3, :3] for s in samples]
    V = np.array([rotvec(Ri.T @ Rj) for Ri, Rj in itertools.combinations(Rs, 2)])
    ang = np.degrees(np.linalg.norm(V, axis=1))
    sv = np.linalg.svd(V, compute_uv=False)
    s1 = max(float(sv[0]), 1e-12)
    return float(np.median(ang)), float(ang.max()), float(sv[1] / s1), float(sv[2] / s1)


def board_center(spec: dict) -> np.ndarray:
    return np.array([spec["squares_x"], spec["squares_y"], 0.0]) * square_m(spec) / 2


def view_coverage(samples, K, width, height, center) -> dict:
    """Where the board centre fell in the image (fractions of the frame) and how
    far away it was. A board that always sits in the middle at one distance
    leaves X's rotation nearly inseparable from its sideways translation."""
    c = np.array([s["T_cam_board"][:3, :3] @ center + s["T_cam_board"][:3, 3] for s in samples])
    u = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]) / width
    v = (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]) / height
    d = np.linalg.norm(c, axis=1)
    return {"u": [float(u.min()), float(u.max())], "v": [float(v.min()), float(v.max())],
            "dist_m": [float(d.min()), float(d.max())]}


# ----------------------------------------------------------------- solve / verify
def _prep(raw: list[dict]) -> list[dict]:
    """Stored sample records → what the solver consumes."""
    return [{"idx": r["idx"], "A": np.array(r["T_world_tracker"], dtype=float),
             "T_cam_board": rvec_to_T(r["rvec_cam_board"], r["tvec_cam_board"]),
             "ids": np.array(r["ids"], dtype=int), "uv": np.array(r["corners_px"], dtype=float)}
            for r in raw]


def camera_matrix(intr: dict) -> tuple[np.ndarray, np.ndarray]:
    K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1.0]])
    return K, np.array(intr.get("coeffs") or [0.0] * 5, dtype=float)


def solve(raw: list[dict], intr: dict, spec: dict, exclude=(), use_scale=False,
          sig: dict = SIGMA, loo: bool = True) -> dict:
    samples = _prep([r for r in raw if r["idx"] not in set(exclude)])
    n = len(samples)
    if n < 6:
        raise ValueError(f"only {n} usable samples — need at least 6, 20 or more recommended")
    K, dist = camera_matrix(intr)
    P0 = board_points(make_board(spec))

    X0, Z0 = closed_form(samples)
    sol = refine(samples, K, dist, P0, X0, Z0, False, sig)
    sol_s = refine(samples, K, dist, P0, X0, Z0, True, sig)
    X, Z, s, D = _unpack((sol_s if use_scale else sol).x, n)

    px = px_rms_per_sample(X, Z, s, samples, K, dist, P0)
    d_deg = np.degrees(np.linalg.norm(D[:, :3], axis=1))
    d_mm = np.linalg.norm(D[:, 3:], axis=1) * 1000
    med_ang, max_ang, ax2, ax3 = rotation_coverage(samples)
    view = view_coverage(samples, K, intr["width"], intr["height"], board_center(spec))
    sq0 = square_m(spec)
    sq_free = sq0 * _unpack(sol_s.x, n)[2]
    degenerate = ax2 < 0.3

    warnings = []
    if degenerate:
        warnings.append("The rotations are almost all about one axis — the result is NOT trustworthy, "
                        "however small the residuals are. Add poses tilted about a second axis.")
    if max(view["u"][1] - view["u"][0], view["v"][1] - view["v"][0]) < 0.3:
        warnings.append("The board stayed near one spot of the image — rotation accuracy suffers. "
                        "Add poses with the board near the edges and corners, close and far.")
    if abs(sq_free / sq0 - 1) > 0.01 and not degenerate:
        warnings.append(f"The data fit a square of {sq_free * 1000:.2f} mm, the board is configured as "
                        f"{sq0 * 1000:.2f} mm ({(sq_free / sq0 - 1) * 100:+.1f} %). Measure the print and "
                        f"correct print_scale, or solve with the scale free.")
    suspects = [{"idx": samples[i]["idx"], "px": round(float(px[i]), 2)}
                for i in range(n) if px[i] > max(3 * np.median(px), 1.0)]
    if suspects:
        warnings.append("Samples that reproject far worse than the rest: "
                        + ", ".join(f"#{b['idx']} ({b['px']} px)" for b in suspects)
                        + " — exclude them and solve again to compare.")

    loo_res = None
    if loo and not degenerate and n >= 8:
        dp, dr = [], []
        for k in range(n):
            sub = samples[:k] + samples[k + 1:]
            Xk = _unpack(refine(sub, K, dist, P0, X, Z, use_scale, sig).x, n - 1)[0]
            dp.append(np.linalg.norm(Xk[:3, 3] - X[:3, 3]) * 1000)
            dr.append(rot_deg(Xk[:3, :3], X[:3, :3]))
        loo_res = {"trans_mm_max": float(np.max(dp)), "rot_deg_max": float(np.max(dr)),
                   "most_influential_idx": int(samples[int(np.argmax(dp))]["idx"])}

    return {
        "T_tracker_cam": X.tolist(),
        "pos_m": X[:3, 3].tolist(), "quat_xyzw": mat_to_quat_xyzw(X[:3, :3]),
        "T_world_board": Z.tolist(),
        "n_samples": n, "excluded_idx": sorted(exclude), "sigma": dict(sig),
        "closed_form_delta": {"trans_mm": float(np.linalg.norm(X0[:3, 3] - X[:3, 3]) * 1000),
                              "rot_deg": rot_deg(X0[:3, :3], X[:3, :3])},
        "reproj_px": {"median": float(np.median(px)), "max": float(px.max()),
                      "per_sample": {int(samples[i]["idx"]): round(float(px[i]), 3) for i in range(n)}},
        "tracker_correction": {"deg_median": float(np.median(d_deg)), "deg_max": float(d_deg.max()),
                               "mm_median": float(np.median(d_mm)), "mm_max": float(d_mm.max())},
        "pairwise_rot_deg": {"median": med_ang, "max": max_ang},
        "axis_coverage": [ax2, ax3], "view_coverage": view,
        "square_length_m": {"configured": sq0, "free_fit": sq_free, "used": sq0 * s},
        "scale_free": bool(use_scale), "degenerate": bool(degenerate),
        "leave_one_out": loo_res, "suspects": suspects, "warnings": warnings,
    }


def verify(raw: list[dict], X, intr: dict, spec: dict) -> dict:
    """Check an existing X against a few fresh views, without re-solving it.

    The board has not moved between the views, so  T_world_tracker(i)·X·T_cam_board(i)
    must come out the same every time. The spread is what a loosened mount
    shows up as. Also reports reprojection with the board pose fitted to these
    views (X held fixed)."""
    samples = _prep(raw)
    if len(samples) < 3:
        raise ValueError(f"only {len(samples)} views — need at least 3")
    X = np.asarray(X, dtype=float)
    K, dist = camera_matrix(intr)
    P0 = board_points(make_board(spec))
    Zs = [s["A"] @ X @ s["T_cam_board"] for s in samples]
    p = np.array([z[:3, 3] for z in Zs])
    Zm = make_T(proj_so3(np.sum([z[:3, :3] for z in Zs], axis=0)), p.mean(axis=0))
    d_mm = np.linalg.norm(p - Zm[:3, 3], axis=1) * 1000
    d_deg = np.array([rot_deg(z[:3, :3], Zm[:3, :3]) for z in Zs])
    px = px_rms_per_sample(X, Zm, 1.0, samples, K, dist, P0)
    return {"n_views": len(samples),
            "board_spread_mm": {"median": float(np.median(d_mm)), "max": float(d_mm.max())},
            "board_spread_deg": {"median": float(np.median(d_deg)), "max": float(d_deg.max())},
            "reproj_px": {"median": float(np.median(px)), "max": float(px.max())},
            "pairwise_rot_deg": dict(zip(("median", "max"), pairwise_rot([s["A"] for s in samples]) or (0.0, 0.0)))}


# ----------------------------------------------------------------- worker process
# `python -m handeye.solver` reads {"op": "solve"|"verify", "args": {...}} on
# stdin and writes the result as JSON. The server runs the solve this way: it
# is seconds of CPU-bound Python, and inside the server it would share the GIL
# with every capture thread (measured: 20 s there against 3 s on its own).
if __name__ == "__main__":
    import json
    import sys

    req = json.load(sys.stdin)
    try:
        out = {"ok": True, "result": {"solve": solve, "verify": verify}[req["op"]](**req["args"])}
    except ValueError as e:
        out = {"ok": False, "error": str(e)}
    json.dump(out, sys.stdout)
