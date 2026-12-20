"""Settings of the hand-eye calibration: board, sampling gates, and the camera roles of the arm setup.

The "tracker" of every role is an arm.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent            # yam_wuji: the solver runs as `python -m handeye.solver` from here
SIM = os.environ.get("HANDEYE_SIM") == "1"                # simulated runs never touch the real results
CONFIG_PATH = Path(__file__).resolve().parent / ("config.sim.json" if SIM else "config.json")
DATA_ROOT = Path.home() / "yam_handeye_data" / ("sim" if SIM else "")

# wrist_*: camera on the arm, board on the table.   fixed_*: camera on a stand, board on the arm's end.
CAMERA_ROLES = ("wrist_right", "wrist_left", "fixed_1", "fixed_2")
CAMERA_TRACKER = {r: r for r in CAMERA_ROLES}

DEFAULTS = {
    "station": {"trackers": {"wrist_right": "arm_right", "wrist_left": "arm_left", "fixed_1": "arm_right", "fixed_2": "arm_right"},
                "universe": "arm base"},
    "camcal": {
        "board": {"dictionary": "DICT_APRILTAG_36h11", "squares_x": 6, "squares_y": 6, "square_length_m": 0.031,
                  "marker_length_m": 0.021, "print_scale": 0.97, "legacy_pattern": False},
        "target_samples": {"wrist_right": 20, "wrist_left": 20, "fixed_1": 30, "fixed_2": 30},
        "min_frac": {r: 0.9 for r in CAMERA_ROLES},
        "max_reproj_px": 1.0, "min_ambiguity": 2.0, "still_px_s": 80.0, "window_s": 0.3, "still_mm": 5.0, "still_deg": 1.0,
        "min_rot_deg": 10.0, "min_trans_m": 0.08, "angle_min_deg": 15.0, "angle_mix": False, "verify_views": 6,
        "sigma": {"px": 0.3, "mm": 1.0, "deg": 0.1},
        "extrinsics": {r: None for r in CAMERA_ROLES},
    },
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class Config:
    def __init__(self):
        self._lock = threading.Lock()
        self.data = _merge(DEFAULTS, json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {})

    def get(self, section):
        with self._lock:
            return copy.deepcopy(self.data[section])

    def replace(self, section, value):
        with self._lock:
            self.data[section] = copy.deepcopy(value)
            CONFIG_PATH.write_text(json.dumps(self.data, indent=2))
            return copy.deepcopy(value)


CFG = Config()
