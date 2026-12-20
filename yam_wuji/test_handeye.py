"""Whole calibration in simulation, no window:  HANDEYE_SIM=1 python test_handeye.py wrist_right|fixed_1"""
import sys, time
import numpy as np
import handeye_io as io
from handeye import solver as H
from handeye.camcal import CamCal
from handeye.config import CFG, SIM

assert SIM, "set HANDEYE_SIM=1"
role = sys.argv[1]
rig = io.SimRig(role, CFG.get("camcal")["board"]); rig.start()
st = io.ArmStation(role, CFG.get("station")["trackers"][role], rig); st.start()
cal = CamCal(io.Cams(role, rig), lambda: st); time.sleep(0.5); cal.start(role)
t0 = time.time()
while (cal.result is None) and time.time() - t0 < 170:
    time.sleep(0.3)
r = cal.result
assert r, (cal.message, cal.gates)
X = np.array(r["T_tracker_cam"])
mm, deg = np.linalg.norm(X[:3, 3] - rig.X[:3, 3]) * 1000, H.rot_deg(X[:3, :3], rig.X[:3, :3])
print(f"{role}: {r['n_samples']} samples, {time.time()-t0:.0f} s | error {mm:.2f} mm / {deg:.3f} deg | reprojection {r['reproj_px']['median']:.2f} px | axis coverage {r['axis_coverage'][0]:.2f} | warnings {r['warnings']}")
assert mm < 2 and deg < 0.2 and not r["degenerate"]
cal.stop(); print("OK")
