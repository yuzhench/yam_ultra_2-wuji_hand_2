"""Checks the CAN reader against six simulated motors:  python test_live_view.py <vcan interface>"""
import math, struct, sys, threading, time
import can, numpy as np
import geometry as g, live_view as lv

ch = sys.argv[1]
m = g.build_model("right")
lim = [tuple(m.joint(f"joint{i}").range) for i in range(1, 7)]
true = np.array([-1.2, 3.5, 2.9, -0.7, 0.4, -2.0])          # inside the limits, joint 2 beyond half a turn
raw = true + 2 * math.pi * np.array([0, -1, 0, 1, 0, -1])     # as motors may report after power-up
run, seen = {"motors": True, "ctrl": False}, []

def motors():
    bus = can.Bus(channel=ch, interface="socketcan")
    while run["motors"]:
        r = bus.recv(0.05)
        if r is None: continue
        seen.append((time.monotonic(), r.arbitration_id, bytes(r.data)))
        if r.arbitration_id == 0x7FF and r.data[2] == 0x33:
            i = r.data[0]
            bus.send(can.Message(arbitration_id=0x10 + i, is_extended_id=False, data=bytes([i, 0, 0x33, r.data[3]]) + struct.pack("<f", raw[i - 1])))
        elif 1 <= r.arbitration_id <= 6:                      # a control command: answer with a feedback frame
            p = int((raw[r.arbitration_id - 1] + 12.5) * 65535 / 25)
            bus.send(can.Message(arbitration_id=r.arbitration_id + 16, is_extended_id=False, data=[0x10 | r.arbitration_id, p >> 8, p & 255, 128, 8, 0, 30, 30]))
    bus.shutdown()

def controller():                                             # stands in for the arm's control program, 200 Hz
    bus = can.Bus(channel=ch, interface="socketcan")
    while run["ctrl"]:
        for i in range(1, 7): bus.send(can.Message(arbitration_id=i, is_extended_id=False, data=[0] * 8)); time.sleep(0.0004)
        time.sleep(0.0026)
    bus.shutdown()

threading.Thread(target=motors, daemon=True).start()
r = lv.ArmReader(ch, lim); r.start()
time.sleep(2); print("idle bus  :", np.round(r.q, 3), r.mode); assert r.live() and np.allclose(r.q, true, atol=1e-3)
assert all(d[2] == 0x33 and d[3] == 81 for _, i, d in seen if i == 0x7FF) and all(i == 0x7FF for _, i, _ in seen), "sent something other than a read"
raw += 0.1; true += 0.1
run["ctrl"] = True; c = threading.Thread(target=controller); c.start(); time.sleep(0.5); n = r.sent; time.sleep(2)
print("controlled:", np.round(r.q, 3), r.mode, "| frames sent by viewer:", r.sent - n); assert r.live() and np.allclose(r.q, true, atol=2e-3) and r.sent == n and "listening" in r.mode
run["ctrl"] = False; c.join(); time.sleep(1.5); assert r.live() and r.sent > n; print("released  : reading again")
run["motors"] = False; time.sleep(1.5); print("power off :", r.mode, "| live:", r.live()); assert not r.live()
import math as _m, pathlib
import wuji_hand as hc
hl = [tuple(m.jnt_range[j]) for j in range(m.njnt) if m.joint(j).name.startswith("r_")]
assert len(hl) == 20 and np.allclose(hl, hc.JOINT_LIMITS_RAD, atol=0.02); print("finger order and limits match the SDK"); print("ALL OK")
