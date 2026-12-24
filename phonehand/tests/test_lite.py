"""Low-cost edition: firmware logic (compiled from the ESP32 sources) against the Python model, set-up, any phone."""
import json
import math
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from phonehand.brain.agent import Action, Agent
from phonehand.brain.habits import ChargingHabit
from phonehand.lite import core as FW
from phonehand.lite import kin as K
from phonehand.lite import params as L
from phonehand.lite import vision as V
from phonehand.lite.robot import Device, DeviceError, LiteHands, LiteWorld, Setup, add_phone, calibrate_arm
from phonehand.motion import feetech as F

pytestmark = pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="needs a C++ compiler")


# ------------------------------------------------------------------ firmware core
def test_firmware_constants_match_params():
    s = open(FW.DIR + "/include/core.h", encoding="utf-8").read()

    def num(name):
        return float(re.search(rf"\b{name} = ([-\d.]+)", s).group(1))
    assert (num("L1"), num("L2")) == (L.L1, L.L2)
    assert (num("PARK_X"), num("PARK_Y")) == L.PARK
    assert (num("SPEED_DPS"), num("SWIPE_DPS")) == (L.SPEED_DPS, L.SWIPE_DPS)
    assert (num("T_OFF_C"), num("T_ON_C")) == (L.T_OFF_C, L.T_ON_C)
    assert num("HOST_LOST_MS") == L.HOST_LOST_S * 1000
    assert (num("Q1_MID"), num("Q2_MID")) == (K.Q1_MID, K.Q2_MID)
    assert (num("sx"), num("sy")) == (L.SX, L.SY)


def test_kinematics_cover_every_supported_screen():
    c = K.Cal(1, -1, 2100, 1990, 106.4, 89.7)
    w, h = L.PHONE_W[1] / 2, L.PHONE_L[1]
    for x in np.arange(-w, w + 1, 5):
        for y in np.arange(1, h, 6):
            q, f = K.ik(x, y, c), FW.ik(x, y, c)
            assert q and f and np.allclose(q, f, atol=0.02)
            assert np.allclose(FW.fk(*f, c), (x, y), atol=0.01)
            p = K.to_steps(*q, c)
            assert np.allclose(FW.steps(*f, c), p, atol=0.8) and 300 < min(p) and max(p) < 3800
    assert FW.ik(-90, 90, c) is None and FW.ik(float("nan"), 0, c) is None


def test_plans_respect_speed_reach_and_pen():
    c = K.Cal()
    for kind, a, b, lim in (("move", (-40, 170), (0, 0), L.SPEED_DPS), ("tap", (40, 5), (0, 0), L.SPEED_DPS),
                            ("swipe", (0, 40), (0, 150), L.SWIPE_DPS), ("flick", (0, 5), (0, 40), L.SWIPE_DPS),
                            ("swipe", (-40, 90), (40, 90), L.SWIPE_DPS)):
        p = FW.plan(kind, L.PARK, a, b, 60, c)
        q = np.array([K.ik(x, y, c) for x, y, _ in p])
        assert np.abs(np.diff(q, axis=0)).max() / 0.02 <= max(lim, L.SPEED_DPS) * 1.08, kind
        d = p[:, 2] > 0
        assert not d[-3:].any() and d.any() == (kind != "move")
        if d.any():                                                    # one press only, starting at the target
            assert np.sum(np.diff(d.astype(int)) == 1) == 1 and np.allclose(p[d][0, :2], a, atol=0.02)
    end = FW.plan("swipe", L.PARK, (0, 40), (0, 150), 60, c)
    assert np.allclose(end[end[:, 2] > 0][-1, :2], (0, 150), atol=0.05)
    f = FW.plan("flick", L.PARK, (0, 5), (0, 40), 60, c)
    v = np.diff(f[f[:, 2] > 0][-3:, 1]) / 0.02
    assert v.min() > 60                                                # still moving when the pen lifts
    for kind, a, b in (("tap", (0, 300), (0, 0)), ("swipe", (0, 40), (0, 260)), ("tap", (-60, 40), (0, 0)), ("swipe", (0, 40), (0, 40))):
        assert FW.plan(kind, L.PARK, a, b, 60, c) is None


def test_servo_packets_match_the_reference_implementation():
    ref = F.sync_write_packet(42, {1: F.u16(1234, "little") + [0] * 4, 2: F.u16(3001, "little") + [0] * 4})
    assert FW.sync_goal(1234, 3001) == bytes(ref)
    body = bytes([1, 10, 0]) + bytes(range(8))
    st = b"\xff\xff" + body + bytes([~sum(body) & 255])
    echo = bytes(F.packet(1, 0x02, bytes([56, 8])))
    assert FW.parse_status(echo + st, 1, 8) == list(range(8))
    assert FW.parse_status(echo + st[:-1] + b"\x00", 1, 8) is None
    assert FW.parse_status(st, 2, 8) is None


def test_charger_guard():
    g = FW.Guard()
    assert g.step(None, 25)[0] is False                                # off after power-up
    assert g.step(True, 25)[0]
    assert not g.step(None, float("nan"))[0]                           # sensor broken or unplugged
    assert not g.step(None, 42.5)[0] and not g.step(None, 39)[0]       # hot, and it stays off until cooled
    assert g.step(None, 36.5)[0]
    assert not g.step(None, 30, 600001)[0] and not g.step(None, 30, 0)[0]     # computer gone: not on again by itself
    assert abs(FW.ntc_c(0.5) - 25) < 0.01 and abs(FW.ntc_c(5.33 / 15.33) - 40) < 0.5
    assert math.isnan(FW.ntc_c(0.0)) and math.isnan(FW.ntc_c(1.0))


def test_press_force_is_a_fingers():
    f = [L.pen_force(z) for z in L.SCREEN_Z]
    assert 0.4 < min(f) and max(f) < 1.2


# ------------------------------------------------------------------ parts
def test_parts_and_collision_report():
    out = L.__file__.rsplit("lite", 1)[0] + "out/lite/"
    parts = json.load(open(out + "parts.json"))
    assert len(parts) == 12 and all(p["valid"] and p["watertight"] and p["solids"] == 1 for p in parts.values())
    assert all(max(p["bbox_mm"]) <= 220 for p in parts.values())       # fits common printers
    c = json.load(open(out + "collisions.json"))
    assert c["poses"] >= 61 and c["unexpected"] == []


# ------------------------------------------------------------------ set-up on a virtual robot
@pytest.fixture(scope="module")
def robot():
    from phonehand.lite.sim import PHONES, VirtualDevice
    dev = VirtualDevice(3, PHONES[1], 0.6)
    dev.tr.cal.z1 += 110                                               # servo horns set about 10 deg off
    dev.tr.cal.z2 -= 110
    s = calibrate_arm(dev, lambda m: None)
    r = add_phone(dev, s, "test", dev.body.t, say=lambda m: None)
    return dev, s, r


def test_setup_finds_arm_camera_and_screen(robot):
    dev, s, r = robot
    assert abs(s.cal.z1 - dev.tr.cal.z1) < 8 and abs(s.cal.z2 - dev.tr.cal.z2) < 8
    assert np.abs(np.array(s.phone.screen) - dev.screen_corners()).max() < 0.6
    assert r["missed"] == 0 and max(r["check_mm"]) < 0.8


def test_blocked_arm_is_reported_and_no_tap_happens(robot):
    dev, s, _ = robot
    h = LiteHands(dev, s)
    h.park()
    n = len(dev.touches)
    dev.block_at = dev.t
    try:
        rep = h.tap_native(300, 600)
        assert not rep.ok and "blocked" in rep.note and len(dev.touches) == n
    finally:
        dev.block_at = None
    h.parked = False
    h.park()


def test_state_file_round_trip(robot, tmp_path):
    _, s, _ = robot
    p = str(tmp_path / "x" / "state.json")
    s.save(p)
    t = Setup.load(p)
    assert t.cal == s.cal and np.allclose(t.phone.at(.3, .6), s.phone.at(.3, .6))
    assert np.allclose(t.eye.to_px([[3, 50]], 24), s.eye.to_px([[3, 50]], 24))


def test_eye_mapping_inverts():
    e = V.Eye([[0, .1, -60], [.1, 0, -40], [0, 0, 1]], k1=-0.07, cam=(3, 88, 298))
    p = np.array([[-40.0, 5], [40, 170], [0, 90]])
    assert np.allclose(e.to_mm(e.to_px(p, 25), 25), p, atol=1e-3)


def test_no_screen_or_white_frame_is_refused(robot):
    dev, s, _ = robot
    img = dev.frame() if not LiteHands(dev, s).park() else None
    dark = img.copy()
    q = s.eye.to_px(s.phone.screen, s.phone.z).astype(np.int32)
    cv2.fillPoly(dark, [q], (5, 5, 5))
    with pytest.raises(RuntimeError, match="不亮"):
        V.find_screen(dark, s.eye, s.phone.z)
    c = np.array([[-60, 190], [60, 190], [60, -10], [-60, -10]])
    white = img.copy()
    cv2.fillPoly(white, [s.eye.to_px(c, s.phone.z).astype(np.int32)], (250, 250, 250))
    with pytest.raises(RuntimeError):
        V.find_screen(white, s.eye, s.phone.z)


# ------------------------------------------------------------------ charging by the LLM's reading
class _Says:
    def __init__(self, level, charging):
        self.level, self.charging = level, charging

    def decide(self, task, screen, history):
        return Action("wait", battery=self.level, charging=self.charging)


def test_habit_switches_the_coil_from_what_the_llm_read(robot):
    dev, s, _ = robot
    hb = ChargingHabit(seed=1, plug_level_sd=0.0, opportunistic_per_h=0.0, leave_per_h=0.0)
    w = LiteWorld(dev, s, hb)
    assert "不动" in w.charge_by_habit(_Says(None, None), t=0.0)
    assert "不动" in w.charge_by_habit(_Says(80, False), t=1.0) and not dev.charging
    assert "开始充电" in w.charge_by_habit(_Says(30, False), t=2.0) and dev.charging
    assert "失败" in w.charge_by_habit(_Says(30, False), t=3.0)          # the phone still shows no bolt
    assert "不动" in w.charge_by_habit(_Says(30, False), t=4.0)          # and it is not asked at every look
    hb.unplug_at = 0.8
    assert "停止充电" in w.charge_by_habit(_Says(90, True), t=5000.0) and not dev.charging


def test_agent_without_icon_reader_ignores_the_reference_phones_icon(robot):
    dev, s, _ = robot
    from phonehand.sim.phone_ui import Phone
    ph = Phone()
    ph.battery.level = 0.05
    img = ph.render(0.5)
    ag = Agent(None, None, None, habit=ChargingHabit(seed=0), battery_clock=lambda: 0.0, icon_reader=False)
    assert ag._habit_action(img) is None
    ag.history.append(Action("tap", battery=5, charging=False))
    assert ag._habit_action(img).action == "plug_charger"


def test_charging_pauses_while_the_pen_touches(robot):
    dev, s, _ = robot
    h = LiteHands(dev, s)
    assert h.plug_charger().ok
    seen = []
    emit, dev._emit = dev._emit, lambda k, x, y: (seen.append(dev.charging), emit(k, x, y))
    try:
        assert h.tap_native(500, 900).ok and all(seen) and seen and dev.charging
        seen.clear()
        h.pause_charge = True
        assert h.tap_native(500, 900).ok and seen and not any(seen) and dev.charging
        assert h.swipe(0, -20, 0, 20).ok and dev.charging
    finally:
        dev._emit = emit
        h.unplug_charger()
        h.park()


# ------------------------------------------------------------------ HTTP client
def test_device_client():
    ok, jpg = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))
    n = {"frame": 0}

    class S(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _out(self, code, b):
            self.send_response(code)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.headers.get("X-Token") != "secret-token-123456":
                return self._out(401, b"wrong token")
            if self.path == "/frame.jpg":
                n["frame"] += 1
                return self._out(200, b"broken" if n["frame"] == 1 else jpg.tobytes())
            self._out(200, b'{"ok": true, "busy": false}')

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._out(*((200, b'{"ok": true, "ms": 5}') if d["x"] < 100 else (422, b'{"ok": false, "error": "target out of reach"}')))
    srv = HTTPServer(("127.0.0.1", 0), S)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        host = f"127.0.0.1:{srv.server_address[1]}"
        d = Device(host, "secret-token-123456")
        assert d.frame().shape == (48, 64, 3) and n["frame"] == 2
        assert d.post("/move", {"x": 1, "y": 2})["ms"] == 5
        with pytest.raises(DeviceError, match="out of reach"):
            d.post("/move", {"x": 500, "y": 2})
        with pytest.raises(DeviceError, match="wrong token"):
            Device(host, "no").get("/status")
    finally:
        srv.shutdown()
        srv.server_close()
    with pytest.raises(DeviceError, match="连不上"):
        d.get("/status")


@pytest.mark.slow
@pytest.mark.parametrize("seed", [4, 5])
def test_random_robot_random_phone_does_the_tasks(seed):
    from phonehand.lite.sim import run
    r = run(seed, verbose=False)
    assert r["tasks_ok"] == 3 and r["stray"] == 0 and r["tap_err_max_mm"] < 1.0 and r["charging_ok"]
