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
from phonehand.lite.robot import ContactLost, Lost, Stopped, Device, DeviceError, LiteHands, LiteWorld, Setup, add_phone, calibrate_arm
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
    assert (num("LEASE_MIN"), num("CHARGE_MAX_MIN"), num("TORQUE_LIMIT")) == (L.LEASE_MIN, L.CHARGE_MAX_MIN, L.TORQUE_LIMIT)
    assert (num("Q1_MID"), num("Q2_MID")) == (K.Q1_MID, K.Q2_MID)
    assert (num("sx"), num("sy")) == (L.SX, L.SY)


def test_kinematics_cover_every_supported_screen():
    c = K.Cal(-1, 1, 2100, 1990, 106.4, 89.7)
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
    m = 60000
    g = FW.Guard()
    assert g.step(None, 25)[0] is False                                # off after power-up
    assert g.step(True, 25)[0]
    assert not g.step(None, 42.5, 1 * m)[0] and not g.step(None, 39, 2 * m)[0]     # hot: off until cooled
    assert g.step(None, 36.5, 3 * m)[0]
    assert g.step(None, float("nan"), 4 * m) == (False, "temperature sensor fault")
    assert not g.step(None, 25, 5 * m)[0]                              # sensor back: not on again by itself
    assert not g.step(True, 45, 6 * m)[0] and not g.step(None, 30, 7 * m)[0]       # a refused request is forgotten
    assert g.step(True, 25, 10 * m)[0] and g.step(None, 25, 39 * m)[0]
    assert g.step(None, 25, 41 * m) == (False, "time is up")           # nobody renewed it
    g = FW.Guard()
    on = [t for t in range(0, 500, 10) if g.step(True if t <= 350 else None, 25, t * m, 360)[0]]
    assert on[-1] == L.CHARGE_MAX_MIN                                  # renewed all the time, still ends
    g = FW.Guard()                                                     # a pause at every tap does not extend anything
    g.step(True, 25, 0, 360)
    for t in range(10, 400, 10):
        assert not g.pause(True, 25, t * m)[0]
        assert g.pause(False, 25, t * m + 900)[0] == (t < 360), t
    g = FW.Guard()
    g.step(True, 25, 0)
    assert not g.pause(True, 25, 1000)[0] and not g.step(None, 25, 9000)[0] and g.step(None, 25, 17000)[0]
    assert not g.step(True, 45, 18000)[0] and g.step(False, 45, 19000) == (False, "off")
    assert not g.pause(False, 25, 20000)[0]                            # resuming never switches on what was off
    assert abs(FW.ntc_c(0.5) - 25) < 0.01 and abs(FW.ntc_c(5.33 / 15.33) - 40) < 0.5
    assert math.isnan(FW.ntc_c(0.0)) and math.isnan(FW.ntc_c(1.0))


def test_arm_bent_the_wrong_way_is_refused():
    c = K.Cal()
    assert FW.posture_ok(230, -100, c) and FW.posture_ok(*K.ik(*L.PARK), c) and FW.posture_ok(*K.ik(-44, 178), c)
    for q in ((230, 40), (230, -5), (230, -170), (230, 0), (230, 178)):
        assert not FW.posture_ok(*q, c), q


def test_no_plan_ever_makes_a_servo_jump():
    """Any pose a limp arm can be left in: a plan that is let through starts where the servos are and has no jumps."""
    let = 0
    for c in (K.Cal(), K.Cal(1, -1, 2140, 1960)):
        for p1 in range(20, 4096, 90):
            for p2 in range(20, 4096, 90):
                q = K.from_steps(p1, p2, c)
                if not FW.posture_ok(*q, c):
                    continue
                for goal in (L.PARK, (-40, 170)):
                    p = FW.plan("move", FW.fk(*q, c), goal, c=c)
                    if p is None or not FW.plan_smooth(p, p1, p2, c):
                        continue
                    let += 1
                    s = np.array([(p1, p2)] + [FW.steps(*FW.ik(x, y, c), c) for x, y, _ in p])
                    assert np.abs(np.diff(s, axis=0)).max() <= 60
    assert let > 200
    for q in ((400, -70), (60, -140)):                                 # arm swung aside: the shoulder would turn round
        c = K.Cal()
        p = FW.plan("move", FW.fk(*q, c), L.PARK, c=c)
        assert p is None or not FW.plan_smooth(p, *K.to_steps(*q, c), c)
    m = K.to_steps(K.Q1_MID, K.Q2_MID, c)
    assert FW.plan_smooth(FW.plan("tap", FW.fk(K.Q1_MID, K.Q2_MID, c), (0, 90), c=c), *m, c)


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
    assert c["poses"] >= 138 and c["unexpected"] == []
    assert max(c["mated_mm3"].values()) < 20                           # parts that touch by design do not run into each other


def test_screws_and_lift_fit_the_real_servo():
    from phonehand.lite import cad as C
    assert L.BOSS_R + 1.0 < 11.0 and L.HORN_PCD == 14.0
    into = 8.0 - C.SEAT                                                # M3 x 8 into the 2.5 mm horn, not into the case
    assert L.HORN_T <= into < L.SV_LO
    assert C.Z_SPLATE + 1.0 < L.Z_LINK1[0] and L.Z_LINK2[1] + 1.0 < C.Z_ECASE - 2.4     # discs clear the retainers
    assert L.PEN_LOW_Z - 2 + L.PEN_L >= C.Z_GUIDE + 4                  # pen stays in its upper guide
    assert L.SPRING_UP > 12 * 0.4 + 1                                  # spring not coil-bound with the pen lifted


# ------------------------------------------------------------------ set-up on a virtual robot
@pytest.fixture(scope="module")
def robot():
    from phonehand.lite.sim import PHONES, VirtualDevice
    dev = VirtualDevice(3, PHONES[1], 0.6)
    dev.tr.cal.z1 += 110                                               # servo horns set about 10 deg off
    dev.tr.cal.z2 -= 110
    dev.tr.cal.s1 = 1                                                  # and one servo turning the other way
    dev.motor = np.array([K.Q1_MID + 3.0, K.Q2_MID - 4.0]) + np.array([-9.7, -9.7])
    dev.out = dev.motor.copy()
    s = calibrate_arm(dev, lambda m: None)
    r = add_phone(dev, s, "test", dev.body.t, say=lambda m: None)
    return dev, s, r


def test_setup_finds_arm_camera_and_screen(robot):
    dev, s, r = robot
    assert (s.cal.s1, s.cal.s2) == (1, 1)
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
        assert not rep.ok and "挡住" in rep.note and len(dev.touches) == n
    finally:
        dev.block_at = None
    h.parked = False
    h.park()


class _Flaky:
    """A virtual robot behind bad Wi-Fi: chosen replies get lost after the board has done its work."""

    def __init__(self, dev, lose):
        self.dev, self.lose, self.n = dev, lose, 0

    def __getattr__(self, k):
        return getattr(self.dev, k)

    def _maybe(self, r, path):
        self.n += 1
        if self.lose(self.n, path):
            raise Lost(path)
        return r

    def get(self, path):
        return self._maybe(self.dev.get(path), path)

    def post(self, path, d=None):
        return self._maybe(self.dev.post(path, d), path)


def test_lost_replies_never_tap_twice(robot):
    dev, s, _ = robot
    rng = np.random.default_rng(0)
    h = LiteHands(_Flaky(dev, lambda n, p: rng.random() < .4), s)
    h.pause_charge = True
    n = len(dev.touches)
    for _ in range(6):
        assert h.tap_native(500, 900).ok
    assert [k for k, *_ in dev.touches[n:]] == ["down", "up"] * 6
    # silent for good after the tap: stop, do not report a miss that would be repeated
    dead = []
    h = LiteHands(_Flaky(dev, lambda n, p: dead.append(1) or True if p == "/tap" or dead else False), s)
    n = len(dev.touches)
    with pytest.raises(ContactLost, match="可能已经点到"):
        h.tap_native(500, 900)
    assert len(dev.touches) == n + 2
    # the board restarted between the tap and the question: not done again either
    h = LiteHands(dev, s)
    h.park()

    def reboot(k, p):
        if p == "/tap" and dev.boot == 7:
            dev.boot, dev.ids = 8, FW.RecentIds()
            return True
    h.dev, n = _Flaky(dev, reboot), len(dev.touches)
    with pytest.raises(ContactLost, match="重启"):
        h.tap_native(500, 900)
    assert len(dev.touches) == n + 2
    assert h.tap_native(500, 900).ok and len(dev.touches) == n + 4     # the same program goes on afterwards
    dev.boot, dev.ids = 9, FW.RecentIds()                              # restarted while idle: nothing to report
    assert h.tap_native(500, 900).ok and len(dev.touches) == n + 6
    h.park()


def test_two_programs_and_repeated_numbers():
    r = FW.RecentIds()
    assert not r.seen(0) and not r.seen(5)
    r.add(5)
    for i in range(100, 107):
        r.add(i)
    assert r.seen(5) and not r.seen(0)                                 # another program moved seven times meanwhile
    r.add(200)
    assert not r.seen(5) and r.seen(100)


def test_stop_holds_until_a_person_starts_something_new(robot):
    dev, s, _ = robot
    h = LiteHands(dev, s)
    h.park()
    n = len(dev.touches)
    assert h.plug_charger().ok and dev.charging
    dev.post("/stop")
    assert not dev.charging
    for f in (lambda: h.tap_native(500, 900), lambda: h.swipe(0, -20, 0, 20), h.park,
              lambda: (setattr(h, "parked", False), h.park()), h.plug_charger, h.keep_charging):
        with pytest.raises(Stopped, match="停止"):
            f()
    assert len(dev.touches) == n and not dev.charging
    # stopped while a movement runs: not reported as done
    real = dev.get
    h.resume()
    dev.get = lambda p: (dev.touches and dev.post("/stop") if len(dev.touches) > n else None, real(p))[1]
    try:
        with pytest.raises(Stopped, match="可能已经点到"):
            h.tap_native(500, 900)
    finally:
        dev.get = real
    h.resume()
    assert h.tap_native(500, 900).ok
    # stopped and started again by somebody else while this program waited for its tap: not reported as done
    n = len(dev.touches) - 2
    dev.get = lambda p: (dev.permit.stop() or dev.permit.grant(77, dev.permit.stops)
                         if len(dev.touches) == n + 4 and h._key == dev.permit.key else None, real(p))[1]
    try:
        with pytest.raises(Stopped, match="可能已经点到"):
            h.tap_native(500, 900)
    finally:
        dev.get = real
    LiteHands(dev, s).park()


def test_old_program_stays_out_after_a_power_cut_or_a_new_command(robot):
    dev, s, _ = robot
    a = LiteHands(dev, s)
    a.park()
    dev.power_cut()
    n = len(dev.touches)
    for _ in range(2):
        with pytest.raises(Stopped, match="断过电"):
            a.tap_native(500, 900)
    b = LiteHands(dev, s)                                              # a person starts another command
    assert b.tap_native(500, 900).ok
    for _ in range(2):
        with pytest.raises(Stopped):
            a.park()
        with pytest.raises(Stopped):
            a.plug_charger()
    assert a.unplug_charger().ok                                       # switching off is always allowed
    assert len(dev.touches) == n + 2 and b.tap_native(500, 900).ok
    b.park()


def test_panel_stop_button_lets_go_of_the_arm():
    import time as _t
    from phonehand import panel
    R = panel.Robot()
    n = []
    assert not R.request_stop()                                        # simulator, nothing runs
    R.let_go = lambda: n.append(1)
    assert R.request_stop() and not R.stop                             # another program may be moving the arm
    R.busy = True
    assert R.request_stop() and R.stop
    _t.sleep(0.3)
    assert n == [1, 1]
    # stop pressed while the panel is still connecting: the arm does not move afterwards
    R, moved = panel.Robot(), []
    R.make_world = lambda: (R.request_stop(), type("W", (), {"hands": type("H", (), {"park": lambda self: moved.append(1)})()})())[1]
    with pytest.raises(RuntimeError, match="停止"):
        R.ensure_world()
    assert not moved and R.world is None


def test_panel_stop_also_holds_a_task_that_waits_for_the_connection(robot):
    import threading
    import time as _t
    from phonehand import panel
    dev, s, _ = robot
    LiteHands(dev, s).park()
    R, seen, real, connecting, go = panel.Robot(), [], dev.post, threading.Event(), threading.Event()
    dev.post = lambda p, d=None: (seen.append(p), real(p, d))[1]

    def connect():
        w = LiteWorld(dev, s)
        w.hands.resume()
        connecting.set()
        assert go.wait(10)
        return w
    R.make_world, R.let_go, R.provider = connect, LiteHands(dev, s).stop, object()

    def first():
        with pytest.raises(RuntimeError, match="停止"):
            R.ensure_world()
    t = threading.Thread(target=first)
    try:
        t.start()
        assert connecting.wait(10)
        R.start_task("x")                                              # waits for the start-up thread
        _t.sleep(0.2)
        assert R.request_stop()
        go.set()
        t.join(10)
        for _ in range(100):
            if not R.busy and "/stop" in seen:
                break
            _t.sleep(0.05)
        assert not R.busy and seen.count("/resume") == 1 and not {"/park", "/move", "/tap"} & set(seen)
    finally:
        dev.post = real
    LiteHands(dev, s).park()


def test_stop_that_did_not_reach_the_servos_is_not_reported_as_done(robot):
    dev, s, _ = robot

    class Bad:
        def __init__(self, why):
            self.why = why

        def post(self, path, d=None):
            e = DeviceError(self.why)
            e.why = self.why
            raise e

        def now(self):
            return 0.0
    with pytest.raises(DeviceError, match="没有停住"):
        LiteHands(Bad("wrong token"), s).stop()
    h = LiteHands(dev, s)
    h.resume()
    dev.stuck = True
    try:
        with pytest.raises(DeviceError, match="没有停住"):
            h.stop()
    finally:
        dev.stuck = False
    with pytest.raises(Stopped):                                       # stopped all the same
        h.tap_native(500, 900)


def test_program_ends_when_a_servo_keeps_its_torque(robot):
    dev, s, _ = robot
    h = LiteHands(dev, s)
    h.park()
    n, tick, pose = len(dev.touches), dev._tick, (dev.motor.copy(), dev.out.copy())

    def blocked(goal, down):
        tick(goal, down)
        dev.motor, dev.out = pose[0].copy(), pose[1].copy()
    dev._tick, dev.stuck = blocked, True
    try:
        with pytest.raises(Stopped, match="直接断电"):
            h.tap_native(500, 900)
    finally:
        dev._tick, dev.stuck = tick, False
    for _ in range(2):
        with pytest.raises(Stopped):                                   # answering again does not start the arm
            h.tap_native(500, 900)
    assert len(dev.touches) == n
    LiteHands(dev, s).park()


def test_replaced_setup_cannot_overwrite_the_calibration(robot):
    dev, s, _ = robot
    a, b = LiteHands(dev, s), LiteHands(dev, s)
    a.resume()
    b.resume()
    with pytest.raises(DeviceError) as e:
        dev.post("/config", dict(s.cal.dict(), key=a._key))
    assert e.value.why == "stopped"
    dev.post("/config", dict(s.cal.dict(), key=b._key))


def test_waiting_program_learns_of_a_stop(robot):
    from phonehand import api
    dev, s, _ = robot
    r = api.PhoneRobot.__new__(api.PhoneRobot)
    r.world, r.hands = object(), LiteHands(dev, s)
    r.hands.resume()
    dev.post("/stop")
    with pytest.raises(Stopped):
        r.wait(5)


def test_late_request_for_the_key_does_not_undo_a_stop():
    p = FW.Permit()
    assert not p.ok(0) and p.grant(123456, 0) and p.ok(p.key)
    old = p.key
    p.stop()
    assert not p.ok(old) and not p.ok(0) and not p.grant(99, 0)        # asked before the stop, arrives after it
    assert p.grant(99, p.stops) and not p.ok(old)


def test_failure_with_the_pen_down_is_not_a_plain_miss(robot):
    dev, s, _ = robot
    h = LiteHands(dev, s)
    h.park()
    n, tick, pose = len(dev.touches), dev._tick, (dev.motor.copy(), dev.out.copy())

    def fail_later(goal, down):
        tick(goal, down)
        if down:
            dev.motor = dev.motor + 40                                 # as if the arm was pushed away
    dev._tick = fail_later
    try:
        with pytest.raises(ContactLost, match="可能已经点到"):
            h.long_press(0, 0)
    finally:
        dev._tick = tick
        dev.motor, dev.out = pose                                      # put back by hand
        for _ in range(20):
            dev._tick(None, False)
    assert len(dev.touches) > n
    h.parked = False
    h.park()


@pytest.mark.parametrize("ratio,bars", [(1.94, (.07, .18)), (2.0, (.07, .18)), (2.06, (.12, .05)), (2.0, (.13, .07))])
def test_page_marks_do_not_hide_the_screen(robot, ratio, bars):
    from phonehand.lite.sim import PhoneBody, VirtualDevice
    dev0, s0, _ = robot
    for ln in (134, 146, 158, 172):
        w = (ln - 7) / ratio + 6
        dev = VirtualDevice(3, PhoneBody("n", w, ln, 9.5, bars=bars), 0.6)
        dev.tr, dev.cal = dev0.tr, dev0.cal
        dev._maps()
        LiteHands(dev, Setup(dev.cal)).park()
        p = V.PhoneProfile("n", 9.5)
        img = dev.frame()
        p.screen = V.find_screen(img, s0.eye, p.z)
        assert np.abs(np.array(p.screen) - dev.screen_corners()).max() < 0.7
        assert abs(V.check_screen(img, s0.eye, p)) < 1.5


def test_wake_tap_misses_the_notch():
    from phonehand.lite.sim import PhoneBody, VirtualDevice
    from phonehand.sim.phone_ui import NX, NY
    dev = VirtualDevice(0, PhoneBody("n", 75, 160, 9.5, notch=.56), 0.2)
    c = dev.screen_corners()
    at = lambda x, y: c[0] + (c[1] - c[0]) * x + (c[3] - c[0]) * y      # noqa: E731
    for e in ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6)):
        assert dev._to_screen(at(.1, .018) + np.array(e)) is not None
    assert dev._to_screen(at(.3, .018)) is None and NX and NY


def test_black_bars_and_wrong_height_are_refused(robot):
    from phonehand.lite.sim import PhoneBody, VirtualDevice
    dev0, s0, _ = robot
    for dark, ok in (((0, 0), True), ((0, .055), False), ((.04, 0), False)):
        dev = VirtualDevice(3, PhoneBody("n", 72, 158, 9.5, dark=dark), 0.6)
        dev.tr, dev.motor, dev.out, dev.cal = dev0.tr, dev0.motor.copy(), dev0.out.copy(), dev0.cal
        dev._maps()
        s = Setup(s0.cal, s0.eye)
        if ok:
            add_phone(dev, s, "n", 9.5, say=lambda m: None)
        else:
            with pytest.raises(RuntimeError, match="状态栏或导航栏.*--corners="):
                add_phone(dev, s, "n", 9.5, say=lambda m: None)


def test_glance_does_not_tap_inside_a_dark_app(robot):
    dev, s, _ = robot
    w = LiteWorld(dev, s)
    dark = np.full((1560, 720, 3), 6, np.uint8)
    w.see = lambda: dark
    n = len(dev.touches)
    assert w.glance(_Says(55, False)) == (.55, False) and len(dev.touches) == n
    assert w.glance(_Says(None, None)) == (None, None)                 # nothing to read: woken once, at the edge
    assert [k for k, *_ in dev.touches[n:]] == ["down", "up"] and dev.touches[n][2] < 60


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
    assert "1 小时后再试" in w.charge_by_habit(_Says(30, False), t=4.0) and not dev.charging    # still none: coil off
    assert "没有反应" in w.charge_by_habit(_Says(30, False), t=3000.0) and not dev.charging
    assert "开始充电" in w.charge_by_habit(_Says(30, False), t=5000.0) and dev.charging
    hb.unplug_at = 0.8
    assert "停止充电" in w.charge_by_habit(_Says(90, True), t=9000.0) and not dev.charging


def test_night_charging_comes_back_and_low_battery_is_not_ignored():
    for seed in range(40):
        hb = ChargingHabit(seed=seed)
        first = hb.decide(0.0, 0.6, False, bedtime=True)
        if first == "plug":
            assert hb.decide(600.0, 0.65, False, bedtime=True) == "plug"       # the board stopped the charge
        assert hb.decide(1200.0, 0.18, False, bedtime=True) == "plug"


def test_dark_screen_with_a_lamp_reflection_is_not_awake():
    from phonehand.lite.robot import awake
    from phonehand.sim.phone_ui import Phone
    img = np.full((1560, 720, 3), 8, np.uint8)
    cv2.circle(img, (400, 500), 130, (255, 255, 255), -1)
    assert not awake(img)
    assert awake(Phone().render(0.5))
    app = np.full((1560, 720, 3), 8, np.uint8)                          # dark theme: lines of text
    for i in range(6):
        cv2.putText(app, "settings and more", (40, 120 + 230 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (220, 220, 220), 3)
    assert awake(app)


def test_pen_seen_far_off_after_the_corrections_does_not_touch(robot):
    dev, s, _ = robot
    h = LiteHands(dev, s)

    class Off:                                                         # corrections do not help
        def head(self, img):
            return np.array([0.0, 0.0])
    s2 = Setup(s.cal, Off(), s.phone, s.touch, s.head)
    h.s, n = s2, len(dev.touches)
    x, y = s.phone.at(.5, .1)
    s2.eye.head = lambda img: s.command((x, y)) + np.array(s.head) + [3.0, 0.0]
    rep = h._touch((x, y), 60)
    assert not rep.ok and "重新标定" in rep.note and len(dev.touches) == n


def test_home_with_three_buttons_taps_the_middle_one(robot):
    dev, s, _ = robot
    from phonehand.sim.phone_ui import NX, NY
    n = len(dev.touches)
    s.phone.nav = "buttons"
    try:
        assert LiteHands(dev, s).swipe(0, -70, 0, 0, T=0.25).ok
    finally:
        s.phone.nav = "gesture"
    k, x, y, _ = dev.touches[n]
    assert k == "down" and abs(x - NX / 2) < 20 and .96 < y / NY < .99


def test_waiting_keeps_the_charge_going(monkeypatch):
    from phonehand import api
    n, now = [], [0.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(api.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    r = api.PhoneRobot.__new__(api.PhoneRobot)
    r.world, r.hands = object(), type("H", (), {"keep_charging": lambda self: n.append(now[0])})()
    r.wait(75)
    assert now[0] == 75 * 60 and len(n) >= 8


@pytest.mark.parametrize("notch,bars", [(0.56, (.07, .18)), (0.41, (.13, .07))])
def test_notch_and_browser_bars(robot, notch, bars):
    from phonehand.lite.sim import PhoneBody, VirtualDevice
    dev0, s0, _ = robot
    dev = VirtualDevice(3, PhoneBody("n", 75, 160, 9.5, notch=notch, bars=bars), 0.6)
    dev.tr, dev.motor, dev.out, dev.cal = dev0.tr, dev0.motor.copy(), dev0.out.copy(), dev0.cal
    dev._maps()
    s = Setup(s0.cal, s0.eye)
    r = add_phone(dev, s, "n", 9.5, say=lambda m: None)
    assert dev.bar_hits == 0 and r["missed"] == 0 and max(r["check_mm"]) < 0.8
    assert np.abs(np.array(s.phone.screen) - dev.screen_corners()).max() < 0.7


def test_white_phone_on_dark_paper_is_not_taken_for_its_screen(robot):
    from phonehand.lite.sim import PhoneBody, VirtualDevice
    dev0, s0, _ = robot
    dev = VirtualDevice(3, PhoneBody("w", 67, 138, 9, (4.5, 17, 17), frame=235), 0.6)
    dev.tr, dev.motor, dev.out = dev0.tr, dev0.motor.copy(), dev0.out.copy()
    dev._maps()
    bg = dev._background()
    T, b = dev._phone_T(), dev.body
    q = (np.array([[-b.w / 2, 0, 1], [b.w / 2, 0, 1], [b.w / 2, b.ln, 1], [-b.w / 2, b.ln, 1]]) @ T.T)[:, :2]
    m = np.zeros(bg.shape[:2], np.uint8)
    cv2.fillPoly(m, [s0.eye.to_px(q, L.DECK_Z + b.t).astype(np.int32)], 1)
    dev._static["bg"] = np.where(m[..., None] > 0, bg, (bg * 0.45).astype(np.uint8))
    dev.cal = dev0.cal
    LiteHands(dev, Setup(dev.cal)).park()
    img = dev.frame()
    prof = V.PhoneProfile("w", b.t)
    prof.screen = V.find_screen(img, s0.eye, prof.z)
    assert prof.size[0] > 64                                           # the outline
    with pytest.raises(RuntimeError, match="浅色边框"):
        V.check_screen(img, s0.eye, prof)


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
            if self.path == "/cut":                                    # an error reply cut short
                self.send_response(503)
                self.send_header("Content-Length", "500")
                self.end_headers()
                self.wfile.write(b'{"err')
                self.close_connection = True
                return self.wfile.flush()
            if self.path == "/frame.jpg":
                n["frame"] += 1
                if n["frame"] == 1:                                    # Wi-Fi cut the picture short
                    self.send_response(200)
                    self.send_header("Content-Length", "99999")
                    self.end_headers()
                    self.wfile.write(jpg.tobytes()[:100])
                    return self.wfile.flush()
                return self._out(200, b"broken" if n["frame"] == 2 else jpg.tobytes())
            self._out(200, b'{"ok": true, "busy": false}')

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._out(*((200, b'{"ok": true, "ms": 5}') if d["x"] < 100 else (422, b'{"ok": false, "error": "target out of reach"}')))
    srv = HTTPServer(("127.0.0.1", 0), S)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        host = f"127.0.0.1:{srv.server_address[1]}"
        d = Device(host, "secret-token-123456")
        assert d.frame().shape == (48, 64, 3) and n["frame"] == 3
        assert d.post("/move", {"x": 1, "y": 2})["ms"] == 5
        with pytest.raises(DeviceError, match="超出手臂范围"):
            d.post("/move", {"x": 500, "y": 2})
        with pytest.raises(Lost, match="503"):                         # unknown what it said: ask again
            d.get("/cut")
        with pytest.raises(DeviceError, match="口令不对"):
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
