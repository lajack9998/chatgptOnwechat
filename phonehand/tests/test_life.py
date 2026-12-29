"""Mid-air hold, phone IMU, battery, status bar, charging habit and cable physics."""
import numpy as np
import pytest

from phonehand.brain.habits import ChargingHabit
from phonehand.motion import hold as H
from phonehand.sim.phone_ui import Phone
from phonehand.vision.statusbar import read_battery


def test_hold_matches_human_bands():
    s = H.simulate_hold(duration=20.0, seed=3)
    c = H.compare_to_human(H.imu_metrics(s))
    assert all(v["ok"] for v in c.values()), c
    assert s["traj"].piezo_saturation < 0.01


def test_metrics_see_the_hold_not_the_imu_floor():
    # control: a phone in a clamp must fall outside the bands, or the hold metrics would be vacuous
    c = H.compare_to_human(H.imu_metrics(H.simulate_hold(duration=10.0, human_like=False)))
    assert sum(not v["ok"] for v in c.values()) >= 3


def test_bracing_reduces_sway():
    h = H.LiveHold(seed=1)
    h.brace(2.0, 6.0)
    h.advance(8.0)
    q = np.array(h.hist_q)[:, :2]
    fs = h.fs
    free = np.std(np.diff(q[int(0.2 * fs):int(1.5 * fs)], axis=0))
    braced = np.std(np.diff(q[int(2.5 * fs):int(5.5 * fs)], axis=0))
    assert braced < free


def test_presentation_moves_and_holds():
    h = H.LiveHold(seed=2, human_like=False)
    h.present((0.0, 0.0, 8.0, 0.0), T=0.5)
    h.advance(1.0)
    assert abs(h.q4[2] - 8.0) < 0.3


def test_battery_charge_and_drain():
    p = Phone()
    p.battery.level, p.battery.time_scale = 0.5, 600.0
    p.tick(0.0)
    p.tick(10.0)
    assert p.battery.level < 0.5                      # screen-on drain
    lv = p.battery.level
    p.set_power(True, 10.0)
    p.tick(10.5)
    assert not p.battery.charging                     # PD handshake takes 0.8 s
    p.tick(11.0)
    p.tick(20.0)
    assert p.battery.charging and p.battery.level > lv


def test_low_battery_dialog_blocks_until_closed():
    p = Phone()
    p.battery.level = 0.195
    p.tick(0.1)
    assert p.dialog and len(p.elements()) == 1
    p.touch("down", *_centre(p.elements()[0].box), 1.0)
    p.touch("up", *_centre(p.elements()[0].box), 1.1)
    assert p.dialog is None


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


@pytest.mark.parametrize("level,charging,dark", [(0.55, False, False), (0.15, False, False), (0.8, True, False),
                                                 (0.3, False, True)])
def test_statusbar_reading(level, charging, dark):
    import cv2
    p = Phone()
    p.battery.level, p.dark_mode = level, dark
    if charging:
        p.set_power(True, 0.0)
        p.tick(1.0)
        p.toast = None
    img = cv2.resize(p.render(0.5), (512, 1112), interpolation=cv2.INTER_AREA)
    r = read_battery(img)
    assert abs(r.level - level) < 0.06 and r.charging == charging


def test_habit_plugs_when_low_and_unplugs_eventually():
    h = ChargingHabit(seed=4)
    t, lvl, charging, acts = 0.0, 0.9, False, []
    for _ in range(4000):                              # 1 min steps
        t += 60.0
        a = h.decide(t, lvl, charging)
        if a == "plug":
            charging = True
        elif a == "unplug":
            charging = False
        if a:
            acts.append((a, round(lvl, 2)))
        lvl = min(1.0, lvl + 0.012) if charging else max(0.0, lvl - 0.003)
    assert any(a == "plug" for a, _ in acts) and any(a == "unplug" for a, _ in acts)
    assert min(l for a, l in acts if a == "plug") > 0.05      # never left to run flat


def test_pinch_on_a_head_lying_still_is_exact():
    # the grasp angle free and the axis met exactly put the sleeve flag between the pads (an axis slack of a
    # few degrees alone puts it ~2 mm off, 23 mm behind the face)
    import math
    from phonehand.model import charger as CH, scene as SC
    sc = SC.build_scene()
    _, seat, ax = CH.dock_targets()
    r = CH.solve_head(sc, seat, ax, phi=None, axis_dead=0.0, phi_seed=CH.DOCK_PHI)
    assert r.ok and r.axis_err_deg < 0.5
    H, T, g = CH.head_world(sc, r.q4, r.phi), CH.DOCK_HEAD, CH.grip_point_in_head()
    assert np.linalg.norm((H[:3, :3] @ g + H[:3, 3]) - (T[:3, :3] @ g + T[:3, 3])) < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 2])
def test_plug_and_unplug_in_the_loop(seed):
    # seed 2: the phone estimate puts the port 5 mm off across the phone's thickness; the glance at the port
    # (fingertip and phone seen together) corrects it
    from phonehand.sim.e2e import World
    w = World(seed=seed)
    assert w.hands.plug_charger().ok
    w.hands._settle(1.0)
    assert w.cable.attached and w.phone.battery.charging
    assert w.hands.unplug_charger().ok
    w.hands._settle(0.5)
    assert w.cable.state == "docked" and not w.phone.battery.plugged
    assert not any("dropped" in l for l in w.cable.log)


def test_battery_charges_to_full_and_full_habit_lingers():
    from phonehand.sim.phone_ui import Battery
    b = Battery(level=0.3)
    b.plug(0.0, True)
    b.charging = True
    b._integrate(2 * 3600.0, b.use_w)
    assert b.level >= 0.995                           # the charger carries the phone: the cell reaches 100 %
    h = ChargingHabit(seed=0)
    h.unplug_at, h.linger_s = 1.0, 600.0
    assert h.decide(0.0, 1.0, True) is None
    assert h.decide(300.0, 1.0, True) is None
    assert h.decide(700.0, 1.0, True) == "unplug" and "full" in h.log[-1]


def test_overnight_charge_and_morning_unplug():
    for seed in range(20):
        h = ChargingHabit(seed=seed)
        h.leave_per_h = 0.0
        a = h.decide(0.0, 0.7, False, bedtime=True, day=0)
        if a == "plug":
            assert h.decide(1.0, 0.71, True, bedtime=True, day=0) is None      # left on for the night
            assert h.decide(8 * 3600.0, 1.0, True) == "unplug" and "morning" in h.log[-1]
            assert h.decide(8 * 3600.0 + 5, 1.0, False, bedtime=True, day=0) is None   # decided once a night
            return
    raise AssertionError("no seed plugged in at bedtime")


def test_low_battery_alert_is_decided_once():
    h = ChargingHabit(seed=1)
    h.warn_plug_p = (0.0, 0.0)                        # this person ignores the alert...
    h.plug_at, h.opportunistic_per_h = 0.0, 0.0
    msg = "Battery low: 20% remaining"
    assert h.decide(0.0, 0.2, False, msg) is None
    h.warn_plug_p = (1.0, 1.0)                        # ...and the draw is not repeated while it stays up
    assert h.decide(10.0, 0.2, False, msg) is None
    assert h.decide(20.0, 0.1, False, "Battery low: 10% remaining") == "plug"


def test_low_battery_alert_is_read_from_pixels():
    from phonehand.vision.statusbar import read_low_battery_dialog
    p = Phone()
    p.battery.level = 0.19
    p.tick(0.1)
    assert p.dialog and read_low_battery_dialog(p.render()) == "Battery low: 20% remaining"
    p.dialog = None
    assert read_low_battery_dialog(p.render()) is None


@pytest.mark.slow
def test_each_tap_is_one_touch_under_hold_motion():
    from phonehand.sim.e2e import World
    from phonehand.vision import tracking as TR
    for seed in (0, 1):
        w = World(seed=seed)
        w.hands.park()
        w.hands.update_phone()
        for x, y in [(540, 1500), (300, 1200), (540, 1500)]:
            n0 = len(w.arm.touches)
            rep = w.hands.tap(*TR.native_px_to_mm(x, y))
            kinds = [e[0] for e in w.arm.touches[n0:]]
            if rep.ok:
                assert kinds == ["down", "up"], (seed, x, y, kinds, rep.note)
            else:
                assert kinds in ([], ["down", "up"]), (seed, x, y, kinds, rep.note)


def test_habit_never_plugs_in_only_to_pull_the_cable_straight_out():
    """A top-up is meant to gain charge: after a plug the person never unplugs before gaining >= 8 points
    (unless they have to go - that rule is switched off here)."""
    from phonehand.brain.habits import ChargingHabit
    quick = 0
    for seed in range(40):
        h = ChargingHabit(seed=seed, leave_per_h=0.0)
        level, charging, plugged_level = 0.9, False, None
        t = 0.0
        for _ in range(7 * 24 * 30):               # a week, a glance every 2 min
            t += 120.0
            level = min(1.0, level + 0.012) if charging else max(0.02, level - 0.0015)
            d = h.decide(t, level, charging, day=int(t // 86400))
            if d == "plug":
                charging, plugged_level = True, level
            elif d == "unplug":
                if level - plugged_level < 0.08:
                    quick += 1
                charging = False
    assert quick == 0


def test_phone_tells_tap_long_press_and_resting_swipe_apart():
    """The simulated phone reads a held touch as a long press (no tap action) and a bottom-edge swipe that
    comes to rest before lifting as the app switcher, not home."""
    from phonehand.sim.phone_ui import NY, Phone
    ph = Phone()
    el = [e for e in ph.elements() if e.action][0]
    x, y = (el.box[0] + el.box[2]) / 2, (el.box[1] + el.box[3]) / 2
    ph.touch("down", x, y, 0.0)
    ph.touch("up", x, y, 0.8)
    assert ph.log[-1].startswith("long press") and ph.screen == "home"
    ph.screen = "Settings"
    ph.touch("down", 600, NY - 60, 1.0)
    for k in range(1, 11):
        ph.touch("move", 600, NY - 60 - 40 * k, 1.0 + 0.03 * k)
    for k in range(5):
        ph.touch("move", 600, NY - 460, 1.31 + 0.03 * k)           # comes to rest
    ph.touch("up", 600, NY - 460, 1.5)
    assert ph.screen == "Settings" and "app switcher" in ph.log[-1]
    ph.touch("down", 600, NY - 60, 2.0)
    for k in range(1, 9):
        ph.touch("move", 600, NY - 60 - 60 * k, 2.0 + 0.02 * k)
    ph.touch("up", 600, NY - 600, 2.18)
    assert ph.screen == "home"


def test_release_of_the_other_hand_makes_no_gyro_spike():
    """A re-orientation deferred while the other hand worked is caught up smoothly: the gyro peak in the 0.5 s
    after the release stays within the free hold's own maximum (a first-order catch-up gave twice that)."""
    import numpy as np
    from phonehand.motion.hold import LiveHold, PhoneIMU
    for seed in (0, 1, 2):
        peaks = {}
        for eng in (False, True):
            h, rel, t = LiveHold(seed=seed), [], 0.0
            while t < 60.0:
                on = eng and (t % 9.0) < 6.0
                if h.engaged and not on:
                    rel.append(t)
                h.engage(on)
                t += 0.05
                h.advance(t)
            w = np.linalg.norm(PhoneIMU().sense(h.poses(), h.fs, np.random.default_rng(0))["gyro_dps"], axis=1)
            fs = len(w) / 60.0
            peaks[eng] = (float(w.max()),
                          max([float(w[int(r * fs):int((r + 0.5) * fs)].max()) for r in rel] or [0.0]))
        assert peaks[True][1] <= peaks[False][0], (seed, peaks)


@pytest.mark.slow
def test_a_head_jammed_short_of_the_dock_is_kept_in_hand():
    """The seat check reads the servo encoders: an arm stalled 3 deg short of its goal (a jammed head) must not
    open the pinch - the cable stays in the hand instead of being dropped."""
    from phonehand.sim.e2e import World
    w = World(seed=0)
    assert w.hands.plug_charger().ok
    w.hands._settle(0.5)
    real = w.arm.measured_q7
    w.arm.measured_q7 = lambda: real() + np.r_[0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    rep = w.hands.unplug_charger()
    w.arm.measured_q7 = real
    assert not any("dropped" in l for l in w.cable.log)
    assert "kept in hand" in rep.note or w.hands._cable_in_hand
    assert w.cable.state == "held"


def test_a_night_glance_keeps_the_overnight_charge_and_a_failed_bedtime_plug_is_retried():
    from phonehand.brain.habits import ChargingHabit
    h = ChargingHabit(seed=0, overnight_p=1.0)
    assert h.decide(0.0, 0.5, False, day=0, bedtime=True, hour=23.0) == "plug"
    assert h.decide(3 * 3600.0, 0.9, True, hour=2.0) is None           # 2 am glance: stays on the cable
    assert h.decide(8 * 3600.0, 1.0, True, hour=7.5) == "unplug"        # morning pick-up
    h = ChargingHabit(seed=0, overnight_p=1.0)
    assert h.decide(0.0, 0.5, False, day=0, bedtime=True, hour=23.0) == "plug"
    h.on_failed("plug", 0.0)
    assert h.decide(60.0, 0.5, False, hour=23.0) is None                # waits a few minutes first
    assert h.decide(1300.0, 0.5, False, hour=23.4) == "plug"            # then plugs in for the night
    assert h.decide(5 * 3600.0, 0.9, True, hour=4.0) is None


def test_the_head_slides_in_the_pads_only_as_far_as_the_sleeve_flag_reaches():
    """Pushed on into the port's stop (or pulled home by the magnet) the head slides in the soft pinch - but only
    while the pads are still on the sleeve's flag (9 mm behind the pinch point, 16 mm ahead, 7 mm to either side,
    less a 2 mm pad margin): beyond, the hand has lost it (it stays on the magnet)."""
    import numpy as np
    from phonehand.model import charger as CH
    from phonehand.sim.charger import CableSim
    F = CH.flag_frame_in_head()
    for dw, dv, held in ((-5.0, 0.0, True), (-7.5, 0.0, False), (0.0, 4.5, True), (0.0, -5.5, False),
                         (13.0, 0.0, True), (14.5, 0.0, False)):
        c = CableSim(state="held", attached=True)
        T = CH.head_in_palm(0.0)
        d = dw * F[:3, 0] + dv * F[:3, 1]                  # the pinch point moved this far over the flag (head frame)
        T[:3, 3] = T[:3, 3] - T[:3, :3] @ d
        c.T_palm_head = T
        on, w, v = CH.pads_on_flag(T)
        assert abs(w - dw) < 1e-6 and abs(v - dv) < 1e-6 and on is held
        assert c._check_slip() is (not held)
        assert c.state == ("held" if held else "attached")
        if not held:
            assert c.T_palm_head is None and any("slid out of the pinch" in l for l in c.log)


@pytest.mark.slow
def test_a_head_that_slips_out_onto_the_magnet_is_reported_from_the_status_bar():
    """The head slides out of the pinch at the port (the magnet pulled it on): the hand says so, the agent looks
    at the status bar and finds the phone charging - plugged, reported true; no cable dropped."""
    from phonehand.brain.agent import Action, Agent, OracleBrain
    from phonehand.sim.e2e import World
    w = World(seed=0)
    real = w.arm.pinch_holding

    def slips():
        if w.cable.attached and w.cable.state == "held":
            w.cable.release(w.arm)                       # the pads lost the flag as the magnet took the head
        return real()
    w.arm.pinch_holding = slips
    ag = Agent(w.hands, OracleBrain(w.phone, []), w.see)
    rep = ag.execute(Action("plug_charger"))
    assert w.cable.attached and w.cable.state == "attached"
    assert rep.ok and "slipped out of the pinch" in rep.note and "went on" in rep.note
    assert not any("dropped" in l for l in w.cable.log)


def test_battery_tracks_its_lowest_level_inside_a_long_step():
    """A plug step lasts many minutes of battery time: the dip before charging starts must be counted."""
    from phonehand.sim.phone_ui import Battery
    b = Battery(level=0.30, time_scale=150.0)
    b.min_level = b.level
    b.advance(10.0)                           # 25 min of use: drains
    low = b.level
    b.plug(10.0, True)
    b.advance(20.0)                           # charging: rises again
    assert b.level > low
    assert b.min_level == pytest.approx(low)
