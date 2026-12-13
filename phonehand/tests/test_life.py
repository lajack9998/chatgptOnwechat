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


def test_rigid_stand_is_not_human():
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


@pytest.mark.slow
def test_plug_and_unplug_in_the_loop():
    from phonehand.sim.e2e import World
    w = World(seed=0)
    assert w.hands.plug_charger().ok
    w.hands._settle(1.0)
    assert w.cable.attached and w.phone.battery.charging
    assert w.hands.unplug_charger().ok
    w.hands._settle(0.5)
    assert w.cable.state == "docked" and not w.phone.battery.plugged
