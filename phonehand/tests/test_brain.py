import numpy as np

from phonehand.brain.agent import NX, NY, Action, OracleBrain, parse_action
from phonehand.sim.phone_ui import Phone


def test_parse_action_scales_to_native():
    a = parse_action('sure: {"thought": "tap 7", "action": "tap", "x": 100, "y": 200}', 2.0, 3.0)
    assert a.action == "tap" and a.x == 200 and a.y == 600 and a.valid()


def test_parse_action_garbage_is_fail():
    assert parse_action("I cannot see anything").action == "fail"
    assert not Action("tap", -5, 10).valid()
    assert not Action("explode").valid()


def test_oracle_plans_calculator():
    ph = Phone()
    b = OracleBrain(ph, ["Calculator", "1", "+", "2", "="])
    for _ in range(6):
        a = b.decide("", np.zeros((10, 10, 3)), [])
        if a.action == "done":
            break
        assert a.action == "tap"
        ph.touch("down", a.x, a.y, 0.0)
        ph.touch("up", a.x, a.y, 0.05)
    assert ph.calc_display == "3"


def test_phone_home_gesture_and_scroll():
    ph = Phone()
    ph.screen = "Settings"
    ph.touch("down", NX / 2, NY * 0.7, 0)
    ph.touch("move", NX / 2, NY * 0.4, 0.1)
    ph.touch("up", NX / 2, NY * 0.4, 0.2)
    assert ph.scroll > 0
    ph.touch("down", NX / 2, NY - 40, 1)
    ph.touch("up", NX / 2, NY - 700, 1.2)
    assert ph.screen == "home"
