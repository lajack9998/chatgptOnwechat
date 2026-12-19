"""Hand skills in the simulated world, judged by the simulator's ground truth (true contact force, the
phone's own touch log, true clearances), not by what the hand believes."""
import numpy as np
import pytest

from phonehand.sim import e2e

pytestmark = pytest.mark.slow          # ~1 min: a simulated world with both hands and the eyes


@pytest.fixture(scope="module")
def world():
    w = e2e.World(seed=0)
    assert w.hands.update_phone()
    w.hands.park()
    return w


def _gesture(w, fn):
    n0 = len(w.arm.touches)
    w.arm.peak_pad_n = 0.0
    rep = fn()
    return rep, w.arm.touches[n0:], w.arm.peak_pad_n


# (-22.8, -43.9): the calculator's "C", where the tucked thumb of the tapping fist passes the holding fingers
@pytest.mark.parametrize("uv", [(0.0, 0.0), (-15.0, 30.0), (20.0, -40.0), (-22.8, -43.9)])
def test_tap_is_one_clean_touch_at_human_force(world, uv):
    rep, touches, peak = _gesture(world, lambda: world.hands.tap(*uv))
    assert rep.ok, rep.note
    assert rep.contacts == 1
    downs = [t for t in touches if t[0] == "down"]
    ups = [t for t in touches if t[0] == "up"]
    assert len(downs) == 1 and len(ups) == 1                 # the phone saw exactly one touch
    assert 0.2 <= peak <= 1.5                                 # a light human tap, not a poke
    assert ups[0][3] - downs[0][3] < 0.5                      # a tap, not a long press
    # after lift-off the pad is off the glass and stays off
    world.hands._settle(0.2)
    assert world.arm.true_pad_force() == 0.0


def test_swipe_is_one_stroke(world):
    rep, touches, peak = _gesture(world, lambda: world.hands.swipe(0.0, 30.0, 0.0, -10.0))
    assert rep.ok, rep.note
    assert sum(t[0] == "down" for t in touches) == 1 and sum(t[0] == "up" for t in touches) == 1
    assert peak <= 3.0                                        # stick-slip peaks; mean force is lower


def test_hands_never_meet_and_the_fist_stays_off_the_glass(world):
    # after the gestures above (module-scoped world): true-world monitors of the simulator
    assert world.arm.hands_overlap_max_mm <= 1.0
    assert world.arm.fist_glass_min_mm > 0.0


def test_back_out_never_goes_down(world):
    h = world.hands
    assert h.goto(0.0, 0.0, 10.0)
    n0 = float(h.planner.pad_unv(h.q)[2])
    h._back_out()
    assert float(h.planner.pad_unv(h.q)[2]) >= n0 - 0.2


def test_engaged_hold_keeps_the_phone_within_a_few_mm(world):
    """While the other hand works on the screen the holding hand keeps the phone steadier."""
    arm = world.arm
    arm.engage(True)
    try:
        world.hands._settle(0.5)
        T0 = arm.true_phone_world()
        d = []
        for _ in range(10):
            world.hands._settle(0.2)
            d.append(np.linalg.norm(arm.true_phone_world()[:3, 3] - T0[:3, 3]))
        assert max(d) < 5.0
    finally:
        arm.engage(False)


def test_glass_nearer_than_the_eyes_think_is_met_by_the_guarded_press():
    """The eyes put the glass 2 mm too far away (a pose bias along the screen normal): the finger meets it early,
    in the force-guarded part of the press, and stops there - one touch at a light force, no poke, no second
    touch.  (Larger biases may make the hand give the tap up, reported as failed, but never touch twice.)"""
    w = e2e.World(seed=0)
    h = w.hands
    orig = h.locate_phone

    def biased():
        T = orig()
        if T is None:
            return T
        T = T.copy()
        T[:3, 3] = T[:3, 3] - 2.0 * T[:3, 2]
        return T
    h.locate_phone = biased
    assert h.update_phone()
    h.park()
    for uv in ((0.0, 0.0), (-15.0, 30.0)):
        rep, touches, peak = _gesture(w, lambda: h.tap(*uv))
        assert rep.ok, rep.note
        assert [t[0] for t in touches] == ["down", "up"]
        assert peak <= 1.5
