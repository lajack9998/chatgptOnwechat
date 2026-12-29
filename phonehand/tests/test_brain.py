import numpy as np

from phonehand.brain.agent import NX, NY, Action, OracleBrain, parse_action
from phonehand.sim.phone_ui import Phone


def test_parse_action_scales_to_native():
    a = parse_action('sure: {"thought": "tap 7", "action": "tap", "x": 100, "y": 200}', 2.0, 3.0)
    assert a.action == "tap" and a.x == 200 and a.y == 600 and a.valid()


def test_parse_action_garbage_is_invalid():
    assert parse_action("I cannot see anything").action == "invalid"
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
    # a flick from the bottom edge (the touch screen reports moves all along, ~120 Hz): home
    ph.touch("down", NX / 2, NY - 40, 1)
    for k in range(1, 25):
        ph.touch("move", NX / 2, NY - 40 - 27.5 * k, 1 + k / 120)
    ph.touch("up", NX / 2, NY - 700, 1.2)
    assert ph.screen == "home"
    # the same swipe brought to rest before lifting: app switcher, not home
    ph.screen = "Settings"
    ph.touch("down", NX / 2, NY - 40, 2)
    for k in range(1, 25):
        ph.touch("move", NX / 2, NY - 40 - 27.5 * k, 2 + k / 120)
    ph.touch("up", NX / 2, NY - 700, 2.4)
    assert ph.screen == "Settings"


def test_llm_reply_validation():
    from phonehand.brain.agent import parse_action, NX, NY
    assert parse_action('{"action":"tap"}').action == "invalid"              # never a tap at (0, 0)
    assert parse_action('{"action":"tap","x":null,"y":3}').action == "invalid"
    assert parse_action('{"action":"swipe","x":1,"y":2,"x2":3,"y2":"nan"}').action == "invalid"
    assert parse_action("no json here").action == "invalid"
    a = parse_action('note {"thought":"x"} then {"action":"tap","x":10,"y":20}', 2.0, 2.0)
    assert (a.action, a.x, a.y) == ("tap", 20.0, 40.0)
    a = parse_action('{"action":"tap","x":540,"y":1173.4}', NX / 540, NY / 1173)   # a hair past the edge: clipped
    assert a.valid() and a.y == NY


def test_agent_survives_bad_replies_and_api_errors():
    from phonehand.brain.agent import Agent, LLMBrain

    class Hands:
        def park(self): pass
        def update_phone(self): return True

    class Flaky:
        n = 0
        def complete(self, system, hist, text, img):
            self.n += 1
            if self.n == 1:
                raise OSError("connection reset")
            if self.n == 2:
                assert "rejected" not in text
                return "I think you should tap the button"
            assert "rejected" in text                 # the model is told why its reply was refused
            return '{"action":"done","thought":"ok"}'
    ag = Agent(Hands(), LLMBrain(Flaky()), lambda: np.zeros((100, 50, 3), np.uint8))
    assert ag.run("t", 10)
    assert [s.action.action for s in ag.log] == ["wait", "wait", "done"]
    assert not ag.log[0].ok and not ag.log[1].ok

    class Garbage:
        def complete(self, *a): return "?"
    ag = Agent(Hands(), LLMBrain(Garbage()), lambda: np.zeros((100, 50, 3), np.uint8))
    assert not ag.run("t", 10) and ag.log[-1].action.action == "fail" and len(ag.log) == 3


def test_oracle_notices_an_app_that_did_not_open():
    from phonehand.brain.agent import OracleBrain
    from phonehand.sim.phone_ui import Phone
    ph = Phone()
    b = OracleBrain(ph, ["Settings", "@scroll:Dark mode", "Dark mode"])
    img = np.zeros((10, 10, 3), np.uint8)
    a = b.decide("t", img, [])
    assert a.action == "tap" and a.thought == "tap Settings"
    # the tap did nothing: still home -> the same icon again, not a scroll on the home screen
    a = b.decide("t", img, [a])
    assert a.action == "tap" and a.thought == "tap Settings"
    # it opened another app: go home first
    ph.screen = "Notes"
    a = b.decide("t", img, [a])
    assert a.action == "home"
    ph.screen = "home"
    a = b.decide("t", img, [a])
    assert a.action == "tap" and a.thought == "tap Settings"
    # a third failure gives the task up
    a = b.decide("t", img, [a])
    assert a.action == "fail"


def test_a_tap_reported_failed_is_not_repeated_if_the_screen_took_it():
    """The finger can touch the glass more lightly than the fingertip sensor feels: the hand reports the tap as
    not done while the phone took it.  The plan looks at the screen before tapping the key again."""
    from phonehand.brain.agent import OracleBrain
    from phonehand.sim.phone_ui import Phone
    ph = Phone()
    ph.screen = "Calculator"
    b = OracleBrain(ph, ["1", "2", "="])
    before = ph.render(0.5)
    a = b.decide("t", before, [])
    assert a.thought == "tap 1"
    b.on_failed(a, "glass not felt")
    # the phone took it after all: the display changed -> on to the next key
    e = {x.label: x for x in ph.elements()}["1"]
    x0, y0, x1, y1 = e.box
    ph.touch("down", (x0 + x1) / 2, (y0 + y1) / 2, 1.0)
    ph.touch("up", (x0 + x1) / 2, (y0 + y1) / 2, 1.1)
    a = b.decide("t", ph.render(0.5), [a])
    assert a.thought == "tap 2"
    # this one really did nothing: same screen -> the same key again
    b.on_failed(a, "glass not felt")
    a = b.decide("t", ph.render(0.5), [a])
    assert a.thought == "tap 2"
