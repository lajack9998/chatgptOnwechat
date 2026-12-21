"""Skills learned from a teacher brain and replayed without it (phonehand/skills.py, phonehand/api.py), and the
workflow command steps (charge / stop_charging / wait / home)."""
import numpy as np
import pytest

from phonehand.brain.agent import NX, NY, Action
from phonehand.motion.hands import TapReport
from phonehand.skills import MAX_FAILS, SkillLibrary
from phonehand.api import PhoneRobot
from phonehand.fleet.workflow import Workflow

H, W = 1112, 512                           # rectified screen (8 px/mm)


def _button(img, cx, cy, seed):
    r = np.random.default_rng(seed)
    pat = (r.random((9, 9)) > 0.5).astype(np.uint8) * 200 + 20
    tile = np.kron(pat, np.ones((7, 7), np.uint8))           # 63 px textured button
    y0, x0 = cy - 31, cx - 31
    img[y0:y0 + 63, x0:x0 + 63] = tile[..., None]


class FakePhone:
    """Three screens: home (button A) -> app (button B) -> result.  A pop-up can be put in front once."""

    def __init__(self, shift=(0, 0), popup=False):
        self.state, self.shift, self.popup = 0, shift, popup
        self.taps = []

    def buttons(self):
        dx, dy = self.shift
        if self.popup:
            return {"close": (256, 560)}
        return {0: {"A": (130 + dx, 400 + dy)}, 1: {"B": (380 + dx, 800 + dy)}, 2: {}}[self.state]

    def screen(self):
        img = np.full((H, W, 3), 235, np.uint8)
        img[:40] = 90                                         # status bar
        if self.popup:
            img[300:820, 60:450] = 120
            _button(img, 256, 560, 99)
            return img
        for name, (cx, cy) in self.buttons().items():
            _button(img, cx, cy, {"A": 1, "B": 2}[name])
        if self.state == 2:
            img[500:600, 100:400] = 30
        return img

    def tap(self, x, y):
        xi, yi = x * W / NX, y * H / NY
        self.taps.append((xi, yi))
        for name, (cx, cy) in self.buttons().items():
            if abs(xi - cx) < 30 and abs(yi - cy) < 30:
                if name == "close":
                    self.popup = False
                else:
                    self.state += 1
                return True
        return True


class FakeHands:
    def __init__(self, phone):
        self.phone = phone

    def park(self):
        pass

    def update_phone(self):
        pass

    def tap_native(self, x, y):
        self.phone.tap(x, y)
        return TapReport((0.0, 0.0))


class Teacher:
    """Stands in for the big model: finds the buttons from the fake phone's truth."""

    def __init__(self, phone):
        self.phone, self.calls = phone, 0

    def decide(self, task, screen, history):
        self.calls += 1
        b = self.phone.buttons()
        if not b:
            return Action("done")
        cx, cy = next(iter(b.values()))
        return Action("tap", x=cx * NX / W, y=cy * NY / H)


def _robot(phone, tmp_path):
    r = PhoneRobot(FakeHands(phone), phone.screen, skills=SkillLibrary(str(tmp_path)))
    return r


def test_a_teacher_run_is_learned_and_replayed_without_the_teacher(tmp_path):
    p1 = FakePhone()
    r = _robot(p1, tmp_path)
    t1 = Teacher(p1)
    r.use_brain(lambda: t1)
    res = r.do("open the app and press B")
    assert res.ok and res.via == "llm" and t1.calls == 3
    assert r.skills.get("open the app and press B") is not None
    # a second phone, the same UI moved 25 px: the skill finds the buttons by their look, no teacher call
    p2 = FakePhone(shift=(25, -20))
    r2 = _robot(p2, tmp_path)
    t2 = Teacher(p2)
    r2.use_brain(lambda: t2)
    res2 = r2.do("open the app and press B")
    assert res2.ok and res2.via == "skill" and t2.calls == 0 and res2.replayed == 2
    assert p2.state == 2
    sk = r2.skills.get("open the app and press B")
    assert sk.ok_runs == 1 and sk.teacher_calls_saved == 2


def test_an_unknown_screen_is_handed_to_the_teacher_and_the_skill_relearned(tmp_path):
    p1 = FakePhone()
    r = _robot(p1, tmp_path)
    r.use_brain(lambda: Teacher(p1))
    assert r.do("task").ok
    p2 = FakePhone(popup=True)
    r2 = _robot(p2, tmp_path)
    t2 = Teacher(p2)
    r2.use_brain(lambda: t2)
    res = r2.do("task")
    assert res.ok and res.via == "skill+llm" and t2.calls >= 1
    # the run with the pop-up was learned (close it, then A, then B): the next pop-up needs no teacher
    p3 = FakePhone(popup=True)
    r3 = PhoneRobot(FakeHands(p3), p3.screen, skills=SkillLibrary(str(tmp_path)))
    res3 = r3.do("task")
    assert res3.ok and res3.via == "skill" and p3.state == 2
    # without a teacher, a skill that does not fit the screen (no pop-up to close now) fails honestly instead
    # of tapping blind; with no skill and no brain at all there is nothing to run
    p4 = FakePhone()
    r4 = PhoneRobot(FakeHands(p4), p4.screen, skills=SkillLibrary(str(tmp_path)))
    res4 = r4.do("task")
    assert not res4.ok and p4.taps == []
    with pytest.raises(RuntimeError):
        PhoneRobot(FakeHands(p4), p4.screen, skills=SkillLibrary(str(tmp_path / "empty"))).do("task")


def test_a_skill_that_keeps_failing_is_dropped(tmp_path):
    p1 = FakePhone()
    r = _robot(p1, tmp_path)
    r.use_brain(lambda: Teacher(p1))
    assert r.do("task").ok
    for _ in range(MAX_FAILS):
        r.skills.result("task", False, 0, 0)
    assert r.skills.get("task") is None


def test_workflow_command_steps():
    wf = Workflow.from_dict({"name": "充电测试", "steps": [{"do": "charge"}, {"do": "wait", "minutes": 30},
                                                           "打开设置看电量", {"do": "stop_charging"}]})
    assert [s.do for s in wf.steps] == ["charge", "wait", "", "stop_charging"]
    assert wf.steps[1].minutes == 30 and "30" in wf.steps[1].text
    with pytest.raises(ValueError):
        Workflow.from_dict({"name": "x", "steps": [{"do": "format_phone"}]})
    with pytest.raises(ValueError):
        Workflow.from_dict({"name": "x", "steps": [{"do": "wait", "minutes": -5}]})


def test_charge_commands_reach_the_hands(tmp_path):
    calls = []

    class H(FakeHands):
        def plug_charger(self):
            calls.append("plug")
            return TapReport((0.0, 0.0))

        def unplug_charger(self):
            calls.append("unplug")
            return TapReport((0.0, 0.0), ok=False, note="pinch missed")

    p = FakePhone()
    r = PhoneRobot(H(p), p.screen, skills=SkillLibrary(str(tmp_path)))
    assert r.charge() == (True, "")
    assert r.stop_charging() == (False, "pinch missed")
    assert r.command("charge").ok and calls == ["plug", "unplug", "plug"]
    assert not r.command("format_phone").ok


def test_workflow_round_trip_keeps_sentences_and_commands():
    from phonehand.fleet.workflow import Workflow
    wf = Workflow.from_dict({"name": "w", "steps": ["打开计算器", {"do": "charge"}, {"do": "wait", "minutes": 5}]})
    back = Workflow.from_dict(wf.to_dict())
    assert [(s.do, s.text, s.minutes) for s in back.steps] == [(s.do, s.text, s.minutes) for s in wf.steps]
    assert back.steps[0].do == "" and back.steps[1].do == "charge" and back.steps[2].minutes == 5
