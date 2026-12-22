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


# ----------------------------------------------------------------------------- acceptance review round 1
class FlatPhone(FakePhone):
    """Like FakePhone, but the buttons are flat-coloured squares (like the simulator's app icons) with a label
    underneath: only the label and the square's border make a button recognisable."""

    def screen(self):
        img = np.full((H, W, 3), 235, np.uint8)
        img[:40] = 90
        for name, (cx, cy) in self.buttons().items():
            img[cy - 31:cy + 32, cx - 31:cx + 32] = 150 if name == "A" else 110
            r = np.random.default_rng({"A": 5, "B": 6}[name])
            lab = (r.random((3, 12)) > 0.5).astype(np.uint8) * 180 + 40
            img[cy + 40:cy + 49, cx - 36:cx + 36] = np.kron(lab, np.ones((3, 6), np.uint8))[..., None]
        if self.state == 2:
            img[500:600, 100:400] = 30
        return img


def test_flat_coloured_icons_with_a_label_are_learned_and_replayed(tmp_path):
    p1 = FlatPhone()
    r = _robot(p1, tmp_path)
    r.use_brain(lambda: Teacher(p1))
    res = r.do("open the app and press B")
    assert res.ok and res.learned
    p2 = FlatPhone(shift=(20, 15))
    r2 = _robot(p2, tmp_path)
    t2 = Teacher(p2)
    r2.use_brain(lambda: t2)
    res2 = r2.do("open the app and press B")
    assert res2.ok and res2.via == "skill" and t2.calls == 0 and p2.state == 2


def test_look_alike_buttons_get_a_bigger_picture():
    from phonehand.skills import _patch_px, PATCH_MM, distinctive_patch
    img = np.full((H, W, 3), 235, np.uint8)
    _button(img, 130, 300, 7)
    _button(img, 380, 300, 7)                                 # the same button twice ...
    img[350:360, 100:160] = 40                                # ... told apart only by what is under them
    p = distinctive_patch(img, 130, 300)
    assert p is not None and p.shape[0] > _patch_px(img.shape, PATCH_MM[0])
    assert distinctive_patch(np.full((H, W, 3), 235, np.uint8), 200, 500) is None   # a blank spot: nothing


class _World:
    def __init__(self, phone):
        self.phone = phone


def test_run_workflow_learns_only_when_the_expected_result_is_on_the_phone(tmp_path):
    wf = Workflow.from_dict({"name": "w", "steps": ["open the app and press B"], "expect": {"state": "99"}})
    p1 = FakePhone()
    r = PhoneRobot(FakeHands(p1), p1.screen, world=_World(p1), skills=SkillLibrary(str(tmp_path)))
    r.use_brain(lambda: Teacher(p1))
    out = r.run_workflow(wf)
    assert out.status == "failed" and out.verified is False and not out[-1].ok and not out[-1].learned
    assert r.skills.names() == []
    wf_ok = Workflow.from_dict({"name": "w", "steps": ["open the app and press B"], "expect": {"state": "2"}})
    p2 = FakePhone()
    r2 = PhoneRobot(FakeHands(p2), p2.screen, world=_World(p2), skills=SkillLibrary(str(tmp_path)))
    r2.use_brain(lambda: Teacher(p2))
    out2 = r2.run_workflow(wf_ok)
    assert out2.status == "verified" and out2[-1].learned and len(r2.skills.names()) == 1


class MissHands(FakeHands):
    """The first press lands on the phone, but the fingertip reports a miss."""

    def __init__(self, phone):
        super().__init__(phone)
        self.n = 0

    def tap_native(self, x, y):
        self.n += 1
        self.phone.tap(x, y)
        return TapReport((0.0, 0.0), ok=self.n != 1, note="" if self.n != 1 else "no contact felt")


class TrueTeacher(Teacher):
    """Decides from the phone's state (like the simulator's oracle): after a 'missed' press that the phone took,
    it moves on to the next button."""


def test_a_press_the_phone_took_is_kept_even_if_the_hand_reported_a_miss(tmp_path):
    p1 = FakePhone()
    r = PhoneRobot(MissHands(p1), p1.screen, skills=SkillLibrary(str(tmp_path)))
    r.use_brain(lambda: TrueTeacher(p1))
    res = r.do("open the app and press B")
    assert res.ok and res.learned
    assert len(r.skills.get("open the app and press B").steps) == 2      # both presses, not only the reported one
    p2 = FakePhone()
    r2 = _robot(p2, tmp_path)
    r2.use_brain(lambda: Teacher(p2))
    res2 = r2.do("open the app and press B")
    assert res2.ok and res2.via == "skill" and p2.state == 2


def test_the_end_check_sees_a_small_difference():
    from phonehand.skills import blocks_differ, small
    a = np.full((H, W, 3), 235, np.uint8)
    b = a.copy()
    b[200:240, 400:430] = 30                                   # one digit's worth of change
    assert blocks_differ(small(a), small(b)) and not blocks_differ(small(a), small(a.copy()))


def test_a_damaged_library_is_kept_aside_and_bad_entries_are_not_replayed(tmp_path):
    import json, os
    lib = SkillLibrary(str(tmp_path))
    os.makedirs(str(tmp_path), exist_ok=True)
    with open(lib.path, "w") as f:
        f.write("{not json")
    assert lib.names() == []
    assert any(n.startswith("skills.json.corrupt-") for n in os.listdir(str(tmp_path)))
    with open(lib.path, "w") as f:
        json.dump({"k": {"steps": [{"action": "tap", "x": "abc", "y": 1}]},
                   "k2": {"steps": [{"action": "tap", "x": 1, "y": 1, "patch": "!!notbase64"}]},
                   "k3": {"steps": [{"action": "launch_rocket"}]}}, f)
    assert lib.get("k") is None and lib.get("k2") is None and lib.get("k3") is None


def test_check_charging_command_reads_the_status_bar(monkeypatch):
    p = FakePhone()
    r = PhoneRobot(FakeHands(p), p.screen)
    monkeypatch.setattr(r, "battery", lambda: (0.5, True))
    assert r.command("check_charging", charging=True).ok
    assert not r.command("check_charging", charging=False).ok
    wf = Workflow.from_dict({"name": "c", "steps": [{"do": "check_charging", "charging": False}]})
    assert wf.steps[0].charging is False and wf.steps[0].do == "check_charging"
    with pytest.raises(ValueError):
        Workflow.from_dict({"name": "c", "steps": [{"do": "check_charging"}]})


def test_fingertip_skin_like_a_human_fingertip():
    """The simulated fingertip feels ~12 mN (a human ~10 mN), reports nothing off contact, re-zeroes its drift,
    and flags a slip shortly after the patch lets go."""
    from phonehand.model.tactile import HUMAN, SKIN
    from phonehand.sim.tactile import SkinSim
    assert SKIN.detect_n <= 1.5 * HUMAN.detect_n
    s = SkinSim(seed=3)
    off = [s.read(0.001 * i, 0.0).contact for i in range(400)]
    assert not any(off)
    light = [s.read(1.0 + 0.0025 * i, 0.020).contact for i in range(400)]
    assert sum(light) >= 0.97 * len(light)
    s.read(2.5, 0.0)                     # off contact: baseline re-zeroed
    r = s.read(2.6, 0.5, (0.05, 0.0), (0.0, 0.0))
    assert r.contact and abs(r.normal_n - 0.5) < 0.05 and abs(r.shear_n[0] - 0.05) < 0.02 and not r.slipping
    s.note_slip(3.0)
    assert not s.read(3.002, 0.4).slipping
    assert s.read(3.015, 0.4).slipping
    assert not s.read(3.2, 0.4).slipping
