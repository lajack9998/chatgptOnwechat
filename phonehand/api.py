"""Programmable back end: drive one robot from your own Python code.

    from phonehand.api import PhoneRobot
    r = PhoneRobot.sim(seed=0)                        # simulated robot (same eyes / hands / brain code)
    r.connect_llm("anthropic", MODEL, key)          # MODEL = any vision model name; or "openai" + base URL (GPT, Qwen-VL, Kimi ...)
    r.do("打开计算器，算 12+7")                         # LLM does it; a success is learned as a skill
    r.do("打开计算器，算 12+7")                         # replayed from the skill, the LLM only helps if needed
    r.charge();  r.stop_charging()                    # plug / unplug the magnetic cable by hand, now
    r.charging_habit(False)                           # no automatic plugging; only your commands
    print(r.battery())                                # what the eyes read on the status bar
    r.tap(590, 1700); r.swipe(590, 2000, 590, 900); r.home()   # native screen pixels
    out = r.run_workflow("fleet/workflows/01_calculator.json")   # out.status: verified / reported / failed / error

The low-cost robot: `PhoneRobot.lite("phonehand.local", TOKEN)`.  Another real robot: build its `hands` (motion.hands.Hands on the servo bus) and `see` (the calibrated eyes) and
pass them to `PhoneRobot(hands, see)`; everything else is the same code.

Workflow steps can also be commands instead of sentences (fleet/workflow.py): {"do": "charge"},
{"do": "stop_charging"}, {"do": "wait", "minutes": 30}, {"do": "home"},
{"do": "check_charging", "charging": true} (the eyes read the status bar's bolt).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

import numpy as np

from .brain.agent import Action, Agent, AnthropicMessages, LLMBrain, LLMConfig, OpenAICompatible
from .skills import (Recorder, SkillBrain, SkillLibrary, StepRun, book_and_learn, export_dataset,
                     successful_pairs)


@dataclass
class Result:
    ok: bool
    steps: int
    via: str                              # "llm" | "skill" | "skill+llm" | "command"
    teacher_calls: int = 0
    replayed: int = 0
    notes: List[str] = field(default_factory=list)
    log: List[dict] = field(default_factory=list)
    learned: bool = False                 # this run was stored as the skill for next time
    verified: Optional[bool] = None       # result check: True / False / None (nothing checked)


class WorkflowResult(list):
    """Step results of a workflow run, plus the overall status: verified / reported / failed / error."""
    status: str = ""
    verified: Optional[bool] = None


@dataclass
class _Run:
    result: "Result"
    step: StepRun
    status: str


class PhoneRobot:
    def __init__(self, hands, see: Callable[[], Optional[np.ndarray]], world=None, habit=None,
                 battery_clock: Optional[Callable[[], float]] = None, skills: Optional[SkillLibrary] = None):
        self.hands, self.see, self.world = hands, see, world
        self.habit = habit
        self.battery_clock = battery_clock
        self.habit_on = habit is not None
        self.icon_reader = getattr(world, "icon_reader", True)     # False: any phone, the LLM reads the battery
        self.brain_factory: Optional[Callable[[], object]] = None
        self.skills = skills if skills is not None else SkillLibrary()
        self.learn = True                 # store successful LLM runs as skills
        self.dataset = False              # also export (screenshot, action) pairs for fine-tuning

    # ------------------------------------------------------------------ construction
    @classmethod
    def sim(cls, seed: int = 0, battery_level: Optional[float] = None, **kw) -> "PhoneRobot":
        """A simulated robot (the charging habit is on).  battery_level: the phone's battery at the start (0..1)."""
        from .sim.e2e import World
        from .brain.habits import ChargingHabit
        w = World(seed=seed)
        bat = w.phone.battery
        if battery_level is not None:
            bat.level = float(battery_level)
        clock = lambda: bat.clock(w.arm.t)                 # noqa: E731
        return cls(w.hands, w.see, world=w, habit=ChargingHabit(seed=seed), battery_clock=clock, **kw)

    @classmethod
    def lite(cls, host: str, token: str, seed: Optional[int] = None, **kw) -> "PhoneRobot":
        """The low-cost robot (docs/LITE.md), already set up with `python -m phonehand.lite.run`."""
        from .brain.habits import ChargingHabit
        from .lite.robot import Device, LiteWorld, Setup
        habit = ChargingHabit(seed=int(time.time()) if seed is None else seed)
        w = LiteWorld(Device(host, token), Setup.load(), habit)
        w.hands.resume()                                     # after a `stop`: a person started this program
        return cls(w.hands, w.see, world=w, habit=habit, **kw)

    def connect_llm(self, kind: str, model: str, key: str, base: str = "") -> str:
        """kind 'anthropic' (Claude) or 'openai' (any OpenAI-compatible vision model).  Returns the test reply.
        The key stays in this process's memory."""
        base = base or ("https://api.anthropic.com" if kind == "anthropic" else "https://api.openai.com/v1")
        cfg = LLMConfig(kind, model, key, base.rstrip("/"))
        prov = AnthropicMessages(cfg) if kind == "anthropic" else OpenAICompatible(cfg)
        reply = prov.complete("Reply with OK.", [], "ping", np.zeros((8, 8, 3), np.uint8))
        self.brain_factory = lambda: LLMBrain(prov)
        return reply

    def use_brain(self, factory: Callable[[], object]) -> None:
        """Any object with decide(task, screen, history) -> Action, e.g. the simulator's OracleBrain."""
        self.brain_factory = factory

    def _agent(self, brain) -> Agent:
        return Agent(self.hands, brain, self.see, habit=self.habit if self.habit_on else None,
                     battery_clock=self.battery_clock, icon_reader=self.icon_reader)

    # ------------------------------------------------------------------ direct commands
    def screen(self) -> Optional[np.ndarray]:
        self.hands.park()
        self.hands.update_phone()
        return self.see()

    def _do(self, a: Action):
        ag = self._agent(None)
        rep = ag.execute(a)
        return rep is None or bool(rep.ok), "" if rep is None else rep.note

    def tap(self, x: float, y: float):
        return self._do(Action("tap", x=x, y=y))

    def long_press(self, x: float, y: float):
        return self._do(Action("long_press", x=x, y=y))

    def swipe(self, x: float, y: float, x2: float, y2: float):
        return self._do(Action("swipe", x=x, y=y, x2=x2, y2=y2))

    def home(self):
        return self._do(Action("home"))

    def charge(self):
        """Plug the magnetic cable in now (the hand does it, like a person)."""
        renew = getattr(self.hands, "keep_charging", None)       # low-cost edition: coil already on, more time
        try:
            if renew is not None and renew():
                return True, "already charging, time renewed"
        except RuntimeError as e:                                 # Wi-Fi lost
            return False, str(e)
        return self._do(Action("plug_charger"))

    def stop_charging(self):
        """Unplug the cable now and put it back in the dock."""
        return self._do(Action("unplug_charger"))

    def charging_habit(self, on: bool) -> None:
        """On: the robot plugs / unplugs by itself like a person (brain/habits.py).  Off: only your commands."""
        self.habit_on = bool(on) and self.habit is not None

    def battery(self):
        """(level 0..1, charging) as the eyes read the status bar, or None."""
        if not self.icon_reader:
            if self.brain_factory is None:
                return None
            level, charging = self.world.glance(self.brain_factory())
            return None if level is None or charging is None else (level, charging)
        from .vision.statusbar import read_battery
        s = self.screen()
        rd = read_battery(s) if s is not None else None
        return None if rd is None else (rd.level, rd.charging)

    def wait(self, minutes: float) -> None:
        """Let time pass (in the simulator the phone's clock and battery jump ahead; on hardware: sleep)."""
        if hasattr(self.world, "phone"):
            self.world.phone.idle(minutes * 60.0)
        else:
            # the low-cost board ends a charge that nobody renews: do so while waiting (its 6 h limit still applies)
            renew = getattr(self.hands, "keep_charging", lambda: None)
            end = time.monotonic() + minutes * 60.0
            while (left := end - time.monotonic()) > 0:
                try:
                    renew()
                except RuntimeError as e:                    # Wi-Fi lost for a moment: next time
                    if type(e).__name__ == "Stopped":        # lite/robot.py: this program may not go on
                        raise
                time.sleep(min(left, 600.0))

    # ------------------------------------------------------------------ tasks
    def do(self, task: str, key: Optional[str] = None, max_steps: int = 30, use_skill: bool = True,
           check: Optional[Callable[[], Optional[bool]]] = None) -> Result:
        """Do a task.  With a learned skill for it, replay the skill (the LLM is asked only where the screen is not
        what the skill expects); otherwise the LLM does it.  A success is learned as the skill for next time.

        check: optional test of the result (True / False / None = cannot tell), run after the brain says done; a
        False makes the task failed and nothing is learned.  `Result.learned` says whether a skill was stored."""
        o = self._run(task, key or task.strip(), max_steps, use_skill)
        status = o.status
        if status == "reported" and check is not None:
            v = check()
            o.result.verified = v
            if v is False:
                o.result.ok, o.step.ok, status = False, False, "failed"
                o.result.notes.append("the brain said done, but the check failed")
            elif v:
                status = "verified"
        self._book([o], status)
        return o.result

    def _run(self, task: str, key: str, max_steps: int, use_skill: bool) -> "_Run":
        sk = self.skills.get(key) if use_skill else None
        teacher = self.brain_factory() if self.brain_factory is not None else None
        if sk is None and teacher is None:
            raise RuntimeError("no brain: connect_llm() or use_brain() first (or learn a skill)")
        sb = SkillBrain(sk, teacher) if sk is not None else None
        rec = Recorder(sb if sb is not None else teacher)
        ag = self._agent(rec)
        ok = ag.run(task, max_steps=max_steps)
        res = Result(ok, len(ag.log), "llm" if sb is None else ("skill+llm" if sb.teacher_calls else "skill"),
                     teacher_calls=len(rec.pairs) if sb is None else sb.teacher_calls,
                     replayed=0 if sb is None else sb.replayed,
                     notes=[s.note for s in ag.log if s.note], log=ag.report())
        pairs, end = successful_pairs(rec, ag.log)
        status = "error" if getattr(ag, "gave_up_on_brain", False) else ("reported" if ok else "failed")
        return _Run(res, StepRun(key, pairs, end, sb, ok), status)

    def _book(self, runs: List["_Run"], status: str) -> None:
        """Book replayed skills and learn new ones by the overall result (skills.book_and_learn)."""
        keys = set(book_and_learn(self.skills, [r.step for r in runs], status, learn=self.learn))
        for r in runs:
            r.result.learned = r.step.key in keys
            if r.result.learned and self.dataset:
                export_dataset(r.step.pairs, r.step.key)

    def run_workflow(self, wf: Union[str, "object"]) -> "WorkflowResult":
        """Run a workflow (path or fleet.workflow.Workflow) step by step; stops at the first failed step.

        Like a fleet station: at the end the workflow's `expect` is checked against the phone (the simulated
        phone; a real phone cannot be read, then the result is "reported").  Skills are learned only from a
        workflow that ended verified or reported.  Returns the step results (a list) with .status and .verified."""
        from .fleet.workflow import Workflow, check_expect
        if isinstance(wf, str):
            wf = Workflow.load(wf)
        phone = getattr(self.world, "phone", None)
        start = {str(v): getattr(phone, str(v), None) for k, v in wf.expect.items() if k == "toggled"}
        out = WorkflowResult()
        runs: List[_Run] = []
        status = ""
        for i, st in enumerate(wf.steps):
            if st.do:
                out.append(self.command(st.do, st.minutes, st.charging))
            else:
                task = f"岗位目标：{wf.goal}\n当前步骤（第 {i + 1}/{len(wf.steps)} 步）：{st.text}\n只完成当前这一步，完成后回复 done。"
                o = self._run(task, SkillLibrary.key(wf.name, st.text), st.max_actions, True)
                runs.append(o)
                out.append(o.result)
                if o.status == "error":
                    status = "error"
            if not out[-1].ok:
                break
        if not status:
            if not out[-1].ok:
                status = "failed"
            else:
                v = check_expect(wf.expect, phone, start)
                out.verified = v
                if v is False:                       # the brain said done, the phone disagrees: the last step failed
                    status = "failed"
                    out[-1].ok = False
                    out[-1].notes.append(f"the brain said done, but the phone does not show {wf.expect}")
                    if runs and runs[-1].result is out[-1]:
                        runs[-1].step.ok = False
                else:
                    status = "verified" if v else "reported"
        out.status = status
        self._book(runs, status)
        return out

    def command(self, what: str, minutes: float = 0.0, charging: Optional[bool] = None) -> Result:
        fn = {"charge": self.charge, "stop_charging": self.stop_charging, "home": self.home}.get(what)
        if what == "wait":
            self.wait(minutes)
            return Result(True, 0, "command", notes=[f"waited {minutes:g} min"])
        if what == "check_charging":                     # what the eyes see on the status bar, not the phone's word
            rd = self.battery()
            if rd is None:
                return Result(False, 0, "command", notes=["status bar battery icon not readable"])
            ok = charging is None or bool(rd[1]) == bool(charging)
            return Result(ok, 0, "command", notes=[f"status bar: {rd[0] * 100:.0f}%, {'charging' if rd[1] else 'not charging'}"])
        if fn is None:
            return Result(False, 0, "command", notes=[f"unknown command {what!r}"])
        ok, note = fn()
        return Result(ok, 1, "command", notes=[note] if note else [])
