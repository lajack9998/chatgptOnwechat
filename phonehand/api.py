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
    r.run_workflow("fleet/workflows/01_calculator.json")

A real robot: build its `hands` (motion.hands.Hands on the servo bus) and `see` (the calibrated eyes) and
pass them to `PhoneRobot(hands, see)`; everything else is the same code.

Workflow steps can also be commands instead of sentences (fleet/workflow.py): {"do": "charge"},
{"do": "stop_charging"}, {"do": "wait", "minutes": 30}, {"do": "home"}.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

import numpy as np

from .brain.agent import Action, Agent, AnthropicMessages, LLMBrain, LLMConfig, OpenAICompatible
from .skills import Recorder, SkillBrain, SkillLibrary, export_dataset, successful_pairs


@dataclass
class Result:
    ok: bool
    steps: int
    via: str                              # "llm" | "skill" | "skill+llm" | "command"
    teacher_calls: int = 0
    replayed: int = 0
    notes: List[str] = field(default_factory=list)
    log: List[dict] = field(default_factory=list)


class PhoneRobot:
    def __init__(self, hands, see: Callable[[], Optional[np.ndarray]], world=None, habit=None,
                 battery_clock: Optional[Callable[[], float]] = None, skills: Optional[SkillLibrary] = None):
        self.hands, self.see, self.world = hands, see, world
        self.habit = habit
        self.battery_clock = battery_clock
        self.habit_on = habit is not None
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
                     battery_clock=self.battery_clock)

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
        return self._do(Action("plug_charger"))

    def stop_charging(self):
        """Unplug the cable now and put it back in the dock."""
        return self._do(Action("unplug_charger"))

    def charging_habit(self, on: bool) -> None:
        """On: the robot plugs / unplugs by itself like a person (brain/habits.py).  Off: only your commands."""
        self.habit_on = bool(on) and self.habit is not None

    def battery(self):
        """(level 0..1, charging) as the eyes read the status bar, or None."""
        from .vision.statusbar import read_battery
        s = self.screen()
        rd = read_battery(s) if s is not None else None
        return None if rd is None else (rd.level, rd.charging)

    def wait(self, minutes: float) -> None:
        """Let time pass (in the simulator the phone's clock and battery jump ahead; on hardware: sleep)."""
        if self.world is not None:
            self.world.phone.idle(minutes * 60.0)
        else:
            time.sleep(minutes * 60.0)

    # ------------------------------------------------------------------ tasks
    def do(self, task: str, key: Optional[str] = None, max_steps: int = 30, use_skill: bool = True) -> Result:
        """Do a task.  With a learned skill for it, replay the skill (the LLM is asked only where the screen is not
        what the skill expects); otherwise the LLM does it.  A success is learned as the skill for next time."""
        key = key or task.strip()
        sk = self.skills.get(key) if use_skill else None
        teacher = self.brain_factory() if self.brain_factory is not None else None
        if sk is None and teacher is None:
            raise RuntimeError("no brain: connect_llm() or use_brain() first (or learn a skill)")
        brain = SkillBrain(sk, teacher) if sk is not None else teacher
        rec = Recorder(brain)
        ag = self._agent(rec)
        ok = ag.run(task, max_steps=max_steps)
        res = Result(ok, len(ag.log), "llm" if sk is None else ("skill+llm" if brain.teacher_calls else "skill"),
                     teacher_calls=getattr(brain, "teacher_calls", len(rec.pairs)), replayed=getattr(brain, "replayed", 0),
                     notes=[s.note for s in ag.log if s.note], log=ag.report())
        if sk is not None:
            self.skills.result(key, ok, brain.teacher_calls, brain.replayed)
        if ok and self.learn and (sk is None or brain.diverged):
            pairs, end = successful_pairs(rec, ag.log)
            self.skills.learn(key, pairs, end)
            if self.dataset:
                export_dataset(pairs, key)
        return res

    def run_workflow(self, wf: Union[str, "object"]) -> List[Result]:
        """Run a workflow (path or fleet.workflow.Workflow) step by step; stops at the first failed step."""
        from .fleet.workflow import Workflow
        if isinstance(wf, str):
            wf = Workflow.load(wf)
        out = []
        for i, st in enumerate(wf.steps):
            if st.do:
                out.append(self.command(st.do, st.minutes))
            else:
                task = f"岗位目标：{wf.goal}\n当前步骤（第 {i + 1}/{len(wf.steps)} 步）：{st.text}\n只完成当前这一步，完成后回复 done。"
                out.append(self.do(task, key=SkillLibrary.key(wf.name, st.text), max_steps=st.max_actions))
            if not out[-1].ok:
                break
        return out

    def command(self, what: str, minutes: float = 0.0) -> Result:
        fn = {"charge": self.charge, "stop_charging": self.stop_charging, "home": self.home}.get(what)
        if what == "wait":
            self.wait(minutes)
            return Result(True, 0, "command", notes=[f"waited {minutes:g} min"])
        if fn is None:
            return Result(False, 0, "command", notes=[f"unknown command {what!r}"])
        ok, note = fn()
        return Result(ok, 1, "command", notes=[note] if note else [])
