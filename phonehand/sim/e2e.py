"""Closed-loop end-to-end simulation: brain -> hands -> servos -> finger on glass -> phone UI -> eyes.

    python -m phonehand.sim.e2e                      # oracle brain, 3 tasks, prints a report
    python -m phonehand.sim.e2e --llm                # same with the configured vision LLM (needs API key)
    python -m phonehand.sim.e2e --phone-err 1.5 --calib 6 --seed 3

The world is deliberately imperfect: the real phone sits up to a few mm / degrees away from where the
layout says (the eyes must find it), every servo zero is off by a few encoder steps, servos have
backlash and slew limits, and the camera images have noise and blur.  Each tap is aimed by visual
servoing on the fingernail fiducial; the report gives task success and the touch error in mm.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..model import params as P
from ..model import scene as SC
from ..motion.hands import Hands
from ..motion.hold import LiveHold, compare_to_human, imu_metrics
from ..vision import tracking as TR
from ..vision.camera import stereo_rig
from ..brain.agent import Agent, LLMBrain, OracleBrain, make_provider
from .phone_ui import NX, NY, Phone
from .charger import CableSim
from .robot import SimRightArm
from .world import render_view

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


@dataclass
class Task:
    text: str
    plan: List[str]
    success: callable


TASKS = [
    Task("用计算器算 12+7 / compute 12+7 on the calculator", ["Calculator", "C", "1", "2", "+", "7", "="],
         lambda ph: ph.screen == "Calculator" and ph.calc_display == "19"),
    Task("给 Bob 发消息 hi / send the message 'hi' to Bob", ["Messages", "Bob", "h", "i", "Send"],
         lambda ph: ("Bob", "hi") in ph.sent),
    Task("打开深色模式 / turn on dark mode in Settings", ["Settings", "@scroll:Dark mode", "Dark mode"],
         lambda ph: ph.dark_mode),
]


@dataclass
class World:
    seed: int = 0
    phone_err: Tuple[float, ...] = (1.5, -1.0, 0.5, 0.6, -0.6, 1.0)
    calib_err_steps: int = 5
    cam_scale: float = 0.5
    noise: float = 2.0
    held: bool = True                 # the left hand holds the phone in mid-air (sway, tremor, tap dip)

    def __post_init__(self):
        self.sc = SC.build_scene()
        self.phone = Phone()
        hold = LiveHold(sc=self.sc, seed=self.seed + 100) if self.held else None
        self.cable = CableSim()
        self.arm = SimRightArm(self.sc, self.phone, phone_err=self.phone_err,
                               calib_err_steps=self.calib_err_steps, seed=self.seed, hold=hold, cable=self.cable)
        self.cams = stereo_rig(self.sc, self.cam_scale)
        self.rng = np.random.default_rng(self.seed)
        self.segs = P.FINGERS["index"].segments
        self.hands = Hands(self.arm, self.sc, self.eyes, self.cams)

    def eyes(self):
        Tp = self.arm.true_phone_world()
        scr = self.phone.render(0.5)
        F = self.arm.finger_frames_world()
        return tuple(render_view(c, Tp, scr, F, self.segs, noise=self.noise, blur=0.6, rng=self.rng)
                     for c in self.cams)

    def see(self) -> Optional[np.ndarray]:
        """What the brain gets: the left eye's view of the display, rectified to the screen's own pixel grid."""
        il, _ = self.eyes()
        pose = TR.phone_pose(TR.detect(il), self.cams[0])
        if pose is None:
            return None
        bgr = TR.rectify(il, pose, self.cams[0], px_per_mm=8.0)
        return bgr[:, :, ::-1].copy()


def tap_errors(world: World, agent: Agent) -> List[float]:
    """Touch-down position vs the commanded target (mm), for every tap the brain asked for."""
    downs = [(x, y) for k, x, y, _ in world.arm.touches if k == "down"]
    errs = []
    k = 0
    for s in agent.log:
        a = s.action
        if a.action not in ("tap", "long_press", "swipe", "home"):
            continue
        if not s.ok and a.action in ("tap", "long_press"):
            continue                                   # the hand reported nothing was pressed
        if k >= len(downs):
            break
        if a.action in ("tap", "long_press"):
            dx, dy = downs[k][0] - a.x, downs[k][1] - a.y
            u0, v0 = TR.native_px_to_mm(a.x, a.y)
            u1, v1 = TR.native_px_to_mm(a.x + dx, a.y + dy)
            errs.append(math.hypot(u1 - u0, v1 - v0))
        k += 1
    return errs


def run(seed: int = 0, phone_err=None, calib: int = 5, llm: bool = False, tasks: List[Task] = TASKS,
        max_steps: int = 25, verbose: bool = True) -> Dict:
    world = World(seed=seed, calib_err_steps=calib,
                  **({} if phone_err is None else {"phone_err": tuple(phone_err)}))
    results = []
    all_err: List[float] = []
    for t in tasks:
        brain = LLMBrain(make_provider()) if llm else OracleBrain(world.phone, list(t.plan))
        agent = Agent(world.hands, brain, world.see)
        n0 = len(world.arm.touches)
        ok_loop = agent.run(t.text, max_steps)
        ok = bool(t.success(world.phone))
        errs = tap_errors_since(world, agent, n0)
        all_err += errs
        misses = sum(1 for l in world.phone.log if l.startswith("tap miss"))
        results.append({"task": t.text, "success": ok, "agent_done": ok_loop, "steps": len(agent.log),
                        "tap_err_mm": [round(e, 3) for e in errs], "phone_log": list(world.phone.log),
                        "steps_detail": agent.report()})
        if verbose:
            print(f"[{'OK ' if ok else 'BAD'}] {t.text}: {len(agent.log)} steps, "
                  f"tap error mean {np.mean(errs) if errs else float('nan'):.2f} mm, "
                  f"max {max(errs) if errs else float('nan'):.2f} mm, misses so far {misses}")
        world.phone.log.clear()
    summary = {"seed": seed, "phone_err": list(world.phone_err), "calib_err_steps": calib,
               "tasks_ok": sum(r["success"] for r in results), "tasks": len(results),
               "tap_err_mean_mm": float(np.mean(all_err)) if all_err else None,
               "tap_err_p95_mm": float(np.percentile(all_err, 95)) if all_err else None,
               "tap_err_max_mm": float(np.max(all_err)) if all_err else None, "results": results}
    return summary


def run_charging(seed: int = 0, start_level: float = 0.33, time_scale: float = 150.0, rounds: int = 2,
                 verbose: bool = True) -> Dict:
    """Everyday use with the battery running down and the robot's own charging habit deciding when to
    plug the magnetic cable in and when to pull it out (battery clock accelerated by `time_scale`).

    Checks: every plug / unplug the habit asked for was carried out physically (the phone's charging
    state follows), the cable is never dropped, the battery never runs flat, and the tasks still succeed."""
    from ..brain.habits import ChargingHabit
    world = World(seed=seed)
    world.phone.battery.level = start_level
    world.phone.battery.time_scale = time_scale
    habit = ChargingHabit(seed=seed)
    clock = lambda: world.arm.t * time_scale
    events, ok_tasks, n_tasks = [], 0, 0
    task_log: List[dict] = []
    min_level = 1.0
    for r in range(rounds):
        for t in TASKS:
            brain = OracleBrain(world.phone, list(t.plan))
            agent = Agent(world.hands, brain, world.see, habit=habit, battery_clock=clock,
                          dialog_sense=lambda: world.phone.dialog)
            for _ in range(30):
                a = agent.step(t.text)
                if a.action in ("plug_charger", "unplug_charger"):
                    s_ = agent.log[-1]
                    events.append({"t": round(world.arm.t, 2), "action": a.action, "why": a.thought,
                                   "hand_ok": s_.ok, "note": s_.note,
                                   "cable_after": world.cable.state,
                                   "powered_after": bool(world.phone.battery.plugged)})
                if a.action in ("done", "fail"):
                    break
            n_tasks += 1
            ok = bool(t.success(world.phone))
            ok_tasks += ok
            task_log.append({"round": r, "task": t.text, "ok": ok, "steps": [
                {"action": s_.action.action, "x": round(s_.action.x), "y": round(s_.action.y), "ok": s_.ok,
                 "note": s_.note, "thought": s_.action.thought} for s_ in agent.log]})
            if verbose:
                print(f"[{'OK ' if ok else 'BAD'}] round {r}: {t.text}", flush=True)
            min_level = min(min_level, world.phone.battery.level)
            # reset the app state for the next round (a person goes back home between tasks)
            world.phone.screen = "home"
    # the phone's own log tells what physically happened
    plugs = sum(1 for l in world.cable.log if l.startswith("magnet captured"))
    breaks = sum(1 for l in world.cable.log if l.startswith("broke away"))
    dropped = any("dropped" in l for l in world.cable.log)
    asked_plug = sum(1 for e in events if e["action"] == "plug_charger")
    asked_unplug = sum(1 for e in events if e["action"] == "unplug_charger")
    consistent = world.cable.attached == world.phone.battery.plugged
    out = {"seed": seed, "tasks_ok": ok_tasks, "tasks": n_tasks, "plug_requests": asked_plug,
           "unplug_requests": asked_unplug, "magnet_captures": plugs, "break_aways": breaks, "dropped": dropped,
           "min_level": round(min_level, 3), "final_level": round(world.phone.battery.level, 3),
           "charging_now": world.phone.battery.charging, "cable_state": world.cable.state,
           "consistent": consistent, "events": events, "task_log": task_log, "habit_log": list(habit.log),
           "cable_log": list(world.cable.log), "sim_time_s": round(world.arm.t, 1)}
    # every request must have ended in the state it asked for, with exactly one snap / one break-away each
    followed = all(e["powered_after"] == (e["action"] == "plug_charger") for e in events)
    out["requests_followed"] = followed
    out["pass"] = bool(asked_plug >= 1 and asked_unplug >= 1 and plugs == asked_plug and breaks == asked_unplug
                       and followed and not dropped and consistent and min_level > 0.02 and ok_tasks == n_tasks)
    if verbose:
        print(json.dumps({k: v for k, v in out.items() if k not in ("events", "cable_log", "task_log")}, indent=1,
                         ensure_ascii=False))
    return out


def tap_errors_since(world: World, agent: Agent, n0: int) -> List[float]:
    saved = world.arm.touches
    world.arm.touches = saved[n0:]
    try:
        return tap_errors(world, agent)
    finally:
        world.arm.touches = saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", type=int, default=5, help="servo zero error, +/- encoder steps")
    ap.add_argument("--phone-err", type=float, nargs=6, default=None,
                    help="true phone pose error dx dy dz [mm] rx ry rz [deg]")
    ap.add_argument("--llm", action="store_true", help="use the configured vision LLM instead of the oracle")
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--charging", action="store_true", help="everyday use with the charging habit")
    a = ap.parse_args()
    if a.charging:
        s = run_charging(a.seed)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "e2e_charging.json"), "w") as f:
            json.dump(s, f, indent=1, default=str, ensure_ascii=False)
        return
    s = run(a.seed, a.phone_err, a.calib, a.llm, max_steps=a.max_steps)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e2e.json"), "w") as f:
        json.dump(s, f, indent=1, default=str)
    print(f"tasks {s['tasks_ok']}/{s['tasks']}; tap error mean {s['tap_err_mean_mm']:.2f} mm, "
          f"p95 {s['tap_err_p95_mm']:.2f} mm, max {s['tap_err_max_mm']:.2f} mm")


if __name__ == "__main__":
    main()
