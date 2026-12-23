"""Closed-loop end-to-end simulation: brain -> hands -> servos -> finger on glass -> phone UI -> eyes.

    python -m phonehand.sim.e2e                      # oracle brain, 3 tasks, prints a report
    python -m phonehand.sim.e2e --llm                # same with the configured vision LLM (needs API key)
    python -m phonehand.sim.e2e --phone-err 1.5 0 0 0 1 0 --calib 6 --seed 3
    python -m phonehand.sim.e2e --seeds 0 1 2 3 4    # several worlds: success rate, error and stray touches
    python -m phonehand.sim.e2e --charging [--llm]   # two days of use with the charging habit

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
from ..vision.camera import calibrated, stereo_rig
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
# the same switch back off (a fixed oracle plan only toggles, so repeated days alternate on / off)
TASK_DARK_OFF = Task("关闭深色模式 / turn off dark mode in Settings", ["Settings", "@scroll:Dark mode", "Dark mode"],
                     lambda ph: not ph.dark_mode)


@dataclass
class World:
    seed: int = 0
    # the true phone pose differs from the nominal model (where the hand happens to hold it): drawn per seed,
    # up to +-2 mm / +-1 mm along the normal and +-1 / +-1.5 deg, unless given
    phone_err: Optional[Tuple[float, ...]] = None
    calib_err_steps: int = 5
    cam_scale: float = 0.5
    noise: float = 2.0
    held: bool = True                 # the left hand holds the phone in mid-air (sway, tremor, tap dip)
    cam_calib_err: bool = True        # the robot's eye model carries a realistic calibration error

    def __post_init__(self):
        if self.phone_err is None:
            r = np.random.default_rng((self.seed, 31))
            self.phone_err = tuple(float(x) for x in r.uniform(-1, 1, 6) * np.array([2.0, 2.0, 1.0, 1.0, 1.0, 1.5]))
        self.sc = SC.build_scene()
        self.phone = Phone()
        hold = LiveHold(sc=self.sc, seed=self.seed + 100) if self.held else None
        self.cable = CableSim()
        self.arm = SimRightArm(self.sc, self.phone, phone_err=self.phone_err,
                               calib_err_steps=self.calib_err_steps, seed=self.seed, hold=hold, cable=self.cable)
        self.cams = stereo_rig(self.sc, self.cam_scale)              # the true eyes (render with these)
        self.rng = np.random.default_rng(self.seed)
        # what the robot believes about its eyes: a realistic calibration error, not the true cameras
        self.cams_believed = calibrated(self.cams, np.random.default_rng(self.seed + 7)) if self.cam_calib_err \
            else self.cams
        self.segs = P.FINGERS["index"].segments
        self.hands = Hands(self.arm, self.sc, self.eyes, self.cams_believed)

    def eyes(self):
        Tp = self.arm.true_phone_world()
        scr = self.phone.render(0.5)
        F = self.arm.finger_frames_world()
        return tuple(render_view(c, Tp, scr, F, self.segs, noise=self.noise, blur=0.6, rng=self.rng)
                     for c in self.cams)

    def see(self) -> Optional[np.ndarray]:
        """What the brain gets: the left eye's view of the display, rectified to the screen's own pixel grid."""
        il, _ = self.eyes()
        pose = TR.phone_pose(TR.detect(il), self.cams_believed[0])
        if pose is None:
            return None
        bgr = TR.rectify(il, pose, self.cams_believed[0], px_per_mm=8.0)
        return bgr[:, :, ::-1].copy()


def score_step(action, touches: List[tuple]) -> Dict:
    """Score the touches one agent step produced (the simulator's ground truth, used only for scoring).

    A tap / long press must be exactly one touch-down and one lift-off, with the lift-off within TAP_SLOP of
    the touch-down; a swipe / home gesture exactly one stroke; any other action no touch at all.  Returns the
    landing error (mm, first touch-down vs the target) and the count of stray contacts."""
    from .phone_ui import TAP_SLOP
    downs = [t for t in touches if t[0] == "down"]
    ups = [t for t in touches if t[0] == "up"]
    out = {"downs": len(downs), "err_mm": None, "stray": 0, "drag_px": None, "contact_s": None, "kind": action.action}
    if downs:
        # finger on the glass, first touch: from its touch-down to the next lift-off (a lift-off earlier in the
        # step ends a touch an earlier step left on the glass)
        up1 = next((t for t in ups if t[3] >= downs[0][3]), None)
        if up1 is not None:
            out["contact_s"] = round(up1[3] - downs[0][3], 3)
    ups = [t for t in ups if not downs or t[3] >= downs[0][3]]
    kind = action.action
    if kind in ("tap", "long_press"):
        if downs:
            u0, v0 = TR.native_px_to_mm(action.x, action.y)
            u1, v1 = TR.native_px_to_mm(downs[0][1], downs[0][2])
            out["err_mm"] = math.hypot(u1 - u0, v1 - v0)
            if ups:
                out["drag_px"] = math.hypot(ups[0][1] - downs[0][1], ups[0][2] - downs[0][2])
                if out["drag_px"] > TAP_SLOP:
                    out["stray"] += 1                    # a tap that the phone read as a drag
        out["stray"] += max(0, len(downs) - 1)
    elif kind in ("swipe", "home"):
        out["stray"] += max(0, len(downs) - 1)
    else:
        out["stray"] += len(downs)
    return out


def _why(task_result: Dict) -> Dict:
    """A failed task in brief: how it ended and the hand's notes on the steps that went wrong."""
    bad = []
    for i, (d, sc) in enumerate(zip(task_result["steps_detail"], task_result["step_scores"])):
        if not d.get("ok", True) or sc.get("stray"):
            a = d.get("action", {})
            bad.append(f"{i}:{a.get('action')}({a.get('x')},{a.get('y')}) ok={d.get('ok')} stray={sc.get('stray')} "
                       f"note={d.get('note', '')!s:.80}")
    return {"steps": task_result["steps"], "agent_done": task_result["agent_done"], "bad_steps": bad[-8:]}


def _contact_stats(results) -> Dict:
    """Glass contact time per gesture kind (s): a person's tap rests ~0.05-0.2 s, a long press >= 0.5 s."""
    by: Dict[str, list] = {}
    for r in results:
        for sc in r["step_scores"]:
            # clean steps only: a stray or failed step's contact time says nothing about the gesture
            if sc.get("contact_s") is not None and not sc.get("stray") and sc.get("hand_ok", True):
                by.setdefault(sc["kind"], []).append(sc["contact_s"])
    return {k: {"n": len(v), "median": round(float(np.median(v)), 3), "min": round(min(v), 3), "max": round(max(v), 3)}
            for k, v in by.items()}


def _force_stats(results) -> Dict:
    """Peak fingertip force on the glass per gesture kind (N, true contact force): a person's tap ~0.5-1.5 N."""
    by: Dict[str, list] = {}
    for r in results:
        for sc in r["step_scores"]:
            if sc.get("peak_force_n") is not None and not sc.get("stray") and sc.get("hand_ok", True):
                by.setdefault(sc["kind"], []).append(sc["peak_force_n"])
    return {k: {"n": len(v), "median": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2),
                "max": round(max(v), 2)} for k, v in by.items()}


def run(seed: int = 0, phone_err=None, calib: int = 5, llm: bool = False, tasks: List[Task] = TASKS,
        max_steps: int = 25, verbose: bool = True) -> Dict:
    world = World(seed=seed, calib_err_steps=calib,
                  **({} if phone_err is None else {"phone_err": tuple(phone_err)}))
    results = []
    all_err: List[float] = []
    all_stray = 0
    for t in tasks:
        brain = LLMBrain(make_provider()) if llm else OracleBrain(world.phone, list(t.plan))
        agent = Agent(world.hands, brain, world.see)
        ok_loop, scores = False, []
        for _ in range(max_steps):
            n0 = len(world.arm.touches)
            world.arm.peak_pad_n = 0.0
            world.arm.step_hands_overlap_mm = 0.0
            a = agent.step(t.text)
            sc = score_step(a, world.arm.touches[n0:])
            sc["hand_ok"] = agent.log[-1].ok
            sc["note"] = agent.log[-1].note
            sc["hands_overlap_mm"] = round(float(world.arm.step_hands_overlap_mm), 2)
            sc["peak_force_n"] = round(float(world.arm.peak_pad_n), 2) if sc["downs"] else None
            scores.append(sc)
            if a.action in ("done", "fail"):
                ok_loop = a.action == "done"
                break
        ok = bool(t.success(world.phone))
        errs = [x["err_mm"] for x in scores if x["err_mm"] is not None]
        stray = sum(x["stray"] for x in scores)
        all_err += errs
        all_stray += stray
        results.append({"task": t.text, "success": ok, "agent_done": ok_loop, "steps": len(agent.log),
                        "tap_err_mm": [round(e, 3) for e in errs], "stray_touches": stray,
                        "step_scores": scores, "phone_log": list(world.phone.log),
                        "steps_detail": agent.report()})
        if verbose:
            print(f"[{'OK ' if ok else 'BAD'}] {t.text}: {len(agent.log)} steps, "
                  f"tap error mean {np.mean(errs) if errs else float('nan'):.2f} mm, "
                  f"max {max(errs) if errs else float('nan'):.2f} mm, stray touches {stray}", flush=True)
        world.phone.log.clear()
    summary = {"seed": seed, "phone_err": list(world.phone_err), "calib_err_steps": calib,
               "tasks_ok": sum(r["success"] for r in results), "tasks": len(results),
               "tap_err_mean_mm": float(np.mean(all_err)) if all_err else None,
               "tap_err_p95_mm": float(np.percentile(all_err, 95)) if all_err else None,
               "tap_err_max_mm": float(np.max(all_err)) if all_err else None, "stray_touches": all_stray,
               "contact_s": _contact_stats(results), "peak_force_n": _force_stats(results),
               "fist_glass_min_mm": round(float(world.arm.fist_glass_min_mm), 2),
               "fist_glass_at": getattr(world.arm, "fist_glass_at", None),
               "hands_overlap_max_mm": round(float(world.arm.hands_overlap_max_mm), 2),
               "hands_overlap_at": getattr(world.arm, "hands_overlap_at", None),
               "grip": _grip_stats(world), "results": results}
    return summary


def _grip_stats(world) -> Optional[Dict]:
    """The holding hand's squeeze for each touch (motion/hold.LiveHold.brace -> motion/grip)."""
    hold = getattr(world.arm, "hold", None)
    log = getattr(hold, "squeeze_log", None)
    if not log:
        return None
    return {"squeezes": len(log), "max_use": max(e["use"] for e in log), "all_held": all(e["ok"] for e in log),
            "worst": max(log, key=lambda e: e["use"])["load"]}


def run_charging(seed: int = 0, start_level: float = 0.45, time_scale: float = 150.0, days: int = 2,
                 tasks_per_day: int = 3, start_hour: float = 12.0, verbose: bool = True, llm: bool = False) -> Dict:
    """Days of everyday use with the battery running down and the robot's own charging habit deciding when
    to plug the magnetic cable in and when to pull it out.

    A day is a few usage sessions (each one task done with the hands; the battery clock runs `time_scale`
    times faster than the arm, so a session is ~40-60 min of screen-on use) separated by screen-off gaps,
    then the night: at bedtime the person may plug the phone in, and the first pick-up in the morning takes
    it off the charger.  Gaps and the night advance only the battery (the arm is not simulated while the
    phone lies idle).

    Checks: every plug / unplug the hand reported done really happened (exactly one magnet capture /
    break-away each, and the phone's power state follows), a fumbled one is reported as failed and retried
    later (at most 1 in 3 attempts), the cable is never dropped, the battery never runs flat, and every task
    succeeds."""
    from ..brain.habits import ChargingHabit
    world = World(seed=seed)
    bat = world.phone.battery
    bat.level = start_level
    bat.min_level = start_level
    bat.time_scale = time_scale
    habit = ChargingHabit(seed=seed)
    clock = lambda: bat.clock(world.arm.t)
    hour = lambda: (start_hour + clock() / 3600.0) % 24.0
    rng = np.random.default_rng((seed, 99))
    events, ok_tasks, n_tasks = [], 0, 0
    task_log: List[dict] = []
    min_level = 1.0

    def low():
        # lowest battery level: the battery model tracks it on every integration step (Battery.min_level), so a
        # dip inside a long step - a plug step lasts ~16 s of arm time, ~40 min of battery at time_scale 150,
        # before the magnet captures - is counted too
        nonlocal min_level
        min_level = min(min_level, bat.level, bat.min_level)

    def record(agent, a):
        s_ = agent.log[-1]
        events.append({"t": round(world.arm.t, 2), "clock_h": round(start_hour + clock() / 3600.0, 2),
                       "action": a.action, "why": a.thought, "hand_ok": s_.ok, "note": s_.note,
                       "cable_after": world.cable.state, "powered_after": bool(bat.plugged),
                       "level_after": round(bat.level, 3)})

    k, strays = 0, 0
    for day in range(days):
        bed, wake = habit.night(day)
        for j in range(tasks_per_day):
            t = TASKS[k % len(TASKS)]
            if t is TASKS[2] and world.phone.dark_mode:
                t = TASK_DARK_OFF
            k += 1
            brain = LLMBrain(make_provider()) if llm else OracleBrain(world.phone, list(t.plan))
            agent = Agent(world.hands, brain, world.see, habit=habit, battery_clock=clock,
                          hour_of_day=hour)
            for _ in range(30):
                n0 = sum(1 for e in world.arm.touches if e[0] == "down")
                low()
                a = agent.step(t.text)
                downs = sum(1 for e in world.arm.touches if e[0] == "down") - n0
                if a.action in ("tap", "long_press", "swipe", "home"):
                    strays += max(0, downs - 1)           # the phone saw more than the one touch asked for
                else:
                    strays += downs                       # plugging, unplugging, reading: no touch on the glass at all
                if a.action in ("plug_charger", "unplug_charger"):
                    record(agent, a)
                if a.action in ("done", "fail"):
                    break
            n_tasks += 1
            ok = bool(t.success(world.phone))
            phone_log = list(world.phone.log[-30:])
            ok_tasks += ok
            task_log.append({"day": day, "clock_h": round(start_hour + clock() / 3600.0, 2), "task": t.text,
                             "ok": ok, "steps": [
                {"action": s_.action.action, "x": round(s_.action.x), "y": round(s_.action.y), "ok": s_.ok,
                 "note": s_.note, "thought": s_.action.thought} for s_ in agent.log], "phone_log": phone_log})
            if verbose:
                print(f"[{'OK ' if ok else 'BAD'}] day {day} {hour():05.2f} h, battery {bat.level:.0%}: "
                      f"{t.text}", flush=True)
            low()
            world.phone.screen = "home"              # the person goes back home and puts the phone down
            # screen-off gap until the next session (the rest of the waking day shared out at random)
            left = tasks_per_day - 1 - j
            awake_h = (bed - hour()) % 24.0
            gap_h = awake_h * float(rng.uniform(0.6, 1.0)) / (left + 1) if left else 0.0
            world.phone.idle(gap_h * 3600.0)
            low()
            if left:
                n0 = sum(1 for e in world.arm.touches if e[0] == "down")
                low()
                a = agent.check_habit(day=day)      # picks the phone up again
                strays += sum(1 for e in world.arm.touches if e[0] == "down") - n0    # plugging touches no glass
                if a is not None:
                    record(agent, a)
        # bedtime: put the phone away, maybe on the charger
        agent = Agent(world.hands, OracleBrain(world.phone, []), world.see, habit=habit, battery_clock=clock,
                      hour_of_day=hour)
        world.phone.idle(((bed - hour()) % 24.0) * 3600.0)
        n0 = sum(1 for e in world.arm.touches if e[0] == "down")
        low()
        a = agent.check_habit(bedtime=True, day=day)
        strays += sum(1 for e in world.arm.touches if e[0] == "down") - n0
        if a is not None:
            record(agent, a)
        world.phone.idle(((wake - hour()) % 24.0) * 3600.0)     # asleep
        low()
        n0 = sum(1 for e in world.arm.touches if e[0] == "down")
        low()
        a = agent.check_habit(day=day + 1)                       # morning pick-up
        strays += sum(1 for e in world.arm.touches if e[0] == "down") - n0
        if a is not None:
            record(agent, a)
        if verbose:
            print(f"     night {day}: bed {bed:.1f} h, wake {wake:.1f} h, battery now {bat.level:.0%}", flush=True)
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
           "cable_log": list(world.cable.log), "sim_time_s": round(world.arm.t, 1),
           "battery_clock_h": round(clock() / 3600.0, 2),
           "overnight_charges": sum(1 for l in habit.log if l.startswith("plug: bedtime")),
           "stray_touches": strays, "max_pad_slip_mm": round(world.cable.slip_mm, 2),
           "slid_out_of_pinch": sum(1 for l in world.cable.log if l.startswith("slid out of the pinch"))}
    # the hand's own report must be true: every plug / unplug it reported done ended in the state asked for
    # (exactly one magnet snap / one break-away each); one it reported failed changed nothing.  A fumble is
    # allowed (the habit tries again a few minutes later, as a person does) but not more than 1 in 3.
    done = [e for e in events if e["hand_ok"]]
    fumbled = [e for e in events if not e["hand_ok"]]
    truthful = all(e["powered_after"] == (e["action"] == "plug_charger") for e in done)
    ok_plugs = sum(1 for e in done if e["action"] == "plug_charger")
    ok_unplugs = sum(1 for e in done if e["action"] == "unplug_charger")
    out.update({"plugs_done": ok_plugs, "unplugs_done": ok_unplugs, "fumbles": len(fumbled),
                "hand_reports_true": truthful})
    out["pass"] = bool(ok_plugs >= 1 and ok_unplugs >= 1 and plugs == ok_plugs and breaks == ok_unplugs
                       and truthful and len(fumbled) * 3 <= len(events) and not dropped and consistent
                       and min_level > 0.02 and ok_tasks == n_tasks and strays == 0)
    if verbose:
        print(json.dumps({k: v for k, v in out.items() if k not in ("events", "cable_log", "task_log")}, indent=1,
                         ensure_ascii=False))
    return out


def _run_quiet(args):
    sd, kw = args
    return run(sd, verbose=False, **kw)


def run_seeds(seeds: List[int], workers: int = 0, **kw) -> Dict:
    """The same tasks in several worlds (different phone pose errors, servo zero errors, noise).  Worlds are
    independent, so they run in parallel processes (workers = 0: one per CPU).  Each world gets a fresh process
    (maxtasksperchild=1), so a seed run here gives exactly what it gives alone: no cache carries over between worlds."""
    import multiprocessing as mp
    n = min(len(seeds), workers or os.cpu_count() or 1)
    if n > 1:
        with mp.get_context("spawn").Pool(n, maxtasksperchild=1) as pool:
            runs = pool.map(_run_quiet, [(sd, kw) for sd in seeds], chunksize=1)
    else:
        runs = [run(sd, verbose=False, **kw) for sd in seeds]
    errs = [e for r in runs for t in r["results"] for e in t["tap_err_mm"]]
    out = {"seeds": seeds, "tasks_ok": sum(r["tasks_ok"] for r in runs), "tasks": sum(r["tasks"] for r in runs),
           "stray_touches": sum(r["stray_touches"] for r in runs),
           "tap_err_mean_mm": float(np.mean(errs)) if errs else None,
           "tap_err_p95_mm": float(np.percentile(errs, 95)) if errs else None,
           "tap_err_max_mm": float(np.max(errs)) if errs else None,
           "contact_s": _contact_stats([t for r in runs for t in r["results"]]),
           "peak_force_n": _force_stats([t for r in runs for t in r["results"]]),
           "fist_glass_min_mm": min(r["fist_glass_min_mm"] for r in runs),
           "hands_overlap_max_mm": max(r["hands_overlap_max_mm"] for r in runs),
           "grip": {"squeezes": sum((r.get("grip") or {}).get("squeezes", 0) for r in runs),
                    "max_use": max(((r.get("grip") or {}).get("max_use", 0.0) for r in runs), default=0.0),
                    "all_held": all((r.get("grip") or {}).get("all_held", False) for r in runs)},
           "per_seed": [{k: r[k] for k in ("seed", "phone_err", "tasks_ok", "tasks", "stray_touches", "tap_err_mean_mm",
                                           "tap_err_max_mm", "fist_glass_min_mm", "fist_glass_at", "hands_overlap_max_mm")} | {"failed": [t["task"] for t in r["results"] if not t["success"]],
                                                                  "why": [_why(t) for t in r["results"] if not t["success"]],
                                                                  "strays": [_why(t) for t in r["results"] if t["success"] and t["stray_touches"]]}
                        for r in runs]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="run several worlds -> out/e2e_seeds.json")
    ap.add_argument("--calib", type=int, default=5, help="servo zero error, +/- encoder steps")
    ap.add_argument("--phone-err", type=float, nargs=6, default=None,
                    help="true phone pose error dx dy dz [mm] rx ry rz [deg]")
    ap.add_argument("--llm", action="store_true", help="use the configured vision LLM instead of the oracle")
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--charging", action="store_true", help="two days of use with the charging habit")
    ap.add_argument("--start-level", type=float, default=0.45, help="--charging: battery level at the start (0-1)")
    a = ap.parse_args()
    if a.llm:
        make_provider()                     # fail now, not after the world is built, if no key / model is set
    os.makedirs(OUT, exist_ok=True)
    tag = "_llm" if a.llm else ""
    if a.charging:
        s = run_charging(a.seed, start_level=a.start_level, llm=a.llm)
        tag += "" if a.seed == 0 else f"_seed{a.seed}"
        with open(os.path.join(OUT, f"e2e_charging{tag}.json"), "w") as f:
            json.dump(s, f, indent=1, default=str, ensure_ascii=False)
        return
    if a.seeds:
        s = run_seeds(a.seeds, phone_err=a.phone_err, calib=a.calib, llm=a.llm, max_steps=a.max_steps)
        with open(os.path.join(OUT, f"e2e_seeds{tag}.json"), "w") as f:
            json.dump(s, f, indent=1, default=str)
        print(json.dumps({k: v for k, v in s.items()}, indent=1, default=str))
        return
    s = run(a.seed, a.phone_err, a.calib, a.llm, max_steps=a.max_steps)
    with open(os.path.join(OUT, f"e2e{tag}.json"), "w") as f:
        json.dump(s, f, indent=1, default=str)
    print(f"tasks {s['tasks_ok']}/{s['tasks']}; tap error mean {s['tap_err_mean_mm']:.2f} mm, "
          f"p95 {s['tap_err_p95_mm']:.2f} mm, max {s['tap_err_max_mm']:.2f} mm, stray touches {s['stray_touches']}")


if __name__ == "__main__":
    main()
