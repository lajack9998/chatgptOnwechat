"""一个工位执行一个岗位流程。现在的工位是仿真机器人（sim/e2e.py 的 World：同一套眼睛、手、运动代码，
每个工位的手机在手里的位姿误差、舵机零位、相机标定误差都不同，就像真实的一排工位）；
真机工位只要提供同样的 hands / see 两样东西即可替换。

每一步：大脑拿到“岗位目标 + 当前步骤 + 经验库提示”，看屏幕、出动作，直到它说这一步完成（或动作数用完）；
做完把这一步的经过写进经验库。

结果分四种，报告里分开写：
    verified    流程做完，且按流程的 expect 核对了手机的真实状态
    reported    大脑说做完了，但没有可核对的 expect（或真机工位读不到手机内部状态）
    failed      没做完，或者核对不通过
    error       基础设施问题：大模型连不上 / 回复不可用、工位程序出错 —— 不算岗位失败，也不计入经验库
"""
from __future__ import annotations

import base64
import io
import time
import traceback
from typing import Optional

import numpy as np

from .memory import Experience, library_path
from .workflow import Workflow, check_expect
from ..skills import Recorder, SkillBrain, SkillLibrary, StepRun, book_and_learn, successful_pairs


def _thumb(img: Optional[np.ndarray], w: int = 170) -> str:
    if img is None:
        return ""
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(img))
    im = im.resize((w, int(im.height * w / im.width)))
    b = io.BytesIO()
    im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def make_brain(cfg: Optional[dict], world, step):
    from ..brain.agent import AnthropicMessages, LLMBrain, LLMConfig, OpenAICompatible, OracleBrain
    if cfg is None:                         # offline demo: follows the step's sim_plan by reading the sim UI
        return OracleBrain(world.phone, list(step.sim_plan))
    c = LLMConfig(cfg["kind"], cfg["model"], cfg["key"], cfg["base"].rstrip("/"))
    return LLMBrain(AnthropicMessages(c) if c.provider == "anthropic" else OpenAICompatible(c))


def run_station(job: dict) -> dict:
    """job: station (name), seed, workflow (dict), brain (provider dict or None), exp (experience path), q (queue),
    skills (folder of the skill library, or None: no skills)."""
    from ..brain.agent import Agent
    from ..sim.e2e import World
    q, sid = job.get("q"), job["station"]
    say = (lambda **e: q.put(dict(sid=sid, t=time.time(), **e))) if q is not None else (lambda **e: None)
    wf = Workflow.from_dict(job["workflow"])
    exp = Experience(job.get("exp") or library_path(job.get("brain") is not None))
    t0 = time.time()
    result = {"station": sid, "seed": job["seed"], "workflow": wf.name, "steps": [], "ok": False,
              "status": "failed", "verified": None}
    try:
        say(type="start", msg="启动工位，左手拿起手机，眼睛校准")
        world = World(seed=job["seed"])
        phone = getattr(world, "phone", None)            # a real station has no way to read this
        start = {str(v): getattr(phone, str(v), None) for k, v in wf.expect.items() if k == "toggled"}
        say(type="img", img=_thumb(world.see()))
        pending = []                                      # experience is written once the result is known
        lib = SkillLibrary(job["skills"]) if job.get("skills") else None
        learned = []                                      # (key, pairs, end screen, replayed skill?) to store after verification
        for i, step in enumerate(wf.steps):
            if step.do:
                from ..api import PhoneRobot
                say(type="step", i=i, n=len(wf.steps), msg=step.text)
                r = PhoneRobot(world.hands, world.see, world=world).command(step.do, step.minutes, step.charging)
                result["steps"].append({"step": step.text, "ok": r.ok, "actions": [dict(action=step.do, target="", ok=r.ok,
                                        note="; ".join(r.notes)[:120], thought="")], "via": "command"})
                say(type="action", msg=f"{'✓' if r.ok else '✗'} {step.do}" + (f" [{'; '.join(r.notes)}]" if r.notes else ""),
                    img=_thumb(world.see()))
                if not r.ok:
                    say(type="end", ok=False, status="failed", msg=f"第 {i + 1} 步没完成：{step.text}")
                    break
                continue
            hint = exp.hints(wf.name, step.text)
            task = f"岗位目标：{wf.goal}\n当前步骤（第 {i + 1}/{len(wf.steps)} 步）：{step.text}\n" \
                   f"只完成当前这一步，完成后回复 done。" + (f"\n{hint}" if hint else "")
            key = SkillLibrary.key(wf.name, step.text)
            sk = lib.get(key) if lib is not None else None
            teacher = make_brain(job.get("brain"), world, step)
            sb = SkillBrain(sk, teacher) if sk is not None else None
            rec = Recorder(sb if sb is not None else teacher)
            agent = Agent(world.hands, rec, world.see)
            say(type="step", i=i, n=len(wf.steps), msg=step.text)
            ok, brain_down, acts = False, False, []
            for _ in range(step.max_actions):
                n0 = len(getattr(phone, "log", []))
                a = agent.step(task)
                lg = agent.log[-1]
                # what the action did, from the device (the simulated phone's own log) - not the brain's words
                did = "; ".join(getattr(phone, "log", [])[n0:])
                target = did or (f"({a.x:.0f},{a.y:.0f})" if a.action in ("tap", "long_press", "swipe") else "")
                acts.append(dict(action=a.action, target=target[:60], ok=bool(lg.ok), note=(lg.note or "")[:120],
                                 thought=(a.thought or "")[:200]))
                say(type="action", msg=f"{'✓' if lg.ok else '✗'} {a.action} {target}" + (f" [{lg.note}]" if lg.note else ""),
                    img=_thumb(world.see()))
                if a.action in ("done", "fail"):
                    ok = a.action == "done"
                    break
            brain_down = brain_down or bool(getattr(agent, "gave_up_on_brain", False))
            tname = "llm" if job.get("brain") is not None else "demo"     # the demo brain is no language model
            via = tname if sb is None else (f"skill+{tname}" if sb.teacher_calls else "skill")
            result["steps"].append({"step": step.text, "ok": ok, "actions": acts, "via": via,
                                    "teacher_calls": len(rec.pairs) if sb is None else sb.teacher_calls})
            if lib is not None:
                pairs, end = successful_pairs(rec, agent.log)
                learned.append(StepRun(key, pairs, end, sb, ok))
            # brain outages are not the step's fault: they do not count in the shared experience
            pending.append((step.text, None if brain_down else ok, acts))
            if brain_down:
                result["status"], result["error"] = "error", "大模型没有可用的回复（连不上或回复格式不对）"
                say(type="end", ok=False, status="error", msg=f"第 {i + 1} 步：大模型没有可用的回复")
                break
            if not ok:
                say(type="end", ok=False, status="failed", msg=f"第 {i + 1} 步没完成：{step.text}")
                break
        else:
            v = check_expect(wf.expect, phone, start)
            result["verified"] = v
            if v is False and pending:
                # the brain said every step was done but the phone shows otherwise: the steps' own "done" are not
                # lessons to pass on - the last one (where the result is made) is recorded as failed
                t_, _, acts_ = pending[-1]
                pending[-1] = (t_, False, acts_)
                result["steps"][-1]["ok"] = False
                if learned:
                    learned[-1].ok = False
            if v is False:
                result["status"] = "failed"
                say(type="end", ok=False, status="failed", msg=f"大脑说做完了，但核对结果不对（应为 {wf.expect}）")
            else:
                result["ok"] = True
                result["status"] = "verified" if v else "reported"
                say(type="end", ok=True, status=result["status"],
                    msg="流程全部完成，结果已核对" if v else "流程全部完成（大脑报告，未核对）")
        for t_, ok_, acts_ in pending:
            exp.record(wf.name, t_, ok_, acts_, station=sid)
        # skills: learned only from a workflow that ended well (verified, or reported when there is nothing to
        # check); a failure is booked only against the step that failed, an error books nothing
        if lib is not None:
            result["skills_learned"] = book_and_learn(lib, learned, result["status"])
    except Exception as e:                                # noqa: BLE001 - reported per station
        result["status"], result["error"] = "error", f"{e}"
        say(type="end", ok=False, status="error", msg=f"出错：{e}")
        traceback.print_exc()
    result["seconds"] = round(time.time() - t0, 1)
    return result
