"""一个工位执行一个岗位流程。现在的工位是仿真机器人（sim/e2e.py 的 World：同一套眼睛、手、运动代码，
每个工位的手机在手里的位姿误差、舵机零位、相机标定误差都不同，就像真实的一排工位）；
真机工位只要提供同样的 hands / see 两样东西即可替换。

每一步：大脑拿到“岗位目标 + 当前步骤 + 经验库提示”，看屏幕、出动作，直到它说这一步完成（或动作数用完）；
做完把这一步的经过写进经验库。
"""
from __future__ import annotations

import base64
import io
import time
import traceback
from typing import Optional

import numpy as np

from .memory import Experience
from .workflow import Workflow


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
    """job: station (name), seed, workflow (dict), brain (provider dict or None), exp (experience path), q (queue)."""
    from ..brain.agent import Agent
    from ..sim.e2e import World
    q, sid = job.get("q"), job["station"]
    say = (lambda **e: q.put(dict(sid=sid, t=time.time(), **e))) if q is not None else (lambda **e: None)
    wf = Workflow.from_dict(job["workflow"])
    exp = Experience(job.get("exp"))
    t0 = time.time()
    result = {"station": sid, "seed": job["seed"], "workflow": wf.name, "steps": [], "ok": False}
    try:
        say(type="start", msg="启动工位，左手拿起手机，眼睛校准")
        world = World(seed=job["seed"])
        say(type="img", img=_thumb(world.see()))
        for i, step in enumerate(wf.steps):
            hint = exp.hints(wf.name, step.text)
            task = f"岗位目标：{wf.goal}\n当前步骤（第 {i + 1}/{len(wf.steps)} 步）：{step.text}\n" \
                   f"只完成当前这一步，完成后回复 done。" + (f"\n{hint}" if hint else "")
            agent = Agent(world.hands, make_brain(job.get("brain"), world, step), world.see)
            say(type="step", i=i, n=len(wf.steps), msg=step.text)
            ok = False
            for _ in range(step.max_actions):
                a = agent.step(task)
                lg = agent.log[-1]
                say(type="action", msg=f"{'✓' if lg.ok else '✗'} {a.action} {a.thought}" + (f" [{lg.note}]" if lg.note else ""),
                    img=_thumb(world.see()))
                if a.action in ("done", "fail"):
                    ok = a.action == "done"
                    break
            acts = [dict(action=l.action.action, thought=l.action.thought, ok=l.ok, note=l.note) for l in agent.log]
            exp.record(wf.name, step.text, ok, acts, station=sid)
            result["steps"].append({"step": step.text, "ok": ok, "actions": acts})
            if not ok:
                say(type="end", ok=False, msg=f"第 {i + 1} 步没完成：{step.text}")
                break
        else:
            result["ok"] = True
            say(type="end", ok=True, msg="流程全部完成")
    except Exception as e:                                # noqa: BLE001 - reported per station
        result["error"] = f"{e}"
        say(type="end", ok=False, msg=f"出错：{e}")
        traceback.print_exc()
    result["seconds"] = round(time.time() - t0, 1)
    return result
