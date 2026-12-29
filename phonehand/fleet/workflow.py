"""岗位流程：一个目标 + 一组按顺序执行的中文步骤。存成 JSON，放在 fleet/workflows/ 下。

    {"name": "计算器加法检查", "goal": "验证计算器加法结果正确",
     "steps": [{"text": "回到桌面，打开计算器", "sim_plan": ["Calculator"]}, ...]}

`text` 是给大模型大脑看的步骤说明；`sim_plan` 只给“仿真演示大脑”用（不用大模型时，它按界面元素名逐个点），
真机 + 大模型时不需要。

一步也可以是一个命令，而不是一句话（手直接做，不问大模型）：
    {"do": "charge"}                 现在插上充电线（手去捏线头、插到手机上）
    {"do": "stop_charging"}          现在拔掉充电线，放回线座
    {"do": "wait", "minutes": 30}    等 30 分钟（仿真里手机的时间和电量直接往前走）
    {"do": "home"}                   回到桌面
    {"do": "check_charging", "charging": true}   用眼睛看状态栏的充电闪电标志，和要求不符就算这一步失败

`expect`（可选）：流程做完后要核对的结果，不信大脑的一面之词。仿真工位直接读手机的真实状态：
    {"calc_display": "19"}            计算器显示 19
    {"sent": ["Bob", "hi"]}           给 Bob 发出了 hi
    {"toggled": "dark_mode"}          深色模式和开始时相反
    {"charging": false}               流程结束时手机没有在充电（读仿真手机的电池状态）
真机工位没有办法读手机内部状态，报告里会如实写“大脑报告完成，未核对”。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows")


COMMANDS = ("charge", "stop_charging", "wait", "home", "check_charging")
_CN = {"charge": "插上充电线", "stop_charging": "拔掉充电线", "wait": "等待", "home": "回到桌面",
       "check_charging": "看状态栏的充电标志"}


@dataclass
class Step:
    text: str
    sim_plan: List[str] = field(default_factory=list)
    max_actions: int = 12
    do: str = ""                       # a command step (COMMANDS) instead of a sentence for the brain
    minutes: float = 0.0               # for "wait"
    charging: Optional[bool] = None    # for "check_charging": the state the status bar must show


@dataclass
class Workflow:
    name: str
    goal: str
    steps: List[Step]
    expect: Dict[str, object] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "Workflow":
        if not isinstance(d, dict) or not str(d.get("name") or "").strip():
            raise ValueError("流程要有 name")
        raw = d.get("steps")
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"流程「{d['name']}」要有非空的 steps 列表")
        steps = []
        for s in raw:
            if isinstance(s, dict) and str(s.get("do") or "").strip():
                do = str(s["do"]).strip()
                if do not in COMMANDS:
                    raise ValueError(f"流程「{d['name']}」里的命令 {do!r} 不认识（可用：{', '.join(COMMANDS)}）")
                mins = float(s.get("minutes", 0) or 0)
                if not (0 <= mins <= 24 * 60):
                    raise ValueError(f"流程「{d['name']}」里的等待时间要在 0 到 1440 分钟之间")
                chg = None
                if do == "check_charging":
                    if not isinstance(s.get("charging"), bool):
                        raise ValueError(f"流程「{d['name']}」里的 check_charging 要写 \"charging\": true 或 false")
                    chg = s["charging"]
                text = s.get("text") or (_CN[do] + (f" {mins:g} 分钟" if do == "wait" else "")
                                         + ("：应该在充电" if chg is True else "：应该没在充电" if chg is False else ""))
                steps.append(Step(str(text), do=do, minutes=mins, charging=chg))
            elif isinstance(s, dict):
                if not str(s.get("text") or "").strip():
                    raise ValueError(f"流程「{d['name']}」里有一步没有 text")
                steps.append(Step(str(s["text"]), [str(x) for x in s.get("sim_plan", [])],
                                  max(1, min(int(s.get("max_actions", 12)), 50))))
            else:
                steps.append(Step(str(s)))
        exp = d.get("expect") or {}
        return Workflow(str(d["name"]), str(d.get("goal") or d["name"]), steps, exp if isinstance(exp, dict) else {})

    @staticmethod
    def load(path: str) -> "Workflow":
        with open(path, encoding="utf-8") as f:
            return Workflow.from_dict(json.load(f))

    @staticmethod
    def from_text(name: str, text: str) -> "Workflow":
        """One step per line (what a person types into the console)."""
        steps = [Step(s.strip()[:200]) for s in text.splitlines() if s.strip()][:30]
        if not steps:
            raise ValueError("流程是空的")
        return Workflow(name, name, steps)

    def to_dict(self) -> dict:
        return asdict(self)


def library(problems: Optional[List[str]] = None) -> List[Workflow]:
    """All workflows in fleet/workflows/; a file that does not load is skipped (and named in `problems`), so
    one bad file does not take the console down."""
    out = []
    for fn in sorted(os.listdir(HERE)):
        if fn.endswith(".json"):
            try:
                out.append(Workflow.load(os.path.join(HERE, fn)))
            except Exception as e:                          # noqa: BLE001 - reported, not fatal
                if problems is not None:
                    problems.append(f"{fn}: {e}")
    return out


def check_expect(expect: Dict[str, object], phone, start: Dict[str, object]) -> Optional[bool]:
    """The workflow's expected result against the phone's true state (simulated phone only).  None: nothing to
    check, or no way to check it."""
    if not expect or phone is None:
        return None
    for k, v in expect.items():
        if k == "sent":
            who, text = (list(v) + ["", ""])[:2]
            if not any(w == who and t.strip() == text for w, t in getattr(phone, "sent", [])):
                return False
        elif k == "toggled":
            if getattr(phone, str(v), None) == start.get(str(v)):
                return False
        elif k == "charging":
            bat = getattr(phone, "battery", None)
            if bat is None or bool(getattr(bat, "charging", None)) != bool(v):
                return False
        elif str(getattr(phone, k, None)) != str(v):
            return False
    return True
