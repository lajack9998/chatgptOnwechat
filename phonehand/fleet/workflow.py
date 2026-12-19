"""岗位流程：一个目标 + 一组按顺序执行的中文步骤。存成 JSON，放在 fleet/workflows/ 下。

    {"name": "计算器加法检查", "goal": "验证计算器加法结果正确",
     "steps": [{"text": "回到桌面，打开计算器", "sim_plan": ["Calculator"]}, ...]}

`text` 是给大模型大脑看的步骤说明；`sim_plan` 只给“仿真演示大脑”用（不用大模型时，它按界面元素名逐个点），
真机 + 大模型时不需要。

`expect`（可选）：流程做完后要核对的结果，不信大脑的一面之词。仿真工位直接读手机的真实状态：
    {"calc_display": "19"}            计算器显示 19
    {"sent": ["Bob", "hi"]}           给 Bob 发出了 hi
    {"toggled": "dark_mode"}          深色模式和开始时相反
真机工位没有办法读手机内部状态，报告里会如实写“大脑报告完成，未核对”。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows")


@dataclass
class Step:
    text: str
    sim_plan: List[str] = field(default_factory=list)
    max_actions: int = 12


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
            if isinstance(s, dict):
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
        elif str(getattr(phone, k, None)) != str(v):
            return False
    return True
