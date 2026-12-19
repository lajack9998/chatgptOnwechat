"""岗位流程：一个目标 + 一组按顺序执行的中文步骤。存成 JSON，放在 fleet/workflows/ 下。

    {"name": "计算器加法检查", "goal": "验证计算器加法结果正确",
     "steps": [{"text": "回到桌面，打开计算器", "sim_plan": ["Calculator"]}, ...]}

`text` 是给大模型大脑看的步骤说明；`sim_plan` 只给“仿真演示大脑”用（不用大模型时，它按界面元素名逐个点），
真机 + 大模型时不需要。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List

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

    @staticmethod
    def from_dict(d: dict) -> "Workflow":
        return Workflow(d["name"], d.get("goal", d["name"]),
                        [Step(**s) if isinstance(s, dict) else Step(str(s)) for s in d["steps"]])

    @staticmethod
    def load(path: str) -> "Workflow":
        with open(path, encoding="utf-8") as f:
            return Workflow.from_dict(json.load(f))

    @staticmethod
    def from_text(name: str, text: str) -> "Workflow":
        """One step per line (what a person types into the console)."""
        steps = [Step(s.strip()) for s in text.splitlines() if s.strip()]
        return Workflow(name, name, steps)

    def to_dict(self) -> dict:
        return asdict(self)


def library() -> List[Workflow]:
    out = []
    for fn in sorted(os.listdir(HERE)):
        if fn.endswith(".json"):
            out.append(Workflow.load(os.path.join(HERE, fn)))
    return out
