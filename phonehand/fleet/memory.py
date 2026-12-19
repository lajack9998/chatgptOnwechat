"""经验库：每个岗位流程的每一步，记下成功次数、上次成功的做法、遇到过的问题。所有工位共用一个文件，
一台学到的，其他工位下一次执行这一步时都会在提示里看到（这是“智能体自我积累经验”，不重新训练大模型本身）。

存在 out/fleet/experience.json；多个进程同时写时用文件锁。
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Dict, List, Optional

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "fleet")
MAX_TIPS = 6


@contextlib.contextmanager
def _locked(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "w") as lk:
        try:
            import fcntl
            fcntl.flock(lk, fcntl.LOCK_EX)
        except ImportError:                       # Windows: single-writer is fine for a console on one PC
            pass
        yield


class Experience:
    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(OUT, "experience.json")

    def _read(self) -> Dict[str, dict]:
        if not os.path.exists(self.path):
            return {}
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def key(workflow: str, step: str) -> str:
        return f"{workflow} ▸ {step}"

    def hints(self, workflow: str, step: str) -> str:
        e = self._read().get(self.key(workflow, step))
        if not e:
            return ""
        parts = [f"经验库（这一步共执行 {e['runs']} 次，成功 {e['ok']} 次）"]
        if e.get("good"):
            parts.append("上次成功的做法：" + " → ".join(e["good"]))
        if e.get("tips"):
            parts.append("注意：" + "；".join(e["tips"]))
        return "\n".join(parts)

    def record(self, workflow: str, step: str, ok: bool, actions: List[dict], station: str = "") -> None:
        """actions: [{"action", "thought", "ok", "note"}] in the order they were done."""
        with _locked(self.path):
            db = self._read()
            e = db.setdefault(self.key(workflow, step), {"runs": 0, "ok": 0, "good": [], "tips": [], "updated": ""})
            e["runs"] += 1
            e["ok"] += int(ok)
            for a in actions:
                if not a.get("ok") and a.get("note"):
                    tip = f"「{a.get('thought') or a['action']}」时出现过：{a['note']}"
                    if tip not in e["tips"]:
                        e["tips"] = (e["tips"] + [tip])[-MAX_TIPS:]
            if ok:
                good = [a.get("thought") or a["action"] for a in actions if a.get("ok") and a["action"] != "done"]
                if good:
                    e["good"] = good[:10]
            e["updated"] = time.strftime("%Y-%m-%d %H:%M:%S") + (f"（{station}）" if station else "")
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(db, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)

    def all(self) -> Dict[str, dict]:
        return self._read()
