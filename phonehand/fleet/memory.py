"""经验库：每个岗位流程的每一步，记下成功次数、上次成功的做法、遇到过的问题。所有工位共用一个文件，
一台学到的，其他工位下一次执行这一步时都会在提示里看到（这是“智能体自我积累经验”，不重新训练大模型本身）。

存在 out/fleet/experience.json；多个进程同时写时用文件锁（Linux/macOS：fcntl，Windows：msvcrt）。

记下的是结构化的动作（“tap 计算器”“按 C”）和手报告的问题，不是大模型的原话：手机屏幕上的文字可能
诱导大模型写出奇怪的“想法”，原话进了经验库就会传给所有工位，所以只留动作本身，并限制长度。
页面显示时一律按纯文本显示（console.py）。
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Dict, List, Optional

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "fleet")
MAX_TIPS = 6
MAX_TEXT = 80


def _clean(s, n: int = MAX_TEXT) -> str:
    """One short line of plain text."""
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def _act(a: dict) -> str:
    """An action as the hand did it, not as the brain described it: 'tap (512,830)' / 'swipe' / 'home'."""
    s = str(a.get("action") or "?")
    if a.get("target"):
        s += f" {a['target']}"
    return _clean(s, 40)


@contextlib.contextmanager
def _locked(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "a+") as lk:
        try:
            import fcntl
            fcntl.flock(lk, fcntl.LOCK_EX)
            yield
            return
        except ImportError:
            pass
        import msvcrt                              # Windows: the stations are separate processes too
        lk.seek(0)
        for k in range(600):
            try:
                msvcrt.locking(lk.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError:
                if k == 599:
                    raise TimeoutError(f"experience library is locked: {path}") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            lk.seek(0)
            msvcrt.locking(lk.fileno(), msvcrt.LK_UNLCK, 1)


def _int(v) -> int:
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return 0


def _entry(v: dict) -> dict:
    lst = lambda x: [_clean(s) for s in x][:10] if isinstance(x, list) else []      # noqa: E731
    return {"runs": _int(v.get("runs")), "ok": _int(v.get("ok")), "good": lst(v.get("good")),
            "tips": lst(v.get("tips"))[-MAX_TIPS:], "updated": _clean(v.get("updated"), 40)}


def _replace(tmp: str, path: str) -> None:
    """os.replace, retried: on Windows it fails while a reader has the file open for a moment."""
    for k in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == 49:
                raise
            time.sleep(0.05)


def library_path(llm: bool) -> str:
    """The demo brain (follows the workflow's built-in plan) and LLM brains keep separate libraries: what the demo
    did is no lesson for a model that has to find the buttons itself."""
    return os.path.join(OUT, "experience.json" if llm else "experience_demo.json")


class Experience:
    def __init__(self, path: Optional[str] = None):
        self.path = path or library_path(True)

    def _read(self) -> Dict[str, dict]:
        for k in range(20):
            if not os.path.exists(self.path):
                return {}
            try:
                with open(self.path, encoding="utf-8") as f:
                    db = json.load(f)
                if not isinstance(db, dict):
                    return {}
                # entries of the wrong shape (edited by hand, an old version) are mended, not fatal
                return {str(k): _entry(v) for k, v in db.items() if isinstance(v, dict)}
            except PermissionError:               # Windows: being replaced this very moment
                time.sleep(0.05)
            except (ValueError, UnicodeDecodeError, RecursionError):
                # a damaged file must not stop every station: set it aside (kept for a look) and start afresh
                bad = self.path + time.strftime(".damaged_%Y%m%d_%H%M%S")
                try:
                    os.replace(self.path, bad)
                except OSError:
                    pass
                return {}
        return {}

    @staticmethod
    def key(workflow: str, step: str) -> str:
        return f"{workflow} ▸ {step}"

    def hints(self, workflow: str, step: str) -> str:
        e = self._read().get(self.key(workflow, step))
        if not e:
            return ""
        parts = [f"经验库（这一步共执行 {e.get('runs', 0)} 次，成功 {e.get('ok', 0)} 次）"]
        if e.get("good"):
            parts.append("上次成功的做法：" + " → ".join(e["good"]))
        if e.get("tips"):
            parts.append("注意：" + "；".join(e["tips"]))
        return "\n".join(parts)

    def record(self, workflow: str, step: str, ok: bool, actions: List[dict], station: str = "") -> None:
        """actions: [{"action", "target", "ok", "note"}] in the order they were done (target: the button or place,
        as the hand did it).  Brain-side errors (no usable reply) are not the step's fault: pass ok=None to leave
        the counts alone."""
        if ok is None:
            return
        with _locked(self.path):
            db = self._read()
            e = db.setdefault(self.key(workflow, step), {"runs": 0, "ok": 0, "good": [], "tips": [], "updated": ""})
            e["runs"] += 1
            e["ok"] += int(bool(ok))
            for a in actions:
                if not a.get("ok") and a.get("note"):
                    tip = f"「{_act(a)}」时出现过：{_clean(a['note'])}"
                    if tip not in e["tips"]:
                        e["tips"] = (e["tips"] + [tip])[-MAX_TIPS:]
            if ok:
                good = [_act(a) for a in actions if a.get("ok") and a.get("action") not in ("done", "fail")]
                if good:
                    e["good"] = good[:10]
            e["updated"] = time.strftime("%Y-%m-%d %H:%M:%S") + (f"（{_clean(station, 20)}）" if station else "")
            tmp = f"{self.path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(db, f, ensure_ascii=False, indent=1)
            _replace(tmp, self.path)

    def all(self) -> Dict[str, dict]:
        return self._read()
