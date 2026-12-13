"""The brain: a multimodal LLM looks at the rectified phone screen (what the eyes see) and decides the
next hand action, like a person glancing at the phone, thinking, and moving a finger.

Loop (Agent.step):
    eyes  -> stereo images -> bumper tags -> phone pose -> rectified screen image ("what I see")
    brain -> {thought, action, target in screen pixels}  (LLM over HTTP, or the oracle in simulation)
    hands -> tap / long press / swipe / home gesture, each with visual servoing of the fingertip
    check -> look again; the brain sees the result of its action in the next screenshot

Providers (no SDK dependency, plain HTTPS with urllib):
    * "openai"    - any OpenAI-compatible /chat/completions endpoint with image input
    * "anthropic" - the Anthropic Messages API (/v1/messages) with image input
The model name is never hard-coded: set PHONEHAND_MODEL (or "model" in the repository's config.json).
Keys come from PHONEHAND_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY or config.json (open_ai_api_key).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from ..model import params as P

NX, NY = P.PHONE.px
ACTIONS = ("tap", "long_press", "swipe", "home", "wait", "done", "fail", "plug_charger", "unplug_charger")


# ----------------------------------------------------------------------------- action schema
@dataclass
class Action:
    action: str                         # one of ACTIONS
    x: float = 0.0                      # native screen pixels (0..NX, 0..NY), top-left origin
    y: float = 0.0
    x2: float = 0.0                     # swipe end
    y2: float = 0.0
    thought: str = ""
    raw: str = ""
    battery: Optional[int] = None       # what the brain read on the status bar (percent), if it reported it
    charging: Optional[bool] = None

    def valid(self) -> bool:
        if self.action not in ACTIONS:
            return False
        if self.action in ("tap", "long_press", "swipe"):
            pts = [(self.x, self.y)] + ([(self.x2, self.y2)] if self.action == "swipe" else [])
            return all(0 <= px <= NX and 0 <= py <= NY for px, py in pts)
        return True


SYSTEM_PROMPT = f"""You are the brain of a robot that operates a smartphone with a human-like hand.
You see the phone screen as an image (a rectified camera view). Each turn, decide ONE next action.
Coordinates are in the screenshot's pixel grid given in the message (origin top-left).
Reply with a single JSON object and nothing else:
{{"thought": "<short reasoning>", "action": "tap|long_press|swipe|home|wait|done|fail|plug_charger|unplug_charger",
  "x": <int>, "y": <int>, "x2": <int>, "y2": <int>, "battery": <percent shown in the status bar>,
  "charging": <true if the charging bolt is shown>}}
- tap / long_press: x, y = centre of the target.  swipe: from (x, y) to (x2, y2) (scrolling).
- home: go to the home screen.  wait: let the screen settle.  done: the task is complete.
- plug_charger / unplug_charger: the hand connects / removes the magnetic charging cable (only when the
  task asks for it; everyday charging is decided by the robot's own habits).
- A system dialog (e.g. low battery) must be closed before the app can be used.
- fail: the task cannot be completed.  Never invent UI that you cannot see.
你是机器人的大脑：根据屏幕截图一步一步完成任务，每次只输出一个 JSON 动作。"""


def parse_action(text: str, sx: float = 1.0, sy: float = 1.0) -> Action:
    """Extract the first JSON object from the model's reply; scale screenshot px -> native px."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return Action("fail", thought="no JSON in reply", raw=text)
    blob = m.group(0)
    for cand in (blob, blob[: blob.rfind("}") + 1]):
        try:
            d = json.loads(cand)
            break
        except json.JSONDecodeError:
            d = None
    if not isinstance(d, dict):
        return Action("fail", thought="unparsable JSON", raw=text)
    a = str(d.get("action", "fail")).strip().lower()

    def num(k):
        try:
            return float(d.get(k, 0) or 0)
        except (TypeError, ValueError):
            return 0.0
    bat = d.get("battery")
    try:
        bat = None if bat is None else int(float(str(bat).strip().rstrip("%")))
    except ValueError:
        bat = None
    chg = d.get("charging")
    chg = chg if isinstance(chg, bool) else (str(chg).lower() in ("true", "yes", "1") if chg is not None else None)
    return Action(a, num("x") * sx, num("y") * sy, num("x2") * sx, num("y2") * sy, str(d.get("thought", "")), text,
                  bat, chg)


# ----------------------------------------------------------------------------- providers
def _png_b64(img: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _repo_config() -> dict:
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


@dataclass
class LLMConfig:
    provider: str
    model: str
    api_key: str
    api_base: str
    timeout_s: float = 60.0
    max_tokens: int = 400

    @staticmethod
    def from_env() -> "LLMConfig":
        cfg = _repo_config()
        provider = os.environ.get("PHONEHAND_PROVIDER", "openai").lower()
        model = os.environ.get("PHONEHAND_MODEL") or cfg.get("model") or ""
        if not model:
            raise RuntimeError("set PHONEHAND_MODEL (a vision-capable model name) or 'model' in config.json")
        if provider == "anthropic":
            key = os.environ.get("PHONEHAND_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")
            base = os.environ.get("PHONEHAND_API_BASE", "https://api.anthropic.com")
        else:
            key = os.environ.get("PHONEHAND_API_KEY") or os.environ.get("OPENAI_API_KEY") or cfg.get("open_ai_api_key", "")
            base = os.environ.get("PHONEHAND_API_BASE") or cfg.get("open_ai_api_base") or "https://api.openai.com/v1"
        if not key:
            raise RuntimeError("no API key: set PHONEHAND_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY)")
        return LLMConfig(provider, model, key, base.rstrip("/"))


class ChatProvider(Protocol):
    def complete(self, system: str, history: List[dict], text: str, image: np.ndarray) -> str: ...


def _post(url: str, headers: Dict[str, str], body: dict, timeout: float, retries: int = 3) -> dict:
    data = json.dumps(body).encode()
    last = None
    for k in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
            if e.code not in (408, 409, 429, 500, 502, 503, 504, 529):
                break
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
        time.sleep(1.5 * (2 ** k))
    raise RuntimeError(f"LLM request failed: {last}")


@dataclass
class OpenAICompatible:
    cfg: LLMConfig

    def complete(self, system: str, history: List[dict], text: str, image: np.ndarray) -> str:
        msgs = [{"role": "system", "content": system}] + history + [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png_b64(image)}}]}]
        body = {"model": self.cfg.model, "messages": msgs, "max_tokens": self.cfg.max_tokens, "temperature": 0}
        r = _post(self.cfg.api_base + "/chat/completions", {"Authorization": f"Bearer {self.cfg.api_key}"},
                  body, self.cfg.timeout_s)
        return r["choices"][0]["message"]["content"] or ""


@dataclass
class AnthropicMessages:
    cfg: LLMConfig

    def complete(self, system: str, history: List[dict], text: str, image: np.ndarray) -> str:
        msgs = history + [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(image)}},
            {"type": "text", "text": text}]}]
        body = {"model": self.cfg.model, "system": system, "messages": msgs, "max_tokens": self.cfg.max_tokens}
        r = _post(self.cfg.api_base + "/v1/messages",
                  {"x-api-key": self.cfg.api_key, "anthropic-version": "2023-06-01"}, body, self.cfg.timeout_s)
        return "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")


def make_provider(cfg: Optional[LLMConfig] = None) -> ChatProvider:
    cfg = cfg or LLMConfig.from_env()
    return AnthropicMessages(cfg) if cfg.provider == "anthropic" else OpenAICompatible(cfg)


# ----------------------------------------------------------------------------- brains
class Brain(Protocol):
    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action: ...


@dataclass
class LLMBrain:
    """Vision-language model brain.  The screenshot is down-scaled to `view_w` px wide (like a glance);
    the reply's pixel coordinates are mapped back to native screen pixels."""
    provider: ChatProvider
    view_w: int = 540
    keep_turns: int = 4
    _hist: List[dict] = field(default_factory=list)

    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action:
        from PIL import Image
        h, w = screen.shape[:2]
        vw = self.view_w
        vh = int(round(h * vw / w))
        view = np.asarray(Image.fromarray(screen.astype(np.uint8)).resize((vw, vh), Image.BILINEAR))
        last = "; ".join(f"{a.action}({a.x:.0f},{a.y:.0f})" for a in history[-5:]) or "none"
        text = (f"Task: {task}\nScreenshot size: {vw} x {vh} px.\nPrevious actions (native px): {last}\n"
                f"What is the next action?")
        reply = self.provider.complete(SYSTEM_PROMPT, self._hist[-2 * self.keep_turns:], text, view)
        self._hist += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        return parse_action(reply, NX / vw, NY / vh)


@dataclass
class OracleBrain:
    """Scripted 'perfect' brain for simulation and tests: reads the phone's UI tree (ground truth) and
    follows a plan of element labels.  It exercises everything except the language model itself."""
    phone: object                                       # sim.phone_ui.Phone
    plan: List[str]                                     # element labels; "@scroll:<label>" scrolls until visible
    i: int = 0

    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action:
        if getattr(self.phone, "dialog", None):
            x0, y0, x1, y1 = self.phone.elements()[0].box
            return Action("tap", (x0 + x1) / 2, (y0 + y1) / 2, thought=f"close the system dialog: {self.phone.dialog}")
        if self.i >= len(self.plan):
            return Action("done", thought="plan complete")
        step = self.plan[self.i]
        els = {e.label: e for e in self.phone.elements()}
        if step.startswith("@scroll:"):
            want = step.split(":", 1)[1]
            if any(lbl.startswith(want) for lbl in els):
                self.i += 1
                return self.decide(task, screen, history)
            return Action("swipe", NX / 2, NY * 0.70, NX / 2, NY * 0.40, thought=f"scroll to find {want}")
        match = [e for lbl, e in els.items() if lbl == step or lbl.startswith(step + ":")]
        if not match:
            if self.phone.screen != "home" and step in ("Calculator", "Messages", "Settings", "Notes"):
                return Action("home", thought="go home first")
            return Action("fail", thought=f"'{step}' not visible")
        x0, y0, x1, y1 = match[0].box
        self.i += 1
        return Action("tap", (x0 + x1) / 2, (y0 + y1) / 2, thought=f"tap {step}")

    retries: int = 0

    def on_failed(self, a: Action) -> None:
        """A tap the hand reported as not done (nothing was pressed): try the same step again (twice at most)."""
        if a.action == "tap" and self.i > 0 and self.retries < 2:
            self.i -= 1
            self.retries += 1


# ----------------------------------------------------------------------------- agent loop
@dataclass
class StepLog:
    action: Action
    ok: bool
    note: str
    hover_err_mm: List[float]
    t_s: float


class Agent:
    """Eyes + brain + hands.  `see()` returns the rectified screen image in native orientation."""

    def __init__(self, hands, brain: Brain, see: Callable[[], Optional[np.ndarray]], habit=None,
                 battery_clock: Optional[Callable[[], float]] = None,
                 dialog_sense: Optional[Callable[[], Optional[str]]] = None):
        """habit: brain.habits.ChargingHabit (when to plug / unplug, decided like a person);
        battery_clock(): battery time in s; dialog_sense(): text of a system dialog on screen, if any."""
        self.hands, self.brain, self.see = hands, brain, see
        self.habit, self.battery_clock, self.dialog_sense = habit, battery_clock, dialog_sense
        self.history: List[Action] = []
        self.log: List[StepLog] = []
        self.battery_seen: List[Tuple[float, float, bool]] = []    # (t, level, charging) as read by the eyes

    def _habit_action(self, screen: np.ndarray) -> Optional[Action]:
        if self.habit is None or screen is None:
            return None
        last = self.history[-1] if self.history else None
        if last is not None and last.battery is not None:
            level, charging = last.battery / 100.0, bool(last.charging)       # the LLM read the status bar
        else:
            from ..vision.statusbar import read_battery
            rd = read_battery(screen)
            if rd is None:
                return None
            level, charging = rd.level, rd.charging
        t = self.battery_clock() if self.battery_clock else time.time()
        self.battery_seen.append((t, level, charging))
        dialog = self.dialog_sense() if self.dialog_sense else None
        what = self.habit.decide(t, level, charging, dialog)
        if what is None:
            return None
        return Action("plug_charger" if what == "plug" else "unplug_charger", thought=self.habit.log[-1])

    def execute(self, a: Action):
        from ..vision.tracking import native_px_to_mm
        h = self.hands
        if a.action == "tap":
            return h.tap_native(a.x, a.y)
        if a.action == "long_press":
            u, v = native_px_to_mm(a.x, a.y)
            return h.long_press(u, v)
        if a.action == "swipe":
            u0, v0 = native_px_to_mm(a.x, a.y)
            u1, v1 = native_px_to_mm(a.x2, a.y2)
            return h.swipe(u0, v0, u1, v1)
        if a.action == "plug_charger":
            return h.plug_charger()
        if a.action == "unplug_charger":
            return h.unplug_charger()
        if a.action == "home":
            # the system 'home' gesture: swipe up from the bottom edge of the display
            u0, v0 = native_px_to_mm(NX / 2, NY - 40)
            u1, v1 = native_px_to_mm(NX / 2, NY - 700)
            return h.swipe(u0, v0, u1, v1, T=0.25)
        return None

    def step(self, task: str) -> Action:
        t0 = time.time()
        self.hands.park()
        self.hands.update_phone()
        screen = self.see()
        a = self._habit_action(screen)
        if a is not None:
            pass
        elif screen is None:
            a = Action("wait", thought="phone not visible")
        else:
            a = self.brain.decide(task, screen, self.history)
        if not a.valid():
            a = Action("wait", thought=f"invalid action rejected: {a.raw[:120]}")
        rep = self.execute(a)
        ok = True if rep is None else bool(rep.ok)
        if not ok and hasattr(self.brain, "on_failed"):
            self.brain.on_failed(a)                 # the hand could not do it: the brain may try again
        self.history.append(a)
        self.log.append(StepLog(a, ok, "" if rep is None else rep.note,
                                [] if rep is None else list(rep.hover_error_mm), time.time() - t0))
        return a

    def run(self, task: str, max_steps: int = 30) -> bool:
        for _ in range(max_steps):
            a = self.step(task)
            if a.action in ("done", "fail"):
                return a.action == "done"
        return False

    def report(self) -> List[dict]:
        out = []
        for s in self.log:
            d = asdict(s)
            d["action"] = {k: v for k, v in asdict(s.action).items() if k != "raw"}
            out.append(d)
        return out
