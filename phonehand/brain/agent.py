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
import math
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
    dialog: Optional[str] = None        # text of a system dialog the brain saw on screen, if any

    def valid(self) -> bool:
        if self.action not in ACTIONS:
            return False
        if self.action in ("tap", "long_press", "swipe"):
            pts = [(self.x, self.y)] + ([(self.x2, self.y2)] if self.action == "swipe" else [])
            return all(px is not None and py is not None and math.isfinite(px) and math.isfinite(py)
                       and 0 <= px <= NX and 0 <= py <= NY for px, py in pts)
        return True


SYSTEM_PROMPT = f"""You are the brain of a robot that operates a smartphone with a human-like hand.
You see the phone screen as an image (a rectified camera view). Each turn, decide ONE next action.
Coordinates are in the screenshot's pixel grid given in the message (origin top-left).
Reply with a single JSON object and nothing else:
{{"thought": "<short reasoning>", "action": "tap|long_press|swipe|home|wait|done|fail|plug_charger|unplug_charger",
  "x": <int>, "y": <int>, "x2": <int>, "y2": <int>, "battery": <percent shown in the status bar>,
  "charging": <true if the charging bolt is shown>, "dialog": <text of a system dialog on screen, or null>}}
- tap / long_press: x, y = centre of the target.  swipe: from (x, y) to (x2, y2) (scrolling).
- home: go to the home screen.  wait: let the screen settle.  done: the task is complete.
- plug_charger / unplug_charger: the hand connects / removes the magnetic charging cable (only when the
  task asks for it; everyday charging is decided by the robot's own habits).
- A system dialog (e.g. low battery) must be closed before the app can be used.
- fail: the task cannot be completed.  Never invent UI that you cannot see.
你是机器人的大脑：根据屏幕截图一步一步完成任务，每次只输出一个 JSON 动作。"""


EDGE_CLIP = 0.02          # coordinates up to 2 % outside the screenshot are clipped onto its edge


def parse_action(text: str, sx: float = 1.0, sy: float = 1.0) -> Action:
    """Extract the first JSON object from the model's reply; scale screenshot px -> native px.

    A reply that cannot be read becomes action "invalid" (the agent tells the model and asks again); a
    tap / long_press / swipe without finite numeric coordinates is "invalid" too, never a tap at (0, 0)."""
    d = None
    for m in re.finditer(r"\{", text):
        depth = 0
        for j in range(m.start(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                try:
                    cand = json.loads(text[m.start():j + 1])
                except json.JSONDecodeError:
                    cand = None
                if isinstance(cand, dict) and "action" in cand:
                    d = cand
                break
        if d is not None:
            break
    if d is None:
        return Action("invalid", thought="no readable JSON action in the reply", raw=text)
    a = str(d.get("action", "")).strip().lower()

    def num(k, scale, lim):
        v = d.get(k)
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        f *= scale
        if -EDGE_CLIP * lim <= f < 0:
            f = 0.0
        elif lim < f <= (1 + EDGE_CLIP) * lim:
            f = float(lim)
        return f
    x, y, x2, y2 = num("x", sx, NX), num("y", sy, NY), num("x2", sx, NX), num("y2", sy, NY)
    need = {"tap": (x, y), "long_press": (x, y), "swipe": (x, y, x2, y2)}.get(a, ())
    if any(v is None for v in need):
        return Action("invalid", thought=f"{a} without numeric coordinates", raw=text)
    bat = d.get("battery")
    try:
        bat = None if bat is None else float(str(bat).strip().rstrip("%"))
        bat = int(bat) if bat is not None and 1 <= bat <= 100 else None      # 0, -1 or 0.85 are not readings
    except ValueError:
        bat = None
    chg = d.get("charging")
    chg = chg if isinstance(chg, bool) else (str(chg).lower() in ("true", "yes", "1") if chg is not None else None)
    dlg = d.get("dialog")
    dlg = str(dlg).strip() if dlg not in (None, "", False) and str(dlg).strip().lower() not in ("null", "none") \
        else None
    return Action(a, x or 0.0, y or 0.0, x2 or 0.0, y2 or 0.0, str(d.get("thought", "")), text, bat, chg, dlg)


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
        if not key or " " in key.strip() or key.strip().upper().startswith("YOUR"):
            raise RuntimeError("no usable API key: set PHONEHAND_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY); "
                               "the template value in config.json is not a key")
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
    _error: Optional[str] = None                 # why the last reply was rejected (told to the model)

    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action:
        from PIL import Image
        h, w = screen.shape[:2]
        vw = self.view_w
        vh = int(round(h * vw / w))
        view = np.asarray(Image.fromarray(screen.astype(np.uint8)).resize((vw, vh), Image.BILINEAR))
        last = "; ".join(f"{a.action}({a.x:.0f},{a.y:.0f})" for a in history[-5:]) or "none"
        text = (f"Task: {task}\nScreenshot size: {vw} x {vh} px.\nPrevious actions (native px): {last}\n"
                f"What is the next action?")
        if self._error:
            text += f"\nYour previous reply was rejected: {self._error}. Reply with one valid JSON action."
        try:
            reply = self.provider.complete(SYSTEM_PROMPT, self._hist[-2 * self.keep_turns:], text, view)
        except Exception as e:                       # network / API error: report it as a failed step
            self._error = None
            return Action("error", thought=f"model call failed: {type(e).__name__}: {str(e)[:160]}")
        if reply and reply.strip():
            self._hist += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        a = parse_action(reply or "", NX / vw, NY / vh)
        if not a.valid() and a.action not in ("invalid",):
            a = Action("invalid", thought=f"action {a.action!r} with off-screen coordinates "
                                          f"({a.x:.0f}, {a.y:.0f})", raw=a.raw)
        self._error = a.thought if a.action == "invalid" else None
        return a


@dataclass
class OracleBrain:
    """Scripted 'perfect' brain for simulation and tests: reads the phone's UI tree (ground truth) and
    follows a plan of element labels.  It exercises everything except the language model itself."""
    phone: object                                       # sim.phone_ui.Phone
    plan: List[str]                                     # element labels; "@scroll:<label>" scrolls until visible
    i: int = 0

    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action:
        if self.gave_up:
            return Action("fail", thought=self.gave_up)
        # a tap the hand reported as not done is retried only if it did nothing: the finger may have touched the
        # glass more lightly than the fingertip sensor can feel, and the phone took it (a person looks before
        # tapping the key again).  This brain reads the phone's UI ground truth anyway, so it asks the phone
        # whether the press registered (comparing screen pictures was fooled by the waiting hand's shadow and
        # took a missed "=" for done); without a phone log it falls back to comparing the screens.
        before, self._before = self._before, None
        before_log, self._before_log = self._before_log, None
        if before_log is not None and hasattr(self.phone, "log"):
            took = any(not str(e).startswith(("charging", "cable", "tap miss"))
                       for e in self.phone.log[before_log:])
        else:
            took = before is not None and _screen_changed(before, screen)
        if took:
            self.i += 1
            self.retries = max(0, self.retries - 1)
        self._log_n = len(getattr(self.phone, "log", []))
        self._last_screen = screen
        if self.phone.screen == "home":
            self._home_fails = 0
        if getattr(self.phone, "dialog", None):
            x0, y0, x1, y1 = self.phone.elements()[0].box
            return Action("tap", (x0 + x1) / 2, (y0 + y1) / 2, thought=f"close the system dialog: {self.phone.dialog}")
        if self.i >= len(self.plan):
            return Action("done", thought="plan complete")
        # an app just tapped must have opened (a person sees at once that the tap did nothing or opened the
        # wrong app): otherwise go back to that step, from the home screen
        if self._expect is not None:
            j, app = self._expect
            self._expect = None
            if self.phone.screen != app:
                self._reopen += 1
                if self._reopen > 2:
                    self.gave_up = f"'{app}' did not open ({self._reopen} tries)"
                    return Action("fail", thought=self.gave_up)
                self.i = j
                if self.phone.screen != "home":
                    return Action("home", thought=f"opened {self.phone.screen}, not {app}: go home")
        step = self.plan[self.i]
        els = {e.label: e for e in self.phone.elements()}
        if step.startswith("@scroll:"):
            want = step.split(":", 1)[1]
            if any(lbl.startswith(want) for lbl in els):
                self.i += 1
                self._scrolls = 0
                return self.decide(task, screen, history)
            self._scrolls += 1
            if self._scrolls > self.MAX_SCROLLS:
                self.gave_up = f"'{want}' not found after {self.MAX_SCROLLS} scrolls"
                return Action("fail", thought=self.gave_up)
            return Action("swipe", NX / 2, NY * 0.70, NX / 2, NY * 0.40, thought=f"scroll to find {want}")
        match = [e for lbl, e in els.items() if lbl == step or lbl.startswith(step + ":")]
        if not match:
            if self.phone.screen != "home" and step in self.APPS:
                return Action("home", thought="go home first")
            return Action("fail", thought=f"'{step}' not visible")
        x0, y0, x1, y1 = match[0].box
        if self.phone.screen == "home" and step in self.APPS:
            self._expect = (self.i, step)
        self.i += 1
        return Action("tap", (x0 + x1) / 2, (y0 + y1) / 2, thought=f"tap {step}")

    APPS = ("Calculator", "Messages", "Settings", "Notes")
    MAX_SCROLLS = 6
    retries: int = 0
    _expect: Optional[tuple] = None              # (plan index, app) of an app icon just tapped
    _reopen: int = 0
    _scrolls: int = 0
    gave_up: Optional[str] = None
    _fail_i: int = -1
    _before: Optional[np.ndarray] = None         # the screen when a failed tap was decided
    _before_log: Optional[int] = None            # the phone's log length then
    _log_n: int = 0
    _last_screen: Optional[np.ndarray] = None
    _home_fails: int = 0

    def on_failed(self, a: Action, note: str = "") -> None:
        """A tap the hand reported as not done (nothing was pressed): try the same step again, twice at most;
        then give the task up rather than carry on with a step missing.  If the finger touched the glass more
        than once, the phone may have taken a double tap: a plan cannot know, so it gives up."""
        if "contacts felt" in note:
            self.gave_up = f"{a.action} at ({a.x:.0f}, {a.y:.0f}): {note}"
            return
        if a.action == "home":
            # the go-home gesture is asked again by the next decide() while the screen is not home: three
            # failed attempts in a row and the task is given up
            self._home_fails += 1
            if self._home_fails >= 3:
                self.gave_up = f"home gesture failed 3 times: {note}"
            return
        if a.action in ("tap", "long_press", "swipe") and self.i > 0:
            if self._fail_i != self.i:               # a new step failing: it gets its own two retries
                self._fail_i, self.retries = self.i, 0
            if self.retries < 2:
                self.i -= 1
                self.retries += 1
                if a.action != "swipe":
                    self._before = self._last_screen
                    self._before_log = self._log_n
            else:
                self.gave_up = f"{a.action} at ({a.x:.0f}, {a.y:.0f}) failed 3 times: {a.thought}"


def _screen_changed(a: Optional[np.ndarray], b: Optional[np.ndarray], status_frac: float = 0.06) -> bool:
    """Did the screen content change (below the status bar, whose clock and battery change on their own)?
    Compared in coarse blocks (~1/30 of the width) so that the sub-pixel jitter of two rectified camera views
    of the same screen does not count, while a new digit or a toggled switch does."""
    if a is None or b is None or a.shape != b.shape:
        return False
    y0 = int(a.shape[0] * status_frac)
    k = max(4, a.shape[1] // 30)
    def blocks(im):
        g = im[y0:].astype(np.float32)
        g = g.mean(axis=-1) if g.ndim == 3 else g
        h, w = (g.shape[0] // k) * k, (g.shape[1] // k) * k
        return g[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    return int(np.sum(np.abs(blocks(a) - blocks(b)) > 12.0)) >= 2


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
    MAX_BAD_REPLIES = 3          # unusable brain replies in a row before the task is given up

    def __init__(self, hands, brain: Brain, see: Callable[[], Optional[np.ndarray]], habit=None,
                 battery_clock: Optional[Callable[[], float]] = None,
                 dialog_sense: Optional[Callable[[], Optional[str]]] = None,
                 hour_of_day: Optional[Callable[[], float]] = None, icon_reader: bool = True):
        """habit: brain.habits.ChargingHabit (when to plug / unplug, decided like a person);
        battery_clock(): battery time in s; dialog_sense(): text of a system dialog on screen, if any;
        hour_of_day(): local time in hours (default: the computer's clock when there is no battery clock);
        icon_reader: read the battery icon with vision/statusbar.py, which knows one phone's status bar only.
        False (any phone model): the battery level, bolt and dialogs come from the LLM's replies."""
        self.icon_reader = icon_reader
        self.hands, self.brain, self.see = hands, brain, see
        self.habit, self.battery_clock, self.dialog_sense = habit, battery_clock, dialog_sense
        if hour_of_day is None and battery_clock is None:
            def hour_of_day():
                lt = time.localtime()
                return lt.tm_hour + lt.tm_min / 60.0
        self.hour_of_day = hour_of_day
        self.history: List[Action] = []
        self.log: List[StepLog] = []
        self.battery_seen: List[Tuple[float, float, bool]] = []    # (t, level, charging) as read by the eyes
        self.bad_replies = 0                                         # consecutive unusable brain replies
        self.gave_up_on_brain = False      # set by the agent itself (not by anything the brain wrote)

    def _habit_action(self, screen: np.ndarray, bedtime: bool = False, day: int = 0) -> Optional[Action]:
        """Charging decided like a person: from what the eyes see on the current screen (status bar battery
        icon and a low-battery alert).  The classical readers look at this very screenshot; only when they
        cannot read it (a real phone without a calibrated icon profile) does the LLM's own reading of the
        previous screenshot stand in.  If the charging state is unknown, nothing is decided."""
        if self.habit is None or screen is None:
            return None
        from ..vision.statusbar import read_battery, read_low_battery_dialog
        rd = read_battery(screen) if self.icon_reader else None
        last = self.history[-1] if self.history else None
        if rd is not None:
            level, charging = rd.level, rd.charging
        elif last is not None and last.battery is not None and last.charging is not None:
            level, charging = last.battery / 100.0, bool(last.charging)       # the LLM read the status bar
        else:
            return None
        if self.dialog_sense is not None:
            dialog = self.dialog_sense()
        else:
            dialog = (read_low_battery_dialog(screen) if self.icon_reader else None) \
                or (last.dialog if last is not None else None)
        t = self.battery_clock() if self.battery_clock else time.time()
        self.battery_seen.append((t, level, charging))
        what = self.habit.decide(t, level, charging, dialog, day=day, bedtime=bedtime,
                                 hour=self.hour_of_day() if self.hour_of_day else None)
        if what is None:
            return None
        return Action("plug_charger" if what == "plug" else "unplug_charger", thought=self.habit.log[-1])

    def check_habit(self, bedtime: bool = False, day: int = 0) -> Optional[Action]:
        """Glance at the phone outside a task (picking it up, or putting it away at bedtime) and let the
        charging habit act on what is seen.  Returns the action carried out, if any."""
        self.hands.park()
        self.hands.update_phone()
        screen = self.see()
        a = self._habit_action(screen, bedtime=bedtime, day=day)
        if a is None:
            return None
        rep = self.execute(a)
        if rep is not None and not rep.ok:
            self.habit.on_failed(a.action.split("_")[0], self.battery_clock() if self.battery_clock else time.time())
        self.history.append(a)
        self.log.append(StepLog(a, True if rep is None else bool(rep.ok), "" if rep is None else rep.note,
                                [] if rep is None else list(rep.hover_error_mm), 0.0))
        return a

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
            rep = h.plug_charger()
            if rep is not None and not rep.ok and "slipped out of the pinch" in (rep.note or ""):
                # the head left the fingers at the port: a person looks at the phone - is it charging?
                h.park()
                getattr(h, "_settle", lambda t: None)(1.5)        # the phone shows the bolt after the PD handshake
                from ..vision.statusbar import read_battery
                scr = self.see()
                rd = read_battery(scr) if scr is not None else None
                if rd is not None and rd.charging:
                    rep.ok = True
                    rep.note += "; the status bar shows charging: it went on"
            return rep
        if a.action == "unplug_charger":
            return h.unplug_charger()
        if a.action == "home":
            # the system 'home' gesture: swipe up from the bottom edge of the display - started in the middle of
            # the 120 px (6.5 mm) gesture strip: 40 px from the edge left 2.2 mm for the finger's aim error, and a
            # pad landing on the edge of the active area made the touch flicker (down, up, down)
            u0, v0 = native_px_to_mm(NX / 2, NY - 60)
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
        bad = a.action in ("invalid", "error") or not a.valid()
        if bad:
            self.bad_replies += 1
            why = a.thought if a.action in ("invalid", "error") else f"invalid action rejected: {a.raw[:120]}"
            if self.bad_replies >= self.MAX_BAD_REPLIES:
                a = Action("fail", thought=f"{self.bad_replies} unusable brain replies in a row; last: {why}")
                self.gave_up_on_brain = True
            else:
                a = Action("wait", thought=why)     # nothing is done; the brain is asked again
        else:
            self.bad_replies = 0
        rep = self.execute(a)
        ok = (not bad) if rep is None else bool(rep.ok)
        if not ok and a.action in ("plug_charger", "unplug_charger") and self.habit is not None:
            self.habit.on_failed(a.action.split("_")[0], self.battery_clock() if self.battery_clock else time.time())
        if not ok and hasattr(self.brain, "on_failed"):
            self.brain.on_failed(a, "" if rep is None else rep.note)   # the brain may try again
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
