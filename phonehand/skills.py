"""Skills learned from the language model: a successful run becomes a program the robot replays by itself.

How it works (no model weights are trained here; this is learning by demonstration):

1. The first time a step is done, the big model ("teacher") decides every action from the screenshots.
   `Recorder` wraps the brain and keeps, for every action, the screen it was decided on.
2. When the step (and the whole workflow's `expect`, if it has one) succeeds, `SkillLibrary.learn` stores the
   successful actions as a skill: for each action a small picture of the screen ("is this the same screen?")
   and, for taps, the picture around the tap point ("where is that button now?").
3. Next time `SkillBrain` replays the skill: it finds the button's picture in the current screenshot and taps
   where it is now (it tolerates layout shifts), with no model call.  When the screen does not look like the
   recording (a pop-up, a different app version), it asks the teacher for that one decision.  After the run the
   skill is re-learned from what actually worked, so it keeps up with the phone.
4. `export_dataset` writes every successful (screenshot, action) pair as PNG + JSONL: training data if you want to
   fine-tune a smaller vision model of your own later.

A skill is replayed only in the step it was learned for (same workflow name + step text) and is dropped after
`MAX_FAILS` failed replays in a row.  Like the experience library, a skill stores actions and picture patches,
never the model's own words.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .brain.agent import NX, NY, Action

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(ROOT, "out", "skills")
SIG = (24, 48)              # screen signature size (w, h), grey
STATUS_FRAC = 0.06          # the status bar (clock, battery) is left out of every comparison
PATCH_MM = (9.0, 14.0, 20.0, 28.0)   # side of the picture kept around a tap point: the smallest that is distinctive
MATCH_MIN = 0.80            # normalised correlation needed to trust a found button
SAME_SCREEN = 0.85          # signature correlation for "this is the screen the action was taught on"
MAX_FAILS = 3
REPLAYABLE = ("tap", "long_press", "swipe", "home", "wait", "plug_charger", "unplug_charger")


# ----------------------------------------------------------------------------- pictures
def _grey(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float32)
    return a.mean(axis=2) if a.ndim == 3 else a


def signature(img: np.ndarray) -> np.ndarray:
    from PIL import Image
    g = _grey(img)
    g = g[int(g.shape[0] * STATUS_FRAC):]
    s = np.asarray(Image.fromarray(g.astype(np.uint8)).resize(SIG, Image.BILINEAR), np.float32)
    return s


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if d < 1e-6:                       # flat pictures: the same if the levels agree
        return 1.0 if abs(float(a.mean() - b.mean())) < 8 else 0.0
    return float((a * b).sum() / d)


def same_screen(a_sig: np.ndarray, b_sig: np.ndarray) -> float:
    return _ncc(np.asarray(a_sig, np.float32), np.asarray(b_sig, np.float32))


def _to_img(x_native: float, y_native: float, shape) -> Tuple[float, float]:
    h, w = shape[:2]
    return x_native * w / NX, y_native * h / NY


def _to_native(xi: float, yi: float, shape) -> Tuple[float, float]:
    h, w = shape[:2]
    return xi * NX / w, yi * NY / h


def _patch_px(shape, mm: float) -> int:
    h, w = shape[:2]
    from .model import params as P
    return max(16, int(round(mm * w / P.PHONE.screen[0])))


def distinctive_patch(img: np.ndarray, xi: float, yi: float) -> Optional[np.ndarray]:
    """The smallest picture around (xi, yi) that has texture and is found only at its own place on the screen
    (a flat-coloured icon needs its border and label; two look-alike buttons need more of their surroundings)."""
    for mm in PATCH_MM:
        p = cut_patch(img, xi, yi, _patch_px(img.shape, mm))
        if p is None or float(p.std()) < 4.0:
            continue
        if _unique(img, p, (xi, yi)):
            return p
    return None


def _unique(img: np.ndarray, patch: np.ndarray, at: Tuple[float, float], margin: float = 0.08) -> bool:
    """No other place on the screen matches the patch nearly as well as its own place does."""
    import cv2
    g = _grey(img).astype(np.uint8)
    res = cv2.matchTemplate(g, patch, cv2.TM_CCOEFF_NORMED)
    s = patch.shape[0]
    x0, y0 = int(round(at[0] - s / 2)), int(round(at[1] - s / 2))
    r = max(4, s // 2)
    res[max(0, y0 - r):y0 + r + 1, max(0, x0 - r):x0 + r + 1] = -1.0      # the patch's own place
    return float(res.max()) < 1.0 - margin


END_BLOCK = 8                # end-screen check: 8 x 8 blocks of the quarter-size screenshot
END_DIFF = 28.0              # mean grey difference of a block that counts as "this part of the screen changed"


def small(img: np.ndarray) -> np.ndarray:
    """Quarter-size grey screenshot without the status bar (kept for the end-screen check)."""
    from PIL import Image
    g = _grey(img)
    g = g[int(g.shape[0] * STATUS_FRAC):]
    h, w = g.shape
    return np.asarray(Image.fromarray(g.astype(np.uint8)).resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR), np.float32)


def blocks_differ(a: np.ndarray, b: np.ndarray) -> bool:
    """True when some 8 x 8 block of two quarter-size screenshots differs: catches a small change (a display
    showing 9 instead of 19) that the whole-screen signature misses."""
    if a.shape != b.shape:
        from PIL import Image
        b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.BILINEAR), np.float32)
    d = np.abs(a - b)
    h, w = (d.shape[0] // END_BLOCK) * END_BLOCK, (d.shape[1] // END_BLOCK) * END_BLOCK
    m = d[:h, :w].reshape(h // END_BLOCK, END_BLOCK, w // END_BLOCK, END_BLOCK).mean(axis=(1, 3))
    return bool(m.max() > END_DIFF)


def changed(before: np.ndarray, after: np.ndarray) -> bool:
    """Did an action change the screen (used to keep a press the phone took although the hand reported a miss)."""
    return blocks_differ(small(before), small(after))


def cut_patch(img: np.ndarray, xi: float, yi: float, size: int) -> Optional[np.ndarray]:
    g = _grey(img)
    h, w = g.shape
    x0, y0 = int(round(xi - size / 2)), int(round(yi - size / 2))
    if x0 < 0 or y0 < 0 or x0 + size > w or y0 + size > h:
        x0, y0 = min(max(x0, 0), w - size), min(max(y0, 0), h - size)
    p = g[y0:y0 + size, x0:x0 + size]
    return p.astype(np.uint8) if p.shape == (size, size) else None


def find_patch(img: np.ndarray, patch: np.ndarray, near: Tuple[float, float], search_frac: float = 0.35) -> Tuple[Optional[Tuple[float, float]], float]:
    """Where the patch is in img (centre, image px) near its taught place, and how well it matches."""
    import cv2
    g = _grey(img).astype(np.uint8)
    h, w = g.shape
    s = patch.shape[0]
    r = int(search_frac * max(h, w))
    x0, y0 = max(0, int(near[0] - r)), max(int(h * STATUS_FRAC), int(near[1] - r))
    x1, y1 = min(w, int(near[0] + r)), min(h, int(near[1] + r))
    if x1 - x0 < s or y1 - y0 < s:
        return None, 0.0
    res = cv2.matchTemplate(g[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    if not np.isfinite(mx):
        return None, 0.0
    return (x0 + loc[0] + s / 2, y0 + loc[1] + s / 2), float(mx)


def _png(a: np.ndarray) -> str:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def _unpng(s: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))))


# ----------------------------------------------------------------------------- skill
@dataclass
class SkillStep:
    action: str
    x: float = 0.0
    y: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    sig: str = ""                       # PNG of the screen signature the action was taught on
    patch: str = ""                     # PNG of the picture around the tap point (taps / long presses)


@dataclass
class Skill:
    key: str                            # "<workflow>\n<step text>" (or a task sentence)
    steps: List[SkillStep]
    end_sig: str = ""                   # the screen when the step was done
    end_img: str = ""                   # quarter-size grey picture of that screen (block-by-block end check)
    learned: float = field(default_factory=time.time)
    runs: int = 0                       # replays
    ok_runs: int = 0
    fails_in_row: int = 0
    teacher_calls_saved: int = 0


class Recorder:
    """Wraps a brain and keeps (screen, action) for every decision, for learning afterwards."""

    def __init__(self, inner):
        self.inner = inner
        self.pairs: List[Tuple[np.ndarray, Action]] = []

    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action:
        a = self.inner.decide(task, screen, history)
        self.pairs.append((np.asarray(screen).copy(), a))
        return a

    def on_failed(self, a: Action, note: str = "") -> None:
        if hasattr(self.inner, "on_failed"):
            self.inner.on_failed(a, note)

    def __getattr__(self, k):
        return getattr(self.inner, k)


def successful_pairs(rec: Recorder, agent_log) -> Tuple[List[Tuple[np.ndarray, Action]], Optional[np.ndarray]]:
    """The recorder's decisions that took effect, in order, and the screen the final 'done' was decided on.

    An action counts when the hands reported it done, or - for a screen action the hands reported as missed -
    when the next screen differs from the one it was decided on (the phone took the press although the fingertip
    sensor said otherwise).  A miss that changed nothing is left out, so a replay does not press twice."""
    ok_of = {id(s.action): bool(s.ok) for s in agent_log}
    out, end = [], None
    pairs = rec.pairs
    for i, (scr, a) in enumerate(pairs):
        if a.action == "done":
            end = scr
            continue
        if a.action not in REPLAYABLE or a.action == "wait":
            continue
        took = ok_of.get(id(a), False)
        if not took and a.action in ("tap", "long_press", "swipe") and i + 1 < len(pairs):
            took = changed(scr, pairs[i + 1][0])
        if took:
            out.append((scr, a))
    return out, end


class SkillBrain:
    """Replays a skill; asks the teacher brain (if any) when the screen is not what the skill expects."""

    def __init__(self, skill: Skill, teacher=None):
        self.skill, self.teacher = skill, teacher
        self.i = 0
        self.teacher_calls = 0
        self.replayed = 0
        self.diverged = False
        self.why: List[str] = []

    def _ask_teacher(self, task, screen, history, why) -> Action:
        self.diverged = True
        self.why.append(why)
        if self.teacher is None:
            return Action("fail", thought=f"skill does not fit this screen ({why}) and there is no teacher")
        self.teacher_calls += 1
        return self.teacher.decide(task, screen, history)

    def decide(self, task: str, screen: np.ndarray, history: List[Action]) -> Action:
        sk = self.skill
        if self.diverged:                     # once off the recording, the teacher finishes the step
            return self._ask_teacher(task, screen, history, "already off the recording")
        sig = signature(screen)
        if self.i >= len(sk.steps):
            same = not sk.end_sig or same_screen(sig, _unpng(sk.end_sig)) >= SAME_SCREEN
            if same and sk.end_img and blocks_differ(small(screen), _unpng(sk.end_img).astype(np.float32)):
                same = False                  # e.g. the display shows 9 where the recording ended on 19
            if same:
                return Action("done", thought=f"skill finished ({self.replayed} actions replayed)")
            return self._ask_teacher(task, screen, history, "the end screen differs from the recording")
        st = sk.steps[self.i]
        if st.action in ("tap", "long_press") and st.patch:
            patch = _unpng(st.patch)
            near = _to_img(st.x, st.y, screen.shape)
            at, score = find_patch(screen, patch, near)
            if at is None or score < MATCH_MIN:
                return self._ask_teacher(task, screen, history, f"button of step {self.i + 1} not found (match {score:.2f})")
            x, y = _to_native(at[0], at[1], screen.shape)
            a = Action(st.action, x=x, y=y, thought=f"skill step {self.i + 1}/{len(sk.steps)} (button found, match {score:.2f})")
        else:
            if st.sig and same_screen(sig, _unpng(st.sig)) < SAME_SCREEN:
                return self._ask_teacher(task, screen, history, f"screen of step {self.i + 1} differs from the recording")
            a = Action(st.action, x=st.x, y=st.y, x2=st.x2, y2=st.y2, thought=f"skill step {self.i + 1}/{len(sk.steps)}")
        self.i += 1
        self.replayed += 1
        return a

    def on_failed(self, a: Action, note: str = "") -> None:
        # the hands could not do it (e.g. a missed press): the same skill action is tried again on the next look
        if not self.diverged and self.i > 0 and a.thought.startswith("skill step"):
            self.i -= 1
            self.replayed -= 1
        elif self.teacher is not None and hasattr(self.teacher, "on_failed"):
            self.teacher.on_failed(a, note)


# ----------------------------------------------------------------------------- library
class SkillLibrary:
    """Skills on disk (one JSON file; a lock keeps parallel stations from clobbering it)."""

    def __init__(self, folder: str = DEFAULT_DIR):
        self.folder = folder
        self.path = os.path.join(folder, "skills.json")

    @staticmethod
    def key(workflow: str, step: str) -> str:
        return f"{workflow.strip()}\n{step.strip()}"

    def _load(self) -> Dict[str, dict]:
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
        except OSError:
            return {}
        except ValueError:
            d = None
        if not isinstance(d, dict):                     # keep the damaged file, start a new library, say so
            bad = f"{self.path}.corrupt-{int(time.time())}"
            try:
                os.replace(self.path, bad)
                print(f"skills: {self.path} was not readable; kept as {bad}, starting an empty library", file=sys.stderr)
            except OSError:
                pass
            return {}
        return d

    def _save(self, d: Dict[str, dict]) -> None:
        os.makedirs(self.folder, exist_ok=True)
        tmp = self.path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def _locked(self, fn):
        from .fleet.memory import _locked                # same cross-platform file lock as the experience library
        os.makedirs(self.folder, exist_ok=True)
        with _locked(self.path):
            d = self._load()
            out = fn(d)
            self._save(d)
            return out

    def get(self, key: str) -> Optional[Skill]:
        e = self._load().get(key)
        if not isinstance(e, dict):
            return None
        try:
            sk = Skill(key=key, steps=[SkillStep(**s) for s in e.get("steps", [])],
                       **{k: e[k] for k in ("end_sig", "end_img", "learned", "runs", "ok_runs", "fails_in_row",
                                            "teacher_calls_saved") if k in e})
            if not sk.steps:
                return None
            for st in sk.steps:                         # a damaged or hand-edited entry is not replayed
                if st.action not in REPLAYABLE or st.action == "wait":
                    return None
                for v in (st.x, st.y, st.x2, st.y2):
                    if not isinstance(v, (int, float)) or not math.isfinite(v):
                        return None
                for p in (st.sig, st.patch):
                    if p:
                        _unpng(p)
            for p in (sk.end_sig, sk.end_img):
                if p:
                    _unpng(p)
            return sk
        except Exception:                               # noqa: BLE001 - TypeError, bad base64 / PNG
            return None

    def names(self) -> List[str]:
        return sorted(self._load())

    def learn(self, key: str, pairs: List[Tuple[np.ndarray, Action]], end_screen: Optional[np.ndarray]) -> Optional[Skill]:
        """Store the successful actions of a run as the skill for `key` (replacing an older recording)."""
        steps = []
        for scr, a in pairs:
            if a.action not in REPLAYABLE or a.action == "wait":
                continue
            st = SkillStep(a.action, float(a.x), float(a.y), float(a.x2), float(a.y2), sig=_png(signature(scr)))
            if a.action in ("tap", "long_press"):
                xi, yi = _to_img(a.x, a.y, scr.shape)
                p = distinctive_patch(scr, xi, yi)
                if p is None:                                   # nothing there can be found again for sure
                    return None
                st.patch = _png(p)
            steps.append(st)
        if not steps:
            return None
        sk = Skill(key=key, steps=steps, end_sig=_png(signature(end_screen)) if end_screen is not None else "",
                   end_img=_png(small(end_screen)) if end_screen is not None else "")

        def put(d):
            old = d.get(key) or {}
            e = asdict(sk)
            e.pop("key")
            for k in ("runs", "ok_runs", "teacher_calls_saved"):
                e[k] = int(old.get(k, 0))
            d[key] = e
        self._locked(put)
        return sk

    def result(self, key: str, ok: bool, teacher_calls: int, replayed: int) -> None:
        """Book-keeping after a replay: success counts, calls saved; a skill failing MAX_FAILS times in a row is
        dropped (the teacher records a new one next time)."""
        def upd(d):
            e = d.get(key)
            if not isinstance(e, dict):
                return
            e["runs"] = int(e.get("runs", 0)) + 1
            if ok:
                e["ok_runs"] = int(e.get("ok_runs", 0)) + 1
                e["fails_in_row"] = 0
                e["teacher_calls_saved"] = int(e.get("teacher_calls_saved", 0)) + replayed
            else:
                e["fails_in_row"] = int(e.get("fails_in_row", 0)) + 1
                if e["fails_in_row"] >= MAX_FAILS:
                    del d[key]
        self._locked(upd)

    def forget(self, key: str) -> None:
        self._locked(lambda d: d.pop(key, None))


def export_dataset(pairs: List[Tuple[np.ndarray, Action]], key: str, folder: str = os.path.join(DEFAULT_DIR, "dataset")) -> int:
    """Append successful (screenshot, action) pairs as PNG + dataset.jsonl (for fine-tuning a model later)."""
    from PIL import Image
    os.makedirs(os.path.join(folder, "img"), exist_ok=True)
    n = 0
    with open(os.path.join(folder, "dataset.jsonl"), "a", encoding="utf-8") as f:
        for scr, a in pairs:
            name = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}.png"      # unique across calls
            Image.fromarray(np.asarray(scr, np.uint8)).save(os.path.join(folder, "img", name))
            f.write(json.dumps({"image": f"img/{name}", "task": key, "screen_native_px": [NX, NY],
                                "action": {k: v for k, v in asdict(a).items() if k in ("action", "x", "y", "x2", "y2")}},
                               ensure_ascii=False) + "\n")
            n += 1
    return n


@dataclass
class StepRun:
    """What one step of a workflow left for the skill library, kept until the workflow's result is known."""
    key: str
    pairs: List[Tuple[np.ndarray, Action]]
    end: Optional[np.ndarray]
    replay: Optional[SkillBrain]          # the skill brain, when the step was replayed from a skill
    ok: bool


def book_and_learn(lib: SkillLibrary, runs: List[StepRun], status: str, learn: bool = True) -> List[str]:
    """After a workflow: book the replayed skills and learn the new ways, by the workflow's result.

    * verified / reported (nothing to check): every replayed skill counts a success; a step the teacher did (or
      helped with) is learned.
    * failed: only the step that failed is blamed (its skill counts a failure); nothing is learned.
    * error (the model was unreachable, a program error): nothing is booked, nothing learned.
    Returns the keys learned."""
    good = status in ("verified", "reported")
    learned = []
    if status == "error":
        return learned
    for r in runs:
        if r.replay is not None and (good or not r.ok):
            lib.result(r.key, good, r.replay.teacher_calls, r.replay.replayed)
        if learn and good and r.ok and (r.replay is None or r.replay.diverged):
            if lib.learn(r.key, r.pairs, r.end) is not None:
                learned.append(r.key)
    return learned
