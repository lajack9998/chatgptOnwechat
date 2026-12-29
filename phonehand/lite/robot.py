"""The low-cost robot seen from the computer: talk to the ESP32, set the robot up, and give the brain its hands
and eyes (the interface brain/agent.py expects)."""
from __future__ import annotations

import http.client
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..motion.hands import TapReport
from ..model import params as P
from . import kin as K
from . import params as L
from .vision import Eye, PhoneProfile, check_screen, find_mark, find_screen

STATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "lite", "state.json")
NX, NY = P.PHONE.px


HOLDS = "servos did not let go"


class DeviceError(RuntimeError):
    why = ""                            # the board's own words, if it answered


class Lost(DeviceError):
    """No (complete) answer: the board may or may not have done it."""


class ContactLost(DeviceError):
    """Lost for good in the middle of a movement.  Not reported as a failed tap: that would be repeated, and the
    first one may have landed."""


WHY = {"arm folded or bent the wrong way": "手臂折叠或弯反了：已松开，请用手摆回中间姿势（肘部朝你这一侧）再试",
       "arm blocked, released": "手臂被挡住，已松开：移开障碍物再试",
       "servo bus lost": "舵机没有应答：检查接线和供电", "no answer from the arm servos": "舵机没有应答：检查接线和供电",
       "servos did not take the middle position": "舵机没有记住中间位置：检查接线后重试",
       "target out of reach": "目标超出手臂范围", "servos did not let go": "舵机没有确认松开，手臂可能还在用力：请直接断电，再检查接线和供电", "busy": "上一个动作还没做完", "wrong token": "口令不对", "stopped": "已停止（有人按了停止、启动了别的命令，或控制板断过电）；要继续就重新运行命令", "board restarted": "控制板中途重启过（供电不足？）",
       "camera not found": "没找到摄像头", "no picture": "摄像头没有出图",
       "too hot, cooling": "手机太热，等降温", "temperature sensor fault": "温度传感器断线或短路", "time is up": "到时间自动停止"}


class Stopped(ContactLost):
    """Somebody ran `stop` or another command, or the board had no power: this program may not move the arm any more."""


class Device:
    """The ESP32 over Wi-Fi.  Plain HTTP with a shared token: use it in your own home network only."""

    def __init__(self, host: str, token: str, timeout: float = 25.0):
        self.base = (host if host.startswith("http") else "http://" + host).rstrip("/")
        self.token, self.timeout = token, timeout
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open       # LAN: never by proxy

    def _req(self, path: str, data: Optional[dict] = None) -> bytes:
        r = urllib.request.Request(self.base + path, headers={"X-Token": self.token, "Content-Type": "application/json"},
                                   data=None if data is None else json.dumps(data).encode())
        try:
            with self._open(r, timeout=self.timeout) as f:
                return f.read()
        except urllib.error.HTTPError as e:
            try:
                body = e.read()[:300]
            except (OSError, http.client.HTTPException):
                raise Lost(f"{path}: 控制板的回答不完整（HTTP {e.code}）") from None
            if e.code == 404:
                raise DeviceError(f"控制板不认识 {path}：固件太旧，请重新烧录") from None
            try:
                why = json.loads(body)["error"]
            except (ValueError, KeyError, TypeError):
                why = body.decode(errors="replace")
            err = DeviceError(f"{WHY.get(str(why), why)}（{path}，HTTP {e.code}）")
            err.why = str(why)
            raise err from None
        except (OSError, http.client.HTTPException) as e:      # includes a reply cut short
            raise Lost(f"{path}: 连不上控制板（{e}）") from None

    def get(self, path: str) -> dict:
        return self._json(self._req(path))

    @staticmethod
    def _json(b: bytes) -> dict:
        try:
            return json.loads(b)
        except ValueError:
            raise Lost("控制板的回答不完整（Wi-Fi 信号弱？）") from None

    def post(self, path: str, d: Optional[dict] = None) -> dict:
        return self._json(self._req(path, d or {}))

    def frame(self) -> np.ndarray:
        err = "相机图片损坏（Wi-Fi 信号弱？）"
        for _ in range(3):                                   # cut short by weak Wi-Fi: take another
            try:
                b = self._req("/frame.jpg")
            except DeviceError as e:
                err = str(e)
                continue
            if b[-2:] == b"\xff\xd9" or b.rstrip(b"\0")[-2:] == b"\xff\xd9":    # whole JPEG
                img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
        raise DeviceError(err)

    def sleep(self, s: float) -> None:
        time.sleep(s)

    def now(self) -> float:
        return time.monotonic()


@dataclass
class Setup:
    """What the calibration found; kept in out/lite/state.json."""
    cal: K.Cal = field(default_factory=K.Cal)
    eye: Optional[Eye] = None
    phone: Optional[PhoneProfile] = None
    touch: List[List[float]] = field(default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # wanted -> commanded
    head: List[float] = field(default_factory=lambda: [0.0, 0.0])         # tag seen here when commanded to (0, 0)

    def save(self, path: str = STATE) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = {"cal": self.cal.dict(), "eye": self.eye.dict() if self.eye else None,
             "phone": self.phone.__dict__ if self.phone else None, "touch": self.touch, "head": self.head}
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        os.replace(path + ".tmp", path)

    @classmethod
    def load(cls, path: str = STATE) -> "Setup":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        s = cls(K.Cal(**d["cal"]), touch=d["touch"], head=d["head"])
        if d["eye"]:
            s.eye = Eye(**d["eye"])
        if d["phone"]:
            s.phone = PhoneProfile(**d["phone"])
        return s

    def command(self, xy) -> np.ndarray:
        """Where to send the arm so that the pen lands on xy."""
        return np.array(self.touch) @ np.array([xy[0], xy[1], 1.0])


class LiteHands:
    """Pen, camera and charger switch, with the methods the Agent calls.  (u, v) are mm from the middle of the
    reference phone's screen, v up (model/params.PHONE, vision.tracking.native_px_to_mm): they are read as fractions
    of the screen, so they fit any phone."""
    LOOK_TOL = 0.35                    # mm: seen error of the pen head that is worth a correction
    MISS_MM = 1.5                      # still further off after the corrections: do not touch

    def __init__(self, dev, setup: Setup, look: bool = True):
        self.dev, self.s, self.look = dev, setup, look
        self.parked = False
        self._id = random.SystemRandom().randrange(1, 1 << 30)
        self._key: Optional[int] = None    # the board's permission, see resume()
        self.pause_charge = False      # switch the coil off while the pen touches (if charging disturbs the touch screen)

    # ------------------------------------------------------------------ helpers
    PATIENCE_S = 30.0                  # how long an answer may stay away before giving up

    def _run(self, path: str, d: Optional[dict] = None) -> str:
        """Start a movement and wait for its end; returns the problem, if any.

        Wi-Fi loses replies.  Every movement has a number: asking again with the same number never moves twice, and
        a lost look at the status is just repeated.  Raises ContactLost if the board stays silent or restarted."""
        try:
            boot = self._check()["boot"]                    # not on a board that restarts while asking again
        except ContactLost:
            raise
        except DeviceError as e:
            return str(e)
        self._id = self._id % (1 << 30) + 1
        d = dict(d or {}, id=self._id, boot=boot, key=self._key)
        r = self._patient(path, d)
        if "error" in r:
            if r["why"] == HOLDS:                           # somebody is told to cut the power: no further movement
                raise Stopped(r["error"])
            return r["error"]
        self.dev.sleep(r.get("ms", 0) / 1000.0 + 0.05)
        t0 = self.dev.now()
        while True:
            st = self._patient("/status")
            if "error" in st:
                raise ContactLost(self._lost(path, st["error"]))
            if st["key"] != self._key:
                raise Stopped(self._lost(path, WHY[HOLDS if st.get("fault") == HOLDS else "stopped"]))
            if st["boot"] != boot:
                raise ContactLost(self._lost(path, WHY["board restarted"]))
            if not st["busy"]:
                f = st.get("fault") or ""
                if f and st.get("touched"):                 # failed with the pen already down: not to be repeated
                    raise ContactLost(self._lost(path, WHY.get(f, f)))
                return WHY.get(f, f)
            if self.dev.now() - t0 > 5:
                try:
                    self.stop()
                    why = "动作超时，已停止"
                except DeviceError as e:
                    why = f"动作超时，{e}"
                raise Stopped(self._lost(path, why))
            self.dev.sleep(0.05)

    @staticmethod
    def _lost(path: str, why: str) -> str:
        return why + ("；这一下可能已经点到了，请先看一眼屏幕" if path in ("/tap", "/swipe") else "")

    def _patient(self, path: str, d: Optional[dict] = None) -> dict:
        t0, n = self.dev.now(), 0
        while True:
            try:
                return self.dev.get(path) if d is None else self.dev.post(path, d)
            except Lost as e:
                n += 1
                if n >= 40 or self.dev.now() - t0 > self.PATIENCE_S:
                    raise ContactLost(self._lost(path, str(e))) from None
                self.dev.sleep(0.5)
            except DeviceError as e:
                if e.why in ("board restarted", "stopped"):
                    # refused at the first try: certainly not done.  Later: an earlier try may have been
                    raise (Stopped if e.why == "stopped" else ContactLost)(self._lost(path, WHY[e.why]) if n else WHY[e.why]) from None
                return {"error": str(e), "why": e.why}

    def _mm(self, u: float, v: float) -> np.ndarray:
        w, h = P.PHONE.screen
        return self.s.phone.at(min(1.0, max(0.0, u / w + 0.5)), min(1.0, max(0.0, 0.5 - v / h)))

    def _aim(self, xy) -> Tuple[np.ndarray, str, List[float]]:
        """Hover over the target, look where the pen head really is and correct (gear play, flex)."""
        cmd = self.s.command(xy)
        goal, errs = cmd.copy(), []
        for i in range(3 if self.look else 0):
            bad = self._run("/move", {"x": float(cmd[0]), "y": float(cmd[1])})
            if bad:
                return cmd, bad, errs
            seen = self.s.eye.head(self.dev.frame())
            if seen is None:
                if errs and errs[-1] > self.MISS_MM:
                    return cmd, "看不到笔座上的定位码，偏差没法确认", errs
                break                                           # tag not visible: go by the servos alone
            e = goal - (seen - np.array(self.s.head))
            errs.append(float(np.hypot(*e)))
            if errs[-1] < self.LOOK_TOL or (i == 2 and errs[-1] <= self.MISS_MM):
                break
            if errs[-1] > 8 or i == 2:
                return cmd, f"笔的位置差了 {errs[-1]:.0f} mm：手臂被碰过或标定失效，请重新标定", errs
            cmd = cmd + e
        return cmd, "", errs

    def _press(self, path: str, d: dict) -> str:
        """A movement that touches the glass, with the coil off meanwhile if asked for."""
        off = False
        try:
            if self.pause_charge and self._patient("/status").get("charging"):
                off = True
                self._patient("/charge", {"pause": True, "key": self._key})
                self.dev.sleep(0.3)
        except ContactLost:
            raise
        except DeviceError as e:
            return str(e)                                       # nothing touched; a pause ends by itself
        try:
            return self._run(path, d)
        finally:
            if off:
                try:
                    self.dev.post("/charge", {"pause": False})
                except DeviceError:
                    pass                                        # the board ends the pause itself after 15 s

    def _touch(self, xy, ms: int) -> TapReport:
        self.parked = False
        rep = TapReport((float(xy[0]), float(xy[1])))
        try:
            cmd, bad, rep.hover_error_mm = self._aim(xy)
        except ContactLost:
            raise
        except DeviceError as e:
            cmd, bad = np.asarray(xy), str(e)
        bad = bad or self._press("/tap", {"x": float(cmd[0]), "y": float(cmd[1]), "ms": ms})
        rep.ok, rep.note = not bad, bad
        return rep

    # ------------------------------------------------------------------ what the Agent uses
    def tap_native(self, x: float, y: float) -> TapReport:
        return self._touch(self.s.phone.at(x / NX, y / NY), 60)

    def tap(self, u: float, v: float) -> TapReport:
        return self._touch(self._mm(u, v), 60)

    def long_press(self, u: float, v: float) -> TapReport:
        return self._touch(self._mm(u, v), 800)

    def swipe(self, u0: float, v0: float, u1: float, v1: float, T: Optional[float] = None) -> TapReport:
        """T given (the home gesture): the pen leaves the glass while moving.  Otherwise it stops first."""
        if T is not None and self.s.phone.nav == "buttons":
            return self._touch(self.s.phone.at(0.5, 0.975), 60)
        self.parked = False
        a, b = self._mm(u0, v0), self._mm(u1, v1)
        a2, b2 = self.s.command(a), self.s.command(b)
        bad = ""
        if T is None:                                            # a slider must be caught: look first
            try:
                c, bad, _ = self._aim(a)
                a2, b2 = c, b2 + c - a2
            except ContactLost:
                raise
            except DeviceError as e:
                bad = str(e)
        bad = bad or self._press("/swipe", {"x": float(a2[0]), "y": float(a2[1]), "x2": float(b2[0]), "y2": float(b2[1]),
                                   "ms": int(1000 * (T or 0.6)), "flick": T is not None})
        return TapReport((float(a[0]), float(a[1])), ok=not bad, note=bad)

    def resume(self) -> None:
        """A person starts something new: get the board's permission.  It ends a `stop` and every older program."""
        st = self._patient("/status")
        if "error" not in st and "stops" not in st:
            raise DeviceError("控制板固件太旧，请重新烧录")
        r = self._patient("/resume", {"stops": st["stops"], "boot": st["boot"]}) if "error" not in st else st
        if "error" in r:
            raise DeviceError(r["error"])
        self._key, self.parked = r["key"], False

    def _check(self) -> dict:
        """The board's status; raises Stopped if this program may not go on."""
        if self._key is None:
            self.resume()                                       # the first thing a newly started program does
        st = self._patient("/status")
        if "error" in st:
            raise DeviceError(st["error"])
        if st["key"] != self._key:
            raise Stopped(WHY["stopped"])
        return st

    def stop(self) -> None:
        """From another thread (the panel's button): let go of the arm now."""
        r = self._patient("/stop", {})
        if "error" in r:
            raise DeviceError("没有停住！" + r["error"])

    def park(self) -> None:
        if self.parked:
            self._check()
        else:
            bad = self._run("/park")
            if bad:
                raise DeviceError(f"手臂回不到停靠位：{bad}")
            self.parked = True

    def update_phone(self) -> bool:
        return True

    def _charge(self, on: bool) -> TapReport:
        rep = TapReport((0.0, 0.0))
        try:
            if on and self._check().get("charging"):
                # the habit asks again although the coil is on: the phone does not show that it charges.  Reported
                # as failed, so the habit waits some minutes instead of asking at every step
                rep.ok, rep.note = False, "线圈本来就开着；手机没显示充电的话，检查线圈对位，或手机不支持无线充电"
                return rep
            r = self._patient("/charge", {"on": on, "key": self._key})
            if "error" in r:
                raise DeviceError(r["error"])
            rep.ok = bool(r["charging"]) == on
            rep.note = "" if rep.ok else f"充电没有打开：{WHY.get(r['charge_state'], r['charge_state'])}"
        except Stopped:
            raise
        except DeviceError as e:
            rep.ok, rep.note = False, str(e)
        return rep

    def keep_charging(self) -> bool:
        """Charging may go on: renew the board's time limit.  False if the coil is off."""
        on = bool(self._check().get("charging"))
        return on and bool(self._patient("/charge", {"on": True, "key": self._key}).get("charging"))

    def plug_charger(self) -> TapReport:
        return self._charge(True)

    def unplug_charger(self) -> TapReport:
        return self._charge(False)

    def see(self) -> Optional[np.ndarray]:
        """The phone's screen, straightened, RGB."""
        w, h = self.s.phone.size
        sx = 720
        try:
            img = self.dev.frame()
        except DeviceError:
            return None
        return self.s.eye.warp(img, self.s.phone.screen, self.s.phone.z, sx, int(round(sx * h / w)))[:, :, ::-1].copy()


def awake(img: np.ndarray) -> bool:
    """Is anything shown?  A lamp's reflection or a clock on a dark screen is bright in a few places only."""
    g = img.max(axis=2)
    h, w = g.shape
    lit = sum(np.percentile(g[h * i // 8:h * (i + 1) // 8, w * j // 3:w * (j + 1) // 3], 99) > 60 for i in range(8) for j in range(3))
    return lit >= 7


class LiteWorld:
    """hands + see, as the panel and api.PhoneRobot want them."""
    icon_reader = False                 # any phone: the LLM reads the battery

    def __init__(self, dev, setup: Setup, habit=None):
        self.dev, self.hands, self.habit = dev, LiteHands(dev, setup), habit
        self.see = self.hands.see
        self._no_bolt = 0              # looks in a row with the coil on and no bolt on the screen
        self._rest_h = 1.0             # hours of rest after the next failure
        self._rest_until = -1e18       # the coil did not help: leave it off until then

    def glance(self, brain) -> Tuple[Optional[float], Optional[bool]]:
        """Battery level (0..1) and charging as the LLM reads them.  Only when it can read none and the picture is dark
        too, the screen is woken: a tap near the upper edge, where nothing is pressed should it be on after all."""
        from ..brain.agent import NX as nx, NY as ny
        for wake in (True, False):
            self.hands.park()
            img = self.see()
            if img is None:
                return None, None
            a = brain.decide("只读状态栏：报告电量百分比（battery）和是否正在充电（charging）。动作一律回复 wait，不要点任何东西。", img, [])
            if a.battery is not None or awake(img) or not wake:
                break
            self.hands.tap_native(nx * 0.1, ny * 0.018)            # beside a notch; works on phones with "tap to wake" switched on
        return None if a.battery is None or not 0 <= a.battery <= 100 else a.battery / 100.0, a.charging

    def charge_by_habit(self, brain, t: Optional[float] = None, hour: Optional[float] = None, day: int = 0,
                        bedtime: bool = False) -> str:
        """One look at the battery between tasks; the habit (brain/habits.py) decides, the coil is switched."""
        level, charging = self.glance(brain)
        if level is None or charging is None:
            return "看不清电量，这次不动"
        t = time.time() if t is None else t
        if t < self._rest_until:
            return f"电量 {level:.0%}：上次无线充没有反应，过一阵再试"
        coil = bool(self.dev.get("/status").get("charging"))
        self._no_bolt = self._no_bolt + 1 if coil and not charging else 0
        if charging:
            self._rest_h = 1.0
        if self._no_bolt >= 2:                                 # do not heat a phone that takes no charge
            rest = self._rest_h
            self._no_bolt, self._rest_until, self._rest_h = 0, t + 3600.0 * rest, min(8.0, 2 * rest)
            self.hands.unplug_charger()
            self.habit.on_failed("plug", t)
            return f"电量 {level:.0%}：线圈开着但手机没在充电，已关闭，{rest:.0f} 小时后再试（检查线圈对位，或手机不支持无线充电）"
        what = self.habit.decide(t, level, charging, hour=hour, day=day, bedtime=bedtime)
        if what is None:
            if charging:
                self.hands.keep_charging()
            return f"电量 {level:.0%}{'，充电中' if charging else ''}：不动"
        rep = self.hands.plug_charger() if what == "plug" else self.hands.unplug_charger()
        if not rep.ok:
            self.habit.on_failed(what, t)
        return f"电量 {level:.0%}：{'开始' if what == 'plug' else '停止'}充电（{self.habit.log[-1]}）" + ("" if rep.ok else f" 失败：{rep.note}")


# ---------------------------------------------------------------------- set-up
ARM_POSES = [(x, y) for y in (24, 62, 100, 138, 166) for x in (-38, 0, 38)]
# the browser's own bars take up to about 1/5 of the screen at the top or bottom: stay between them
TOUCH_PTS = [(x, y) for y in (.26, .5, .74) for x in (.12, .5, .88)]
CHECK_PTS = [(.3, .3), (.7, .3), (.3, .7), (.7, .7)]


def _ask(h: LiteHands, path: str, d: Optional[dict] = None) -> dict:
    r = h._patient(path, d)
    if "error" in r:
        raise RuntimeError(r["error"])
    return r


def _go(h: LiteHands, x: float, y: float) -> None:
    bad = h._run("/move", {"x": float(x), "y": float(y)})
    if bad:
        raise RuntimeError(f"标定中断：{bad}")


def find_directions(dev, s: Setup, h: "LiteHands", say) -> None:
    """Which way each servo turns, seen by the camera: small moves from the middle pose."""
    st = _ask(h, "/status")
    if max(abs(st["p1"] - s.cal.z1), abs(st["p2"] - s.cal.z2)) > 250:
        h.stop()
        raise RuntimeError("手臂已松开：请用手摆回中间姿势，再运行一次 setup")
    eye = Eye.fit(dev.frame())
    for j in (0, 1):
        st = _ask(h, "/status")
        q = np.array(K.from_steps(st["p1"], st["p2"], s.cal))
        a = eye.head(dev.frame())
        q2 = q + np.eye(2)[j] * 8.0
        _go(h, *K.fk(*q2, s.cal))
        b = eye.head(dev.frame())
        if a is None or b is None:
            raise RuntimeError("看不到笔座上的定位码：检查标签是否贴好、手臂是否在中间姿势")
        want = np.array(K.fk(*q2, s.cal)) - np.array(K.fk(*q, s.cal))
        got = b - a
        if np.hypot(*got) < 0.4 * np.hypot(*want):
            raise RuntimeError(f"{'肘' if j else '肩'}部舵机几乎没动：检查编号、供电和舵盘螺丝")
        _go(h, *K.fk(*q, s.cal))
        if got @ want < 0:
            if j == 0:
                s.cal.s1 *= -1
            else:
                s.cal.s2 *= -1
            _ask(h, "/config", dict(s.cal.dict(), key=h._key))
            say(f"{'肘' if j else '肩'}部舵机转向相反，已自动改正")


def calibrate_arm(dev, say: Callable[[str], None] = print) -> Setup:
    """Board, camera and arm (no phone needed): once after assembly, or whenever something was moved.

    The arm shows its head tag to the camera in 15 places.  Its link lengths are known, so the fit gives the servo
    zeros and the shoulder's place, and at the same time the camera's centre (which way things at a height shift)."""
    s = Setup()
    h = LiteHands(dev, s, look=False)
    st = _ask(h, "/status")
    if not st.get("servos") or not st.get("camera"):
        raise RuntimeError("舵机或相机没有应答：先检查接线")
    h.resume()
    _ask(h, "/config", dict(s.cal.dict(), key=h._key))
    find_directions(dev, s, h, say)
    h.park()
    s.eye = Eye.fit(dev.frame())
    say(f"底板定位码：误差 {s.eye.residual_mm:.2f} mm")
    for rnd in range(2):
        obs = []
        for x, y in ARM_POSES:
            _go(h, x, y)
            p = s.eye
            tag = p.head(dev.frame())
            if tag is None:
                continue
            st = _ask(h, "/status")
            c = np.array(p.cam[:2])
            obs.append((*K.from_steps(st["p1"], st["p2"], s.cal), *(c + (tag - c) * p.cam[2] / (p.cam[2] - L.HEAD_Z))))
        if len(obs) < 9:
            raise RuntimeError(f"只有 {len(obs)}/15 个位置看到了笔座上的定位码：检查标签是否贴好、相机是否对正")
        o = np.array(obs)

        def model(v):
            dq1, dq2, sx, sy, cx, cy, cz = v
            a, b = np.radians(o[:, 0] + dq1), np.radians(o[:, 0] + dq1 + o[:, 1] + dq2)
            t = np.c_[sx + L.L1 * np.cos(a) + L.L2 * np.cos(b), sy + L.L1 * np.sin(a) + L.L2 * np.sin(b)]
            m = cz / (cz - L.HEAD_Z)
            return np.array([cx, cy]) + (t - np.array([cx, cy])) * m
        nominal = np.array([0, 0, L.SX, L.SY, *L.CAM])
        sd = np.array([4, 4, .4, .4, 6, 6, 5])                       # how far each may plausibly be off
        r = least_squares(lambda v: np.r_[((model(v) - o[:, 2:]) / 0.35).ravel(), (v - nominal) / sd], nominal, loss="soft_l1")
        v = r.x
        k = L.STEPS / 360.0
        s.cal = K.Cal(s.cal.s1, s.cal.s2, s.cal.z1 - s.cal.s1 * v[0] * k, s.cal.z2 - s.cal.s2 * v[1] * k, float(v[2]), float(v[3]))
        s.eye.cam = tuple(float(q) for q in v[4:7])
        rms = float(np.sqrt(((model(v) - o[:, 2:]) ** 2).sum(1).mean()))
        say(f"手臂标定第 {rnd + 1} 轮：{len(o)} 个位置，残差 {rms:.2f} mm；舵机零位修正 {v[0]:+.1f}° / {v[1]:+.1f}°，相机高 {v[6]:.0f} mm")
        if rms > 2.5 or abs(v[0]) > 25 or abs(v[1]) > 25:
            raise RuntimeError("手臂标定结果不可信：检查舵盘安装角度、螺丝松动和定位码")
        _ask(h, "/config", dict(s.cal.dict(), key=h._key))
    h.park()
    return s


def add_phone(dev, s: Setup, name: str, thickness: float, corners=None, say: Callable[[str], None] = print,
              nav: str = "gesture") -> dict:
    """A new phone (or the same one put back): it shows the white set-up page http://phonehand.local/touch.
    Finds the screen, then touches it in 9 places and corrects the arm by where the dots appear."""
    h = LiteHands(dev, s, look=True)
    h.resume()
    h.park()
    img = dev.frame()
    s.eye = Eye.fit(img, cam=s.eye.cam)
    s.phone = PhoneProfile(name, float(thickness), nav=nav)
    s.phone.screen = corners or find_screen(img, s.eye, s.phone.z)
    w, ln = s.phone.size
    over = check_screen(img, s.eye, s.phone)
    if abs(over) > 2.5:
        why = ("多半是浅色边框：在屏幕上下贴黑色胶带" if over > 0 else
               "多半是手机的状态栏或导航栏是黑的：关掉深色模式，或换个浏览器打开设置页")
        msg = f"找到的屏幕高 {ln:.0f} mm，手机自己报告应为 {ln - over:.0f} mm，{why}"
        if corners is None:
            c = ",".join(f"{v:.1f}" for p in s.phone.screen for v in p)
            raise RuntimeError(f"{msg}。用尺子量过、确实是 {ln:.0f} mm 的话，重新运行并加上 --corners={c}")
        say("注意：" + msg)
    say(f"屏幕 {w:.1f} × {ln:.1f} mm")
    for p in s.phone.problems():
        say("注意：" + p)
    say(f"把充电线圈滑到离底部挡边 {min(max(float(s.phone.at(.5, .5)[1]), L.COIL_Y[0]), L.COIL_Y[1]):.0f} mm 处")
    s.touch = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    s.head = [0.0, 0.0]
    before = img

    def poke(f):
        nonlocal before
        want = s.phone.at(*f)
        rep = h._touch(want, 60)
        if not rep.ok:
            raise RuntimeError(f"点击失败：{rep.note}")
        h.park()
        after = dev.frame()
        m = find_mark(before, after, s.eye, s.phone, want)
        before = after
        return want, m
    got = [(w_, m) for w_, m in map(poke, TOUCH_PTS) if m is not None]
    if len(got) < 6:
        raise RuntimeError(f"9 次点击只认出 {len(got)} 个黑点：手机上要开着设置页；笔没反应时检查笔的接地线")
    want, seen = np.array([g[0] for g in got]), np.array([g[1] for g in got])
    # wanted -> commanded: small turn / scale only, held near the identity when the points say little
    A = np.c_[seen, np.ones(len(seen))]
    reg = np.diag([15.0, 15.0, 0.02])                                   # mm: about +-0.5 % of slope is free
    D = np.linalg.solve(A.T @ A + reg.T @ reg, A.T @ (want - seen))
    s.touch = [[1 + D[0, 0], D[1, 0], D[2, 0]], [D[0, 1], 1 + D[1, 1], D[2, 1]]]
    errs = []
    for f in CHECK_PTS:
        w_, m = poke(f)
        errs.append(float("nan") if m is None else float(math.hypot(*(m - w_))))
    ok = [e for e in errs if e == e]
    res = {"screen_mm": [round(w, 1), round(ln, 1)], "first_error_mm": round(float(np.hypot(*(seen - want).T).mean()), 2),
           "check_mm": [round(e, 2) for e in errs], "missed": len(errs) - len(ok), "problems": s.phone.problems()}
    say(f"点击校正：修正前平均差 {res['first_error_mm']} mm，修正后抽查 4 点 {res['check_mm']} mm")
    if not ok or max(ok) > 3.0:
        raise RuntimeError("校正后误差仍超过 3 mm：检查笔座、舵盘螺丝有没有松动")
    return res
