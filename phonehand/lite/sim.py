"""Virtual low-cost robot: the ESP32's own planning code (compiled from the firmware), servos with play and lag, a
camera with lens distortion and mounting errors, any phone size, a charger with its guard.  Behind the same
get / post / frame interface as the real board, so set-up, hands and agent run unchanged.

    python -m phonehand.lite.sim                    # one robot, three phones (small, normal, large)
    python -m phonehand.lite.sim --seeds 0 1 2 3    # random robots with random phones
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..brain.agent import Agent, OracleBrain
from ..sim.e2e import TASK_DARK_OFF, TASKS, score_step
from ..sim.phone_ui import NX, NY, Phone
from . import core as FW
from . import kin as K
from . import params as L
from .build import tag_image
from .robot import DeviceError, LiteWorld, Setup, add_phone, calibrate_arm

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "lite")
TICK = 0.02
PEN_RATE = 210.0                     # mm/s: lift servo 0.1 s / 60 deg on a 14 mm lever
SERVO_DPS = 140.0                    # STS3215 (7.4 V type) on 5 V with the torque limit (which may cap the speed too)
SERVO_LAG = 0.045


@dataclass
class PhoneBody:
    """Outer size and screen of a phone model (mm, in its case)."""
    name: str
    w: float
    ln: float
    t: float
    bezel: Tuple[float, float, float] = (3.0, 3.0, 4.0)          # side, top, bottom (case edge included)
    notch: float = 0.0                                           # its share of the screen's width
    bars: Tuple[float, float] = (0.11, 0.05)                     # browser's and system's bars, share of the height
    dark: Tuple[float, float] = (0.0, 0.0)                       # black system bars, share of the height
    frame: int = 28                                              # brightness of the front frame


PHONES = [PhoneBody("小屏", 66.0, 134.0, 8.5), PhoneBody("常见", 75.0, 160.0, 9.5, notch=.41, bars=(.07, .16)),
          PhoneBody("大屏带壳", 88.0, 177.0, 15.0)]


def random_phone(r) -> PhoneBody:
    w = float(r.uniform(66, 88))
    return PhoneBody("随机", w, float(np.clip(w * r.uniform(1.95, 2.2), 132, 178)), float(r.uniform(7.5, 15.5)),
                     (float(r.uniform(2.5, 4)), float(r.uniform(2.5, 4)), float(r.uniform(2.8, 5))),
                     float(r.choice([0, 0, .35, .41, .56])), ((.12, .05), (.07, .18), (.13, .07))[int(r.integers(3))])


@dataclass
class Truth:
    """How this robot differs from the drawings; the software never reads it."""
    cal: K.Cal
    l1: float
    l2: float
    pen: Tuple[float, float]                                     # pen tip against the head tag, link 2 frame
    tag: Tuple[float, float]                                     # head tag glued off centre
    cam: Tuple[float, float, float]
    tilt: Tuple[float, float]                                    # deg
    roll: float
    fpx: float
    k1: float
    pp: Tuple[float, float]
    pxy: Tuple[float, float, float]                              # phone in the cradle: x, y (mm), turn (deg)
    dt: float                                                    # error of the typed-in thickness
    play: float = 0.25                                           # gear play, +- deg

    @classmethod
    def draw(cls, seed: int) -> "Truth":
        r = np.random.default_rng((seed, 77))
        u = lambda a: float(r.uniform(-a, a))                    # noqa: E731
        return cls(K.Cal(-1, 1, 2048 + u(60), 2048 + u(60), L.SX + u(.5), L.SY + u(.5)), L.L1 + u(.25), L.L2 + u(.25),
                   (u(.6), u(.6)), (u(.5), u(.5)), (L.CAM[0] + u(4), L.CAM[1] + u(4), L.CAM[2] + u(5)), (u(1.5), u(1.5)), u(2.0),
                   L.CAM_PX[0] / 2 / L.CAM_TAN * (1 + u(.03)), float(r.uniform(-.09, .02)), (u(15), u(15)),
                   (u(1.5), float(r.uniform(0, .6)), u(.5)), u(.3))


class VirtualDevice:
    def __init__(self, seed: int = 0, body: PhoneBody = PHONES[1], scale: float = 1.0):
        """scale: picture size against the real 2592 x 1944."""
        self.tr = Truth.draw(seed)
        self.rng = np.random.default_rng((seed, 5))
        self.body, self.scale = body, scale
        self.phone = Phone()
        self.phone.battery.level = 0.8
        self.phone.battery.charge_w = 6.0                        # wireless: slower than a cable
        self.mode = "page"                                       # the phone shows: "page" (set-up page) or "ui"
        self.dot: Optional[Tuple[float, float]] = None
        self.cal, self.t, self.fault, self.temp = K.Cal(), 0.0, "", 26.0
        self.guard, self.want, self.charging = FW.Guard(), False, False
        self.has_qi = True
        self.bar_hits = 0
        self.ids, self.boot, self.permit = FW.RecentIds(), 7, FW.Permit()
        self.stuck = False              # the servos do not confirm that they let go
        self.touched = False
        a = (K.Q1_MID + 3.0, K.Q2_MID - 4.0)                     # put about in the middle pose by hand
        self.motor = np.array(K.from_steps(*K.to_steps(*a, self.cal), self.tr.cal))      # true gear angles
        self.out = self.motor.copy()                                                     # link angles after the play
        self.pen_z = L.PEN_UP_Z
        self.down = False
        self.touches: List[tuple] = []
        self.block_at: Optional[float] = None                    # test hook: something stops the arm from this time on
        self._static: Dict[str, np.ndarray] = {}
        self._maps()

    # ------------------------------------------------------------------ arm
    def tip(self, offs=(0.0, 0.0)) -> np.ndarray:
        q1, q2 = self.out
        a, b = math.radians(q1), math.radians(q1 + q2)
        c = self.tr
        ox, oy = c.l2 + offs[0], offs[1]
        return np.array([c.cal.sx + c.l1 * math.cos(a) + ox * math.cos(b) - oy * math.sin(b),
                         c.cal.sy + c.l1 * math.sin(a) + ox * math.sin(b) + oy * math.cos(b)])

    def _phone_T(self) -> np.ndarray:
        """Body frame (origin bottom centre) -> board."""
        x, y, r = self.tr.pxy
        a = math.radians(r)
        return np.array([[math.cos(a), -math.sin(a), x], [math.sin(a), math.cos(a), y], [0, 0, 1]])

    def _screen_rect(self) -> Tuple[float, float, float, float]:
        s, t, b = self.body.bezel
        return -self.body.w / 2 + s, b, self.body.w / 2 - s, self.body.ln - t

    def screen_corners(self) -> np.ndarray:
        x0, y0, x1, y1 = self._screen_rect()
        p = np.array([[x0, y1, 1], [x1, y1, 1], [x1, y0, 1], [x0, y0, 1]])
        return (p @ self._phone_T().T)[:, :2]

    def _to_screen(self, xy) -> Optional[Tuple[float, float]]:
        p = np.linalg.solve(self._phone_T(), [xy[0], xy[1], 1.0])
        x0, y0, x1, y1 = self._screen_rect()
        fx, fy = (p[0] - x0) / (x1 - x0), (y1 - p[1]) / (y1 - y0)
        if abs(fx - .5) < self.body.notch / 2 and fy * (y1 - y0) < 5.0:
            return None                                          # no touch sensor in the notch
        return (fx * NX, fy * NY) if 0 <= fx <= 1 and 0 <= fy <= 1 else None

    def _tick(self, goal: Optional[np.ndarray], pen_down: bool) -> None:
        self.t += TICK
        if goal is not None and not (self.block_at is not None and self.t >= self.block_at):
            d = (goal - self.motor) * (1 - math.exp(-TICK / SERVO_LAG))
            self.motor = self.motor + np.clip(d, -SERVO_DPS * TICK, SERVO_DPS * TICK)
        p = self.tr.play
        self.out = np.clip(self.out, self.motor - p, self.motor + p)
        goal_z = L.PEN_LOW_Z if pen_down else L.PEN_UP_Z
        self.pen_z += float(np.clip(goal_z - self.pen_z, -PEN_RATE * TICK, PEN_RATE * TICK))
        z = L.DECK_Z + self.body.t
        s = self._to_screen(self.tip(self.tr.pen))
        on = self.pen_z <= z and s is not None
        if on and not self.down:
            self._emit("down", *s)
        elif on:
            self._emit("move", *s)
        elif self.down:
            self._emit("up", *(s or self._last))
        self.down = on
        if on:
            self._last = s
        self._power()
        self.phone.tick(self.t)

    def _emit(self, kind: str, x: float, y: float) -> None:
        if kind != "move":
            self.touches.append((kind, x, y, self.t))
        if self.mode == "ui":
            self.phone.touch(kind, x, y, self.t)
        elif kind == "down":
            if self.body.bars[0] < y / NY < 1 - self.body.bars[1]:
                self.dot = (x, y)
            else:
                self.bar_hits += 1                               # the address bar opens, not a dot

    # ------------------------------------------------------------------ charger
    def _power(self) -> None:
        self.temp += ((38.0 if self.charging else 26.0) - self.temp) * TICK / 600.0
        self.charging, self.charge_why = self.guard.step(None, self.temp, self.t * 1000)
        self.phone.set_power(self.charging and self.has_qi, self.t)

    # ------------------------------------------------------------------ the board's HTTP interface
    def _q(self, x: float, y: float) -> np.ndarray:
        q = FW.ik(x, y, self.cal)
        return np.array(K.from_steps(*FW.steps(*q, self.cal), self.tr.cal))      # what these steps really are

    def _plan(self, kind: str, a, b=(0, 0), ms: int = 60) -> dict:
        self.fault = ""
        if not FW.posture_ok(*K.from_steps(*self._pos(), self.cal), self.cal):
            raise DeviceError("arm folded or bent the wrong way (HTTP 409)")
        cur = FW.fk(*K.from_steps(*self._pos(), self.cal), self.cal)
        p = FW.plan(kind, cur, a, b, ms, self.cal)
        if p is None:
            raise DeviceError("target out of reach (HTTP 422)")
        if not FW.plan_smooth(p, *self._pos(), self.cal):
            raise DeviceError("arm folded or bent the wrong way (HTTP 409)")
        lag, self.touched = 0, False
        for x, y, d in p:
            goal = self._q(float(x), float(y))
            self._tick(goal, bool(d))
            self.touched |= bool(d)
            lag = lag + 1 if np.abs(goal - self.motor).max() > 15 else 0
            if lag > 15:
                self.fault = "arm blocked, released"
                if self.stuck:
                    self.permit.stop()
                    self.fault = "servos did not let go"
                break
        for _ in range(8):
            self._tick(None if self.fault else goal, False)
        return {"ok": True, "ms": 0}

    def _pos(self) -> Tuple[int, int]:
        return tuple(int(round(v)) for v in K.to_steps(*self.motor, self.tr.cal))

    def get(self, path: str) -> dict:
        p = self._pos()
        return {"ok": True, "busy": False, "servos": True, "camera": True, "p1": p[0], "p2": p[1], "fault": self.fault,
                "charging": self.charging, "temp_c": self.temp, "touched": self.touched, "boot": self.boot,
                "key": self.permit.key, "stops": self.permit.stops}

    def post(self, path: str, d: Optional[dict] = None) -> dict:
        d = d or {}
        if path in ("/park", "/move", "/tap", "/swipe"):
            if d.get("boot", self.boot) != self.boot:
                e = DeviceError("board restarted (HTTP 409)")
                e.why = "board restarted"
                raise e
            if not self.permit.ok(d.get("key", 0)):
                raise self._refuse()
            if self.ids.seen(d.get("id", 0)):                            # asked again: done already
                return {"ok": True, "ms": 0}
            r = self._move(path, d)
            self.ids.add(d.get("id", 0))
            return r
        if path == "/config":
            if "key" in d and not self.permit.ok(d["key"]):
                raise self._refuse()
            self.cal = K.Cal(**{k: d.get(k, v) for k, v in self.cal.dict().items()})
        elif path == "/charge" and "key" in d and d.get("on") is not False and not self.permit.ok(d["key"]):
            raise self._refuse()
        elif path == "/charge" and "pause" in d:
            self.charging, self.charge_why = self.guard.pause(d["pause"], self.temp, self.t * 1000)
            self.phone.set_power(self.charging and self.has_qi, self.t)
        elif path == "/charge":
            self.charging, self.charge_why = self.guard.step(bool(d["on"]), self.temp, self.t * 1000, d.get("minutes", L.LEASE_MIN))
            self.phone.set_power(self.charging and self.has_qi, self.t)
            return {"ok": self.charging == d["on"], "charging": self.charging, "charge_state": self.charge_why}
        elif path == "/stop":
            self.permit.stop()
            self.fault = "stopped"
            self.charging, self.charge_why = self.guard.step(False, self.temp, self.t * 1000)
            if self.stuck:
                e = DeviceError("servos did not let go (HTTP 503)")
                e.why = "servos did not let go"
                raise e
        elif path == "/resume":
            if d["boot"] != self.boot or not self.permit.grant(random.SystemRandom().randrange(1, 1 << 32), d["stops"]):
                raise self._refuse()
            self.fault = ""
            return {"ok": True, "key": self.permit.key}
        else:
            raise DeviceError("not found (HTTP 404)")
        return {"ok": True}

    def power_cut(self) -> None:
        self.boot, self.ids, self.permit, self.guard = self.boot + 1, FW.RecentIds(), FW.Permit(), FW.Guard()

    @staticmethod
    def _refuse() -> DeviceError:
        e = DeviceError("stopped (HTTP 409)")
        e.why = "stopped"
        return e

    def _move(self, path: str, d: dict) -> dict:
        if path == "/park":
            return self._plan("move", L.PARK)
        if path == "/move":
            return self._plan("move", (d["x"], d["y"]))
        if path == "/tap":
            return self._plan("tap", (d["x"], d["y"]), ms=d.get("ms", 60))
        return self._plan("flick" if d.get("flick") else "swipe", (d["x"], d["y"]), (d["x2"], d["y2"]), d.get("ms", 300))

    def sleep(self, s: float) -> None:
        pass

    def now(self) -> float:
        return self.t

    # ------------------------------------------------------------------ camera
    def _maps(self) -> None:
        """For every picture point, the direction it looks in (once per robot)."""
        c = self.tr
        w, h = int(L.CAM_PX[0] * self.scale), int(L.CAM_PX[1] * self.scale)
        gx, gy = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        x, y = gx - w / 2 - c.pp[0] * self.scale, gy - h / 2 - c.pp[1] * self.scale
        r2 = (x * x + y * y) / ((w / 2) ** 2 + (h / 2) ** 2)
        f = c.fpx * self.scale
        x, y = x * (1 + c.k1 * r2) / f, y * (1 + c.k1 * r2) / f
        # looking straight down with the picture's long side along the phone (+y): right = +y, down = +x
        ax, ay, az = (math.radians(v) for v in (c.tilt[0], c.tilt[1], c.roll))
        Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        d = [R[i, 0] * y + R[i, 1] * x - R[i, 2] for i in range(3)]
        self._dx, self._dy = (d[0] / -d[2]).astype(np.float32), (d[1] / -d[2]).astype(np.float32)
        self._wh = (w, h)

    def _plane(self, z: float) -> Tuple[np.ndarray, np.ndarray]:
        k = self.tr.cam[2] - z
        return self.tr.cam[0] + self._dx * k, self.tr.cam[1] + self._dy * k

    def _lay(self, img: np.ndarray, tex: np.ndarray, M: np.ndarray, z: float, blend: bool = True) -> None:
        """Paste a texture lying at height z; M: board mm -> texture px (3 x 3, affine)."""
        # only the part of the picture that can show it
        th, tw = tex.shape[:2]
        c = np.linalg.solve(M, np.array([[0, tw, tw, 0], [0, 0, th, th], [1, 1, 1, 1.0]]))[:2].T
        k = self.tr.cam[2] - z
        w, h = self._wh
        f = self.tr.fpx * self.scale
        a = (c - np.array(self.tr.cam[:2])) / k * f
        pad = 0.11 * f
        x0, x1 = int(max(0, a[:, 1].min() + w / 2 - pad)), int(min(w, a[:, 1].max() + w / 2 + pad))
        y0, y1 = int(max(0, a[:, 0].min() + h / 2 - pad)), int(min(h, a[:, 0].max() + h / 2 + pad))
        if x1 <= x0 or y1 <= y0:
            return
        X = self.tr.cam[0] + self._dx[y0:y1, x0:x1] * k
        Y = self.tr.cam[1] + self._dy[y0:y1, x0:x1] * k
        u = (M[0, 0] * X + M[0, 1] * Y + M[0, 2] - .5).astype(np.float32)
        v = (M[1, 0] * X + M[1, 1] * Y + M[1, 2] - .5).astype(np.float32)
        s = cv2.remap(tex, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = (u >= -.5) & (v >= -.5) & (u <= tw - .5) & (v <= th - .5)
        if tex.shape[2] == 4:
            m &= s[..., 3] > 127
        img[y0:y1, x0:x1][m] = s[..., :3][m]

    @staticmethod
    def _tex_M(corner_tl, ux, uy, k: float) -> np.ndarray:
        """Texture with its top-left at corner_tl (mm), columns along ux, rows along uy (unit vectors), k px/mm."""
        A = np.array([[ux[0] * k, ux[1] * k], [uy[0] * k, uy[1] * k]])
        return np.array([[*A[0], -A[0] @ corner_tl], [*A[1], -A[1] @ corner_tl], [0, 0, 1.0]])

    def _background(self) -> np.ndarray:
        if "bg" not in self._static:
            k = 10.0
            x0, y0, w, h = L.PAGE
            page = np.full((int(h * k), int(w * k), 3), 205, np.uint8)
            for i, (x, y) in L.TAGS.items():
                n = int(L.TAG_MM * k)
                c, r = int((x - L.TAG_MM / 2 - x0) * k), int((y0 + h - y - L.TAG_MM / 2) * k)
                page[r:r + n, c:c + n] = np.where(tag_image(i, n) > 127, 205, 25)[..., None]
            img = np.full((self._wh[1], self._wh[0], 3), (66, 88, 110), np.uint8)
            self._lay(img, page, self._tex_M(np.array([x0, y0 + h]), (1, 0), (0, -1), k), 0.0)
            T = self._phone_T()
            ux, uy = T[:2, 0], -T[:2, 1]
            b = self.body
            deck = np.full((200, 200, 3), 120, np.uint8)
            self._lay(img, deck, np.array([[200 / 64, 0, 100], [0, -200 / 189, 200 * 185 / 189], [0, 0, 1.0]]), L.DECK_Z)
            case = np.full((int(b.ln * 4), int(b.w * 4), 3), b.frame, np.uint8)
            self._lay(img, case, self._tex_M(T[:2] @ [-b.w / 2, b.ln, 1], ux, uy, 4.0), L.DECK_Z + b.t)
            self._static["bg"] = img
        return self._static["bg"].copy()

    def frame(self) -> np.ndarray:
        img = self._background()
        T = self._phone_T()
        x0, y0, x1, y1 = self._screen_rect()
        if self.mode == "page":
            tex = np.full((NY // 2, NX // 2, 3), 250, np.uint8)
            top, bot = (int(b * NY / 2) for b in self.body.bars)
            for a, b in ((top // 3, top - 6), (NY // 2 - bot + 6, NY // 2 - bot // 2)):   # address field in the white bars
                tex[a:max(a, b), NX // 20:NX // 2 - NX // 20] = 228
            mid, s = (top + NY // 2 - bot) // 2, int(1.45 * NX / 2 / (x1 - x0))
            q = (y1 - y0) / (x1 - x0)
            low = int(.14 * NX / 2)
            for cx, cy in ((NX // 8, mid), (3 * NX // 8, mid), (int(NX / 2 * (.3 + .4 * (q - 1.3) / 1.3)), mid + low)):
                tex[cy - s:cy + s, cx - s:cx + s] = 0
            tex[:int(self.body.dark[0] * NY / 2)] = 0
            tex[NY // 2 - int(self.body.dark[1] * NY / 2):] = 0
            if self.dot is not None:
                k = NX / 2 / (x1 - x0)
                cv2.circle(tex, (int(self.dot[0] / 2), int(self.dot[1] / 2)), int(1.6 * k), (0, 0, 0), -1, cv2.LINE_AA)
        else:
            tex = self.phone.render(0.5)[:, :, ::-1]
        th, tw = tex.shape[:2]
        if self.body.notch:
            tex = tex.copy()
            a = int(tw * (1 - self.body.notch) / 2)
            tex[:int(5.0 * th / (y1 - y0)), a:tw - a] = 0
        ux, uy = T[:2, 0], -T[:2, 1]
        A = np.array([[ux[0] * tw / (x1 - x0), ux[1] * tw / (x1 - x0)], [uy[0] * th / (y1 - y0), uy[1] * th / (y1 - y0)]])
        tl = T[:2] @ [x0, y1, 1]
        r = int(0.09 * tw)                                              # rounded corners
        al = np.zeros((th, tw), np.uint8)
        cv2.rectangle(al, (r, 0), (tw - r, th), 255, -1)
        cv2.rectangle(al, (0, r), (tw, th - r), 255, -1)
        for cx, cy in ((r, r), (tw - r, r), (r, th - r), (tw - r, th - r)):
            cv2.circle(al, (cx, cy), r, 255, -1)
        self._lay(img, np.dstack([tex, al]), np.array([[*A[0], -A[0] @ tl], [*A[1], -A[1] @ tl], [0, 0, 1.0]]), L.DECK_Z + self.body.t)
        self._arm(img)
        img = cv2.GaussianBlur(img, (0, 0), 0.8 * max(self.scale, .5))
        n = self.rng.normal(0, 3.0, (img.shape[0] // 2, img.shape[1] // 2, 1)).astype(np.float32)
        n = cv2.resize(n, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)[..., None]
        img = np.clip(img + n, 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_COLOR)

    def _arm(self, img: np.ndarray) -> None:
        """Link silhouettes at their heights and the head tag."""
        c = self.tr
        a = math.radians(self.out[0])
        b = a + math.radians(self.out[1])
        sh = np.array([c.cal.sx, c.cal.sy])
        el = sh + c.l1 * np.array([math.cos(a), math.sin(a)])

        def bar(org, ang, x0, x1, hw, z, col):
            ux, uy = np.array([math.cos(ang), math.sin(ang)]), np.array([math.sin(ang), -math.cos(ang)])
            tex = np.full((int(2 * hw * 2), int((x1 - x0) * 2), 3), col, np.uint8)
            self._lay(img, tex, self._tex_M(org + ux * x0 - uy * hw, ux, uy, 2.0), z)
        bar(el, b, -14, c.l2 + 8, 11, L.Z_LINK2[1], 215)
        bar(sh, a, -17, c.l1, 11, L.Z_LINK1[1], 225)
        bar(sh, a, c.l1 - 37, c.l1 + 15, 20, 90.0, 60)
        head = self.tip()
        ux, uy = np.array([math.cos(b), math.sin(b)]), np.array([math.sin(b), -math.cos(b)])
        n = 240
        k = 170 / 17.0
        tex = np.full((170, 170, 3), 225, np.uint8)
        m = int(L.HEAD_TAG_MM * k)
        o = (170 - m) // 2
        tex[o:o + m, o:o + m] = np.where(tag_image(L.HEAD_TAG, n)[::2, ::2][:m, :m] > 127, 225, 25)[..., None]
        off = ux * c.tag[0] - uy * c.tag[1]
        self._lay(img, tex, self._tex_M(head + off - ux * 8.5 - uy * 8.5, ux, uy, k), L.HEAD_Z)


# ---------------------------------------------------------------------- end-to-end runs
def run(seed: int = 0, body: Optional[PhoneBody] = None, look: bool = True, scale: float = 0.6, verbose: bool = True,
        tasks=TASKS, setup: Optional[Setup] = None, dev: Optional[VirtualDevice] = None) -> dict:
    """Set a random robot up, add a phone it has never seen, do three tasks, charge."""
    r = np.random.default_rng((seed, 11))
    body = body or random_phone(r)
    say = (lambda s: print("   ", s, flush=True)) if verbose else (lambda s: None)
    if dev is None:
        dev = VirtualDevice(seed, body, scale)
        setup = calibrate_arm(dev, say)
    out = {"seed": seed, "phone_mm": [round(v, 1) for v in (body.w, body.ln, body.t)]}
    out["setup"] = add_phone(dev, setup, body.name, body.t + dev.tr.dt, say=say)
    true = dev.screen_corners()
    out["screen_corner_error_mm"] = round(float(np.linalg.norm(np.array(setup.phone.screen) - true, axis=1).max()), 2)
    dev.mode = "ui"
    w = LiteWorld(dev, setup)
    w.hands.look = look
    x0, y0, x1, y1 = dev._screen_rect()
    kx, ky = (x1 - x0) / NX, (y1 - y0) / NY
    errs, stray, done = [], 0, 0
    for t in tasks:
        ag = Agent(w.hands, OracleBrain(dev.phone, list(t.plan)), w.see)
        for _ in range(25):
            n0 = len(dev.touches)
            a = ag.step(t.text)
            tt = dev.touches[n0:]
            sc = score_step(a, tt)
            stray += sc["stray"]
            if a.action in ("tap", "long_press") and tt:
                errs.append(math.hypot((tt[0][1] - a.x) * kx, (tt[0][2] - a.y) * ky))
            if a.action in ("done", "fail"):
                break
        ok = bool(t.success(dev.phone))
        done += ok
        if verbose:
            print(f"  [{'OK ' if ok else 'BAD'}] {t.text}: {len(ag.log)} steps", flush=True)
            if not ok:
                print("     ", [s.note for s in ag.log if s.note], dev.phone.log[-6:])
        dev.phone.log.clear()
    on = w.hands.plug_charger().ok
    for _ in range(60):                                              # the phone shows the bolt after about a second
        dev._tick(None, False)
    charged = dev.phone.battery.charging
    off = w.hands.unplug_charger().ok
    dev._tick(None, False)
    out.update(tasks_ok=done, tasks=len(tasks), taps=len(errs), stray=stray,
               tap_err_mean_mm=round(float(np.mean(errs)), 2), tap_err_p95_mm=round(float(np.percentile(errs, 95)), 2),
               tap_err_max_mm=round(float(max(errs)), 2),
               charging_ok=bool(on and charged and off and not dev.phone.battery.charging))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="*", help="random robots, each with a random phone")
    ap.add_argument("--no-look", action="store_true", help="tap without the camera correcting the pen first")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.seeds:
        res = [run(s, look=not a.no_look, verbose=False) for s in a.seeds]
    else:
        # one robot, calibrated once; the phones are swapped as a user would
        dev = VirtualDevice(0, PHONES[0], 0.6)
        setup = calibrate_arm(dev)
        res = []
        for b in PHONES:
            print(f"换手机：{b.name} {b.w:.0f}×{b.ln:.0f}×{b.t:.1f} mm")
            dev.body, dev.mode, dev.dot = b, "page", None
            dev.phone = Phone()
            dev.phone.battery.level = 0.8
            dev.phone.t = dev.t
            dev.phone.battery.plug(dev.t, False)
            dev._static.clear()
            res.append(run(0, b, look=not a.no_look, setup=setup, dev=dev))
    for r in res:
        print(json.dumps(r, ensure_ascii=False), flush=True)
    if a.out:
        os.makedirs(OUT, exist_ok=True)
        json.dump(res, open(os.path.join(OUT, a.out), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
