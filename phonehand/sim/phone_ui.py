"""A small virtual smartphone for closed-loop simulation.

Screens: home (app grid), Calculator, Messages (contact list -> chat with on-screen keyboard),
Settings (scrolling list with toggles).  Input is raw touch events in native pixels
(down / move / up with timestamps) and the phone recognises taps, long presses, scrolls and the
bottom-edge 'home' swipe itself, like a real touchscreen.  render() returns an RGB image.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..model import params as P

NX, NY = P.PHONE.px
TAP_SLOP = 30            # px (~1.6 mm)
LONG_PRESS_S = 0.5      # a touch held this long without moving is a long press, not a tap (Android ~0.4-0.5 s)
FLING_PX_S = 650.0      # release speed (~40 mm/s) below which a gesture has come to rest before lifting


def _font(size: int):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class Element:
    label: str
    box: Tuple[int, int, int, int]          # x0, y0, x1, y1 native px
    action: Optional[Callable[[], None]] = None
    kind: str = "button"

    def contains(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 <= x <= x1 and y0 <= y <= y1


@dataclass
class Battery:
    """Li-ion pack of a 6.1-inch phone with a CC-CV charger.

    Screen-on use draws 1.2-2.5 W depending on the app; with the screen off the phone idles at ~0.1 W
    (background sync, standby radio).  While charging, the charger carries the system load and puts up to
    ~15 W into the cell until 70 %; the CV phase then tapers the cell current to zero at 100 % (70 -> 100 %
    takes about an hour, 30 -> 100 % about 1.4 h, as on current phones with a 20 W charger).  `time_scale` lets a simulation of minutes cover hours of battery life
    (1.0 = real time); `idle()` advances the battery through a screen-off period without simulating the arm.
    """
    capacity_wh: float = 12.7                 # 3300 mAh x 3.85 V
    level: float = 0.55                       # state of charge 0..1
    use_w: float = 1.8                        # screen on, an app in use
    idle_w: float = 0.10                      # screen off
    charge_w: float = 15.0
    time_scale: float = 1.0
    plugged: bool = False                     # connector seated (power present)
    charging: bool = False                    # the phone reports charging (after the PD handshake)
    idle_s: float = 0.0                       # battery time spent in idle() periods (s)
    _plug_t: float = 0.0
    _t: float = 0.0
    min_level: float = 1.0                    # lowest state of charge ever reached (tracked on every integration step)

    def percent(self) -> int:
        return int(round(100 * self.level))

    def plug(self, t: float, on: bool) -> None:
        if on and not self.plugged:
            self._plug_t = t
        self.plugged = on
        if not on:
            self.charging = False

    def _integrate(self, dt: float, load_w: float) -> None:
        """dt in battery seconds."""
        while dt > 0:
            h = min(dt, 60.0)
            if self.charging:
                taper = 1.0 if self.level < 0.7 else max(0.0, (1.0 - self.level) / 0.3)
                p = self.charge_w * taper                  # into the cell; the charger also runs the phone
            else:
                p = -load_w
            self.level = float(np.clip(self.level + p * h / 3600.0 / self.capacity_wh, 0.0, 1.0))
            self.min_level = min(self.min_level, self.level)
            if self.charging and self.level >= 0.9995:
                self.level = 1.0
            dt -= h

    def advance(self, t: float) -> None:
        dt = max(0.0, t - self._t) * self.time_scale
        self._t = t
        if self.plugged and not self.charging and t - self._plug_t >= 0.8:
            self.charging = True                      # USB-PD negotiation done
        self._integrate(dt, self.use_w)

    def idle(self, seconds: float) -> None:
        """Screen off for `seconds` of battery time (the phone lies idle; charging continues if plugged)."""
        if self.plugged:
            self.charging = True
        self._integrate(seconds, self.idle_w)
        self.idle_s += seconds

    def clock(self, t: float) -> float:
        """Battery-time clock (s) at simulation time t: scaled active time plus idle periods."""
        return t * self.time_scale + self.idle_s


@dataclass
class Phone:
    screen: str = "home"
    calc_display: str = "0"
    calc_acc: Optional[float] = None
    calc_op: Optional[str] = None
    chat_with: Optional[str] = None
    draft: str = ""
    sent: List[Tuple[str, str]] = field(default_factory=list)
    wifi: bool = True
    bluetooth: bool = False
    dark_mode: bool = False
    scroll: float = 0.0
    log: List[str] = field(default_factory=list)
    _down: Optional[Tuple[float, float, float]] = None
    _last: Optional[Tuple[float, float, float]] = None
    _scroll0: float = 0.0
    battery: Battery = field(default_factory=Battery)
    dialog: Optional[str] = None              # modal system dialog (low battery) blocking the app
    _warned: Tuple[bool, bool] = (False, False)
    toast: Optional[Tuple[str, float]] = None  # (text, until t)
    t: float = 0.0

    # ------------------------------------------------------------------ power
    def idle(self, seconds: float) -> None:
        """The phone is left alone, screen off, for `seconds` of battery time."""
        self.battery.idle(seconds)
        self.tick(self.t)

    def tick(self, t: float) -> None:
        """Advance the phone's own clock: battery, charging state, system dialogs and toasts."""
        b = self.battery
        was = b.charging
        b.advance(t)
        self.t = t
        if b.charging and not was:
            self.toast = (f"Charging - {b.percent()}%", t + 1.5)
            self.log.append(f"charging started {b.percent()}%")
            self.dialog = None if self.dialog and self.dialog.startswith("Battery low") else self.dialog
        if was and not b.charging:
            self.log.append(f"charging stopped {b.percent()}%")
        pc = b.percent()
        w20, w10 = self._warned
        if not b.charging:
            if pc <= 20 and not w20:
                self.dialog, w20 = "Battery low: 20% remaining", True
            if pc <= 10 and not w10:
                self.dialog, w10 = "Battery low: 10% remaining", True
        if pc > 25:
            w20 = w10 = False
        self._warned = (w20, w10)
        if self.toast and t > self.toast[1]:
            self.toast = None

    def set_power(self, on: bool, t: float) -> None:
        """Called by the charger model when the magnetic connector seats / breaks away."""
        if on != self.battery.plugged:
            self.log.append("cable attached" if on else "cable detached")
        self.battery.plug(t, on)

    # ------------------------------------------------------------------ layout
    def elements(self) -> List[Element]:
        e: List[Element] = []
        if self.dialog:
            # system modal: only its button is live (as on Android / iOS)
            return [Element("Close", (NX // 2 - 300, NY // 2 + 60, NX // 2 + 300, NY // 2 + 220), self._close_dialog)]
        if self.screen == "home":
            apps = ["Calculator", "Messages", "Settings", "Notes"]
            for i, a in enumerate(apps):
                col, row = i % 4, i // 4
                x0, y0 = 70 + col * 270, 300 + row * 330
                e.append(Element(a, (x0, y0, x0 + 230, y0 + 230), (lambda a=a: self._open(a)), "app"))
        elif self.screen == "Calculator":
            keys = ["7", "8", "9", "/", "4", "5", "6", "*", "1", "2", "3", "-", "C", "0", "=", "+"]
            for i, k in enumerate(keys):
                col, row = i % 4, i // 4
                x0, y0 = 40 + col * 280, 1050 + row * 300
                e.append(Element(k, (x0, y0, x0 + 260, y0 + 270), (lambda k=k: self._calc(k))))
        elif self.screen == "Messages":
            for i, name in enumerate(["Alice", "Bob", "Carol", "Dave", "Erin"]):
                y0 = 300 + i * 220
                e.append(Element(name, (40, y0, NX - 40, y0 + 200), (lambda n=name: self._chat(n)), "row"))
        elif self.screen == "Chat":
            e.append(Element("Send", (NX - 300, 1480, NX - 40, 1620), self._send))
            rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
            kw, kh = 112, 190
            for r, keys in enumerate(rows):
                x_off = 8 + r * (kw // 2)
                for c, k in enumerate(keys):
                    x0, y0 = x_off + c * (kw + 5), 1700 + r * (kh + 20)
                    e.append(Element(k, (x0, y0, x0 + kw, y0 + kh), (lambda k=k: self._type(k)), "key"))
            e.append(Element("space", (250, 2330, NX - 250, 2330 + kh), (lambda: self._type(" ")), "key"))
            e.append(Element("del", (NX - 230, 2120, NX - 10, 2120 + kh), self._delete, "key"))
        elif self.screen == "Settings":
            items = self._settings_items()
            for i, (name, fn) in enumerate(items):
                y0 = int(300 + i * 200 - self.scroll)
                if 250 <= y0 <= NY - 350:
                    e.append(Element(name, (40, y0, NX - 40, y0 + 180), fn, "row"))
        if self.screen != "home":
            e.append(Element("Back", (30, 120, 260, 240), self._back))
        return e

    def _settings_items(self):
        items = [(f"Wi-Fi: {'on' if self.wifi else 'off'}", lambda: self._toggle("wifi")),
                 (f"Bluetooth: {'on' if self.bluetooth else 'off'}", lambda: self._toggle("bluetooth"))]
        items += [(n, None) for n in ("Display", "Sound", "Notifications", "Battery", "Storage", "Privacy",
                                      "Security", "Accessibility", "Language", "Date & time")]
        items.append((f"Dark mode: {'on' if self.dark_mode else 'off'}", lambda: self._toggle("dark_mode")))
        items.append(("About phone", None))
        return items

    # ------------------------------------------------------------------ actions
    def _open(self, app):
        self.screen = app
        self.scroll = 0.0
        self.log.append(f"open {app}")

    def _back(self):
        self.screen = "Messages" if self.screen == "Chat" else "home"
        self.log.append("back")

    def _calc(self, k):
        if k.isdigit():
            self.calc_display = k if self.calc_display in ("0",) or self.calc_op == "_new" else self.calc_display + k
            if self.calc_op == "_new":
                self.calc_op = None
        elif k == "C":
            self.calc_display, self.calc_acc, self.calc_op = "0", None, None
        elif k == "=":
            if self.calc_acc is not None and self.calc_op in "+-*/":
                b = float(self.calc_display)
                a = self.calc_acc
                r = {"+": a + b, "-": a - b, "*": a * b, "/": (a / b if b else float("nan"))}[self.calc_op]
                self.calc_display = (str(int(r)) if r == int(r) else f"{r:.6g}") if r == r else "Error"
                self.calc_acc, self.calc_op = None, "_new"
        else:
            self.calc_acc = float(self.calc_display)
            self.calc_op = k
            self.calc_display = "0"
        self.log.append(f"calc {k}")

    def _close_dialog(self):
        self.log.append(f"dialog closed: {self.dialog}")
        self.dialog = None

    def _chat(self, name):
        self.screen, self.chat_with, self.draft = "Chat", name, ""

    def _type(self, k):
        self.draft += k
        self.log.append(f"type {k}")

    def _delete(self):
        self.draft = self.draft[:-1]

    def _send(self):
        if self.draft:
            self.sent.append((self.chat_with, self.draft))
            self.log.append(f"send {self.chat_with}: {self.draft}")
            self.draft = ""

    def _toggle(self, attr):
        setattr(self, attr, not getattr(self, attr))
        self.log.append(f"toggle {attr}")

    # ------------------------------------------------------------------ touch input
    def touch(self, kind: str, x: float, y: float, t: float) -> None:
        """Raw touch event in native pixels: kind in {'down', 'move', 'up'}."""
        if kind == "down":
            self._down = (x, y, t)
            self._scroll0 = self.scroll
            self._trail = [(x, y, t)]
        elif kind == "move" and self._down:
            self._trail = (getattr(self, "_trail", []) + [(x, y, t)])[-12:]
            dy = y - self._down[1]
            if self.screen == "Settings" and abs(dy) > TAP_SLOP:
                self.scroll = float(np.clip(self._scroll0 - dy, 0, max(0, len(self._settings_items()) * 200 - 1900)))
        elif kind == "up" and self._down:
            x0, y0, t0 = self._down
            self._down = None
            d = np.hypot(x - x0, y - y0)
            trail = [p for p in getattr(self, "_trail", []) + [(x, y, t)] if p[2] >= t - 0.06]
            vy = (trail[0][1] - trail[-1][1]) / max(trail[-1][2] - trail[0][2], 1e-3) if len(trail) > 1 else 0.0
            if y0 > NY - 120 and y0 - y > 300:
                # gesture navigation: a flick up from the bottom edge goes home; a swipe that comes to rest
                # before the finger lifts opens the app switcher instead
                if vy >= FLING_PX_S:
                    self.screen = "home"
                    self.log.append("home gesture")
                else:
                    self.log.append("app switcher (swipe came to rest)")
                return
            if d <= TAP_SLOP and t - t0 >= LONG_PRESS_S:
                self.log.append(f"long press {x0:.0f},{y0:.0f}")
                return
            if d <= TAP_SLOP:
                for el in self.elements():
                    if el.contains(x0, y0) and el.action:
                        el.action()
                        break
                else:
                    self.log.append(f"tap miss {x0:.0f},{y0:.0f}")
            elif self.screen == "Settings":
                self.scroll = float(np.clip(self._scroll0 - (y - y0), 0, max(0, len(self._settings_items()) * 200 - 1900)))

    # ------------------------------------------------------------------ rendering
    def render(self, scale: float = 0.5) -> np.ndarray:
        W, H = int(NX * scale), int(NY * scale)
        bg = (20, 20, 24) if self.dark_mode else (245, 245, 248)
        fg = (235, 235, 235) if self.dark_mode else (20, 20, 20)
        im = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(im)
        s = lambda v: int(v * scale)
        f_big, f_mid, f_small = _font(s(110)), _font(s(70)), _font(s(52))
        d.text((s(60), s(30)), "9:41", fill=fg, font=f_small)
        self._draw_battery(d, s, fg, f_small)
        title = {"home": "", "Chat": self.chat_with or ""}.get(self.screen, self.screen)
        d.text((s(300), s(130)), title, fill=fg, font=f_mid)
        for el in self.elements():
            x0, y0, x1, y1 = [s(v) for v in el.box]
            if el.kind == "app":
                col = {"Calculator": (255, 149, 0), "Messages": (52, 199, 89), "Settings": (142, 142, 147),
                       "Notes": (255, 204, 0)}[el.label]
                d.rounded_rectangle((x0, y0, x1, y1), radius=s(50), fill=col)
                d.text((x0, y1 + s(15)), el.label, fill=fg, font=f_small)
            elif el.label == "Back":
                d.text((x0, y0), "< Back", fill=(0, 122, 255), font=f_mid)
            else:
                fill = (200, 200, 205) if not self.dark_mode else (60, 60, 66)
                if el.kind == "row":
                    fill = (255, 255, 255) if not self.dark_mode else (40, 40, 44)
                d.rounded_rectangle((x0, y0, x1, y1), radius=s(25), fill=fill)
                f = f_big if self.screen == "Calculator" else (f_small if el.kind == "key" else f_mid)
                d.text((x0 + s(30), y0 + s(30)), el.label, fill=fg, font=f)
        if self.screen == "Calculator":
            d.text((s(60), s(600)), self.calc_display, fill=fg, font=_font(s(200)))
        if self.screen == "Chat":
            y = 300
            for who, msg in self.sent:
                if who == self.chat_with:
                    d.text((s(NX - 700), s(y)), msg, fill=(0, 122, 255), font=f_mid)
                    y += 120
            d.rounded_rectangle((s(40), s(1480), s(NX - 330), s(1620)), radius=s(40), outline=fg, width=2)
            d.text((s(70), s(1510)), self.draft or "Message", fill=fg, font=f_mid)
        d.rounded_rectangle((s(NX / 2 - 200), s(NY - 50), s(NX / 2 + 200), s(NY - 35)), radius=s(8), fill=fg)
        if self.toast:
            d.rounded_rectangle((s(NX / 2 - 380), s(NY - 420), s(NX / 2 + 380), s(NY - 290)), radius=s(60),
                                fill=(60, 60, 64))
            d.text((s(NX / 2 - 320), s(NY - 395)), self.toast[0], fill=(255, 255, 255), font=f_mid)
        if self.dialog:
            d.rectangle((0, 0, W, H), fill=None)
            d.rounded_rectangle((s(80), s(NY / 2 - 260), s(NX - 80), s(NY / 2 + 260)), radius=s(50),
                                fill=(255, 255, 255) if not self.dark_mode else (44, 44, 48), outline=fg, width=2)
            d.text((s(130), s(NY / 2 - 200)), self.dialog, fill=fg, font=f_small)
            d.text((s(130), s(NY / 2 - 90)), "Connect a charger", fill=fg, font=f_small)
            el = self.elements()[0]
            x0, y0, x1, y1 = [s(v) for v in el.box]
            d.rounded_rectangle((x0, y0, x1, y1), radius=s(40), fill=(0, 122, 255))
            d.text((x0 + s(200), y0 + s(40)), "Close", fill=(255, 255, 255), font=f_mid)
        return np.asarray(im)

    def _draw_battery(self, d, s, fg, font) -> None:
        """Status bar battery: outline, fill proportional to the charge (red <= 20 %, green when charging),
        percentage text and a lightning bolt while charging."""
        b = self.battery
        pc = b.percent()
        x0, y0, x1, y1 = NX - 230, 50, NX - 90, 110
        d.rounded_rectangle((s(x0), s(y0), s(x1), s(y1)), radius=s(14), outline=fg, width=max(1, s(6)))
        d.rectangle((s(x1 + 4), s(y0 + 18), s(x1 + 14), s(y1 - 18)), fill=fg)
        col = (52, 199, 89) if b.charging else ((255, 59, 48) if pc <= 20 else fg)
        d.rectangle((s(x0 + 10), s(y0 + 10), s(x0 + 10 + (x1 - x0 - 20) * pc / 100), s(y1 - 10)), fill=col)
        d.text((s(x0 - 150), s(y0 - 8)), f"{pc}%", fill=fg, font=font)
        if b.charging:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            bolt = [(cx + 8, cy - 26), (cx - 14, cy + 4), (cx, cy + 4), (cx - 8, cy + 26), (cx + 14, cy - 4), (cx, cy - 4)]
            d.polygon([(s(x), s(y)) for x, y in bolt], fill=(255, 255, 255))
