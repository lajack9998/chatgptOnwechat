"""Reading the battery state off the status bar, the way a person glances at it.

The LLM brain reads the status bar itself (it reports "battery" and "charging" in its reply).  This module
is the classical fallback: it measures the fill of the battery icon and looks for the charging colour in
the rectified screen image.  The icon box is a per-phone profile (native pixels); the default matches the
simulated phone.  For a real phone, set the box once from a screenshot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..model import params as P

NX, NY = P.PHONE.px


@dataclass
class BatteryIconProfile:
    box: Tuple[int, int, int, int] = (NX - 230, 50, NX - 90, 110)   # icon outline, native px
    inset: int = 10                                                   # outline + gap to the fill


@dataclass
class BatteryReading:
    level: float          # 0..1 from the icon fill
    charging: bool        # green fill (and bolt)
    low: bool             # red fill


def read_battery(screen_rgb: np.ndarray, prof: BatteryIconProfile = BatteryIconProfile()) -> Optional[BatteryReading]:
    h, w = screen_rgb.shape[:2]
    sx, sy = w / NX, h / NY
    x0, y0, x1, y1 = prof.box
    i = prof.inset
    ya, yb = int((y0 + i + 3) * sy), int((y1 - i - 3) * sy)
    xa, xb = int(np.ceil((x0 + i) * sx)) + 1, int((x1 - i) * sx) - 1
    if yb <= ya or xb <= xa + 4:
        return None
    roi = screen_rgb[ya:yb, xa:xb].astype(float)
    # background inside the icon = the screen background just outside it (left of the icon, under the %)
    bg = np.median(screen_rgb[int((y1 + 25) * sy):int((y1 + 45) * sy), xa:xb].reshape(-1, 3).astype(float), axis=0)
    diff = np.linalg.norm(roi - bg, axis=2)
    col_filled = np.median(diff, axis=0) > 40.0
    # the fill grows from the left: level = right end of the fill (the charging bolt drawn over the fill
    # leaves a gap in the middle, so the rightmost filled column counts if most columns before it are filled)
    n = len(col_filled)
    idx = np.nonzero(col_filled)[0]
    k = 0
    for j in idx[::-1]:
        if col_filled[: j + 1].mean() >= 0.7:
            k = int(j) + 1
            break
    level = k / n
    fill = roi[:, :max(1, k)][:, col_filled[:max(1, k)]].reshape(-1, 3)
    g = np.median(fill, axis=0) if k else bg
    charging = bool(k and g[1] > 150 and g[1] > g[0] + 60 and g[1] > g[2] + 40)
    low = bool(k and g[0] > 180 and g[1] < 120)
    return BatteryReading(float(level), charging, low)


@dataclass
class DialogProfile:
    """Where the phone's system modal (e.g. the low-battery alert) puts its card and its button, native px.
    The default matches the simulated phone; for a real phone, set it once from a screenshot of the alert
    (or let the LLM brain report the dialog, which it does in its reply)."""
    card: Tuple[int, int, int, int] = (80, NY // 2 - 260, NX - 80, NY // 2 + 260)
    button: Tuple[int, int, int, int] = (NX // 2 - 300, NY // 2 + 60, NX // 2 + 300, NY // 2 + 220)
    button_rgb: Tuple[int, int, int] = (0, 122, 255)


def read_low_battery_dialog(screen_rgb: np.ndarray, prof: DialogProfile = DialogProfile()) -> Optional[str]:
    """'Battery low: N% remaining' if the low-battery modal is on screen (seen from the pixels: the card with
    its single filled button, together with a red battery icon), else None."""
    h, w = screen_rgb.shape[:2]
    sx, sy = w / NX, h / NY
    x0, y0, x1, y1 = prof.button
    m = 20
    btn = screen_rgb[int((y0 + m) * sy):int((y1 - m) * sy), int((x0 + m) * sx):int((x0 + 150) * sx)]
    if btn.size == 0:
        return None
    if np.linalg.norm(np.median(btn.reshape(-1, 3).astype(float), axis=0) - np.array(prof.button_rgb)) > 40.0:
        return None
    # the card is a flat panel around the button (left margin strip inside the card)
    cx0, cy0, cx1, cy1 = prof.card
    strip = screen_rgb[int((y0 + m) * sy):int((y1 - m) * sy), int((cx0 + 15) * sx):int((x0 - 15) * sx)]
    if strip.size == 0 or float(np.std(strip.reshape(-1, 3).astype(float), axis=0).max()) > 12.0:
        return None
    rd = read_battery(screen_rgb)
    if rd is None or not rd.low:
        return None
    return f"Battery low: {10 if rd.level <= 0.13 else 20}% remaining"
