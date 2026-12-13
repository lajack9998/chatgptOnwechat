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
