"""Two-link arm kinematics (the same formulas as firmware/include/core.h; tests compare the two).

q1: direction of link 1 in the base frame; q2: link 2 relative to link 1.  The elbow always points to the -y
side (away from the camera mast), so q2 is in (-180, 0) deg."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

from . import params as L

R_MIN, R_MAX = 45.0, L.L1 + L.L2 - 5.0


@dataclass
class Cal:
    """What differs from robot to robot; fitted by robot.calibrate_arm and stored on the ESP32."""
    s1: int = -1                    # servo direction: steps grow clockwise, looking at the horn
    s2: int = 1                     # the elbow servo hangs upside down
    z1: float = 2048.0              # encoder steps at q1 = Q1_MID
    z2: float = 2048.0              # encoder steps at q2 = Q2_MID
    sx: float = L.SX
    sy: float = L.SY

    def dict(self) -> dict:
        return asdict(self)


Q1_MID, Q2_MID = 230.0, -100.0      # deg: servos are centred (step 2048) near the middle of their travel


def fk(q1: float, q2: float, c: Optional[Cal] = None) -> Tuple[float, float]:
    c = c or Cal()
    a, b = math.radians(q1), math.radians(q1 + q2)
    return c.sx + L.L1 * math.cos(a) + L.L2 * math.cos(b), c.sy + L.L1 * math.sin(a) + L.L2 * math.sin(b)


def ik(x: float, y: float, c: Optional[Cal] = None) -> Optional[Tuple[float, float]]:
    c = c or Cal()
    dx, dy = x - c.sx, y - c.sy
    r = math.hypot(dx, dy)
    if not (R_MIN <= r <= R_MAX):
        return None
    ca = (L.L1 ** 2 + r * r - L.L2 ** 2) / (2 * L.L1 * r)
    cg = (L.L1 ** 2 + L.L2 ** 2 - r * r) / (2 * L.L1 * L.L2)
    q1 = math.degrees(math.atan2(dy, dx)) % 360.0 + math.degrees(math.acos(max(-1.0, min(1.0, ca))))
    q2 = -(180.0 - math.degrees(math.acos(max(-1.0, min(1.0, cg)))))
    return q1, q2


def to_steps(q1: float, q2: float, c: Cal) -> Tuple[float, float]:
    k = L.STEPS / 360.0
    return c.z1 + c.s1 * (q1 - Q1_MID) * k, c.z2 + c.s2 * (q2 - Q2_MID) * k


def from_steps(p1: float, p2: float, c: Cal) -> Tuple[float, float]:
    k = 360.0 / L.STEPS
    return Q1_MID + c.s1 * (p1 - c.z1) * k, Q2_MID + c.s2 * (p2 - c.z2) * k
