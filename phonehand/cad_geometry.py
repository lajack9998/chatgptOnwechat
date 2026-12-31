"""Pure-python layout geometry shared by the CAD (cadquery) and the runtime (no CAD kernel needed)."""
from __future__ import annotations

from typing import Tuple

from .model import params as P
from .model import sts3215 as SV

FA = P.FOREARM
SL, SW, SH = P.STS3215.body


def slot_center(row: int, col: int) -> Tuple[float, float]:
    return FA.row0_x - row * FA.row_pitch, (col - 1) * FA.col_pitch


def shaft_xy(row: int, col: int) -> Tuple[float, float]:
    x, y = slot_center(row, col)
    return x + FA.servo_shaft_offset, y        # shaft towards the wrist end of each servo


CAPSTAN_Z0 = 9.9                                   # outer face of the servos' horns
SERVO_TOP = CAPSTAN_Z0 - SV.TABS                   # 7.1: the servos' front faces the deck presses on


# fingertip nail / pad (must match cad.hand_parts: PAD_T, NAIL_T, NAIL_FLAT, body_tip)
PAD_T = 1.8
NAIL_T = 2.2
NAIL_FLAT = 1.2
NAIL_X0 = 0.47                                     # nail region starts at 0.47 L


def nail_seat_centre(seg) -> "tuple":
    """Centre of the flat fiducial seat on the nail, in the distal phalanx frame (x along, z dorsal)."""
    import math
    L, h1 = seg.L, seg.h1
    # body_tip: full height h1 at x0 = 0.62 L, then h1*cos(phi) at x = x0 + (L - x0) sin(phi)
    c = max(0.0, 1.0 - 2.0 * NAIL_FLAT / h1)
    x_end = 0.62 * L + 0.38 * L * math.sin(math.acos(c))
    x_end = min(x_end, 0.985 * L)
    return (0.5 * (NAIL_X0 * L + x_end), 0.0, h1 / 2 - NAIL_FLAT)


# wrist deviation pushrod ball stud on the cardan ring (ring frame at dev = 0): x, y, seat-top z.
# The M3 ball stud puts the ball centre 4 mm above the seat.
DEV_EAR = (-6.0, 13.3, 10.0)
DEV_BALL_Z = DEV_EAR[2] + 4.0
DEV_HORN_PHASE = -104.0   # deviation horn direction at mid-stroke (deg about +z, servo with shaft at +y)
