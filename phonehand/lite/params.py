"""Dimensions of the low-cost edition (mm, degrees).  CAD, kinematics, template, simulator and docs read these.

Base frame B: the board's top (the glued A4 template) is z = 0; the origin is the middle of the phone's bottom
stop; y runs up along the phone (portrait), x to the right, z up.

The phone lies flat, screen up.  A SCARA arm (two bus servos with vertical shafts) carries a pen over it; a small
hobby servo lifts the pen, a spring presses it down.  So the press force does not depend on the phone's
thickness and no joint carries the arm's weight.  A camera on a mast looks straight down.
"""
from __future__ import annotations

from ..model import params as P

# ------------------------------------------------------------------ phones that fit (case included)
PHONE_W = (60.0, 90.0)
PHONE_L = (130.0, 180.0)
PHONE_T = (6.0, 16.0)
BUMP_MAX = 5.0                    # camera bump on the back

# ------------------------------------------------------------------ deck
DECK_Z = 14.0                     # the phone's back rests at this height
DECK_LOW_Z = 8.0                  # beyond DECK_HIGH_Y the deck drops, so any camera bump hangs free
DECK_HIGH_Y = 92.0
DECK_L = 185.0
DECK_HW = 32.0
STOP_T, STOP_UP = 4.0, 4.0        # bottom stop: thickness, height above the deck (below every phone's screen)
COIL_Y = (62.0, 95.0)             # range of the coil centre (a phone's own coil sits near its middle)
COIL_D = 50.0                     # ready-made 5 W / 10 W module coil

SCREEN_Z = (DECK_Z + PHONE_T[0], DECK_Z + PHONE_T[1])      # 20 .. 30

# ------------------------------------------------------------------ arm
SX, SY = 106.0, 90.0              # shoulder axis
L1, L2 = 100.0, 88.0
SERVO = P.STS3215                 # 7.4 V version, runs from 5 V (SO-ARM100 does the same)
# Real shape of the STS3215 (Feetech datasheet p. 6-7 and SO-ARM100's model of it): heights along the shaft are
# measured from the horn's outer face, going into the servo; x along the case, from the shaft toward its far end.
SHAFT_OFF = 12.5                  # shaft from the case centre, along its length
SV_L, SV_W = 45.4, 24.7
SV_HI, SV_LO = 1.7, 4.3           # case: the high part (x > 10) and the low part around the horn
SV_REAR = 36.4                    # rear plateau (x 20 .. 30, 18.4 wide); the rest of the rear is up to 3.3 less
SV_BACK_LO = 33.1
SV_IDLER = 37.1                   # rear idler horn
SV_CONN = (11.0, 18.0)            # the two cable sockets on the rear, x range
HORN_R, HORN_T, HORN_PCD = 10.0, 2.5, 14.0        # 4 x M3 threads
BOSS_R, BOSS = 9.7, 3.0           # each link stands on its horn on a boss this high, to clear the servo's retainer
STEPS = 4096
SPEED_DPS = 90.0                  # joint speed limit for travel; SWIPE_DPS while the pen draws
SWIPE_DPS = 110.0
TORQUE_LIMIT = 700                # of 1000; may also cap the speed: 70 % of ~210 deg/s at 5 V stays above the plans
PARK = (88.0, -58.0)              # pen here: the camera sees the whole screen
Z_LINK2 = (37.0, 47.0)
Z_SHOULDER = 50.0                 # shoulder horn face
Z_ELBOW = Z_LINK2[1] + BOSS       # elbow horn face (the servo hangs upside down above it)
Z_LINK1 = (Z_SHOULDER + BOSS, 65.0)
HEAD_Z = 107.0                    # top of the pen head: the tracking tag, exactly on the pen axis

# ------------------------------------------------------------------ pen
PEN_D = 8.0
PEN_L = 68.0
PEN_UP_Z = SCREEN_Z[1] + 4.0      # tip height when lifted (34)
PEN_LOW_Z = SCREEN_Z[0] - 1.0     # lowest tip height (19)
PEN_ARM = 14.0                    # lift lever radius
SPRING_K = 0.032                  # N/mm: 0.4 wire x 9 OD, 12 coils
SPRING_FREE, SPRING_UP = 35.0, 7.0    # free length; length with the pen lifted
PEN_MASS_G = 14.0

# ------------------------------------------------------------------ camera
CAM = (0.0, 90.0, 300.0)          # lens centre: high enough to see the head tag over the whole screen
CAM_TAN = 0.56                    # half the picture's long side / distance (70 deg diagonal lens)
MAST_L = 350.0
CAM_PX = (2592, 1944)             # OV5640
MAST = (0.0, 222.0)

# ------------------------------------------------------------------ template (A4 portrait, 1:1)
PAGE = (-74.0, -50.0, 210.0, 297.0)          # x0, y0, w, h
TAG_MM = 12.0
TAGS = {20: (-61.0, 8.0), 21: (61.0, 8.0), 22: (-61.0, 90.0), 23: (61.0, 90.0), 24: (-61.0, 168.0), 25: (61.0, 168.0)}
HEAD_TAG = 30
HEAD_TAG_MM = 12.0

# ------------------------------------------------------------------ charger guard (firmware)
T_OFF_C, T_ON_C = 42.0, 37.0      # coil-side temperature: stop / allow again
LEASE_MIN = 30                    # one "charge" request lasts this long; the computer renews it after reading the battery
CHARGE_MAX_MIN = 360              # no charge is longer than this, renewed or not


def pen_force(screen_z: float) -> float:
    """Press force (N) on a screen at this height: spring + the pen's weight."""
    comp_up = SPRING_FREE - SPRING_UP
    comp = comp_up - (PEN_UP_Z - screen_z)
    return SPRING_K * comp + PEN_MASS_G * 9.81e-3
