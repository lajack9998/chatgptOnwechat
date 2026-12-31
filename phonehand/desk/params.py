"""Dimensions of the desk edition (mm, g, degrees).  Every CAD part, the kinematics and the analysis read these.

Arm frame (each arm): origin on the base plate top at the J1 (yaw) axis, x = the arm's "forward" at q1 = 0,
z up.  Joints (all Feetech STS3215, 12 V version, like the LeRobot SO-101 follower):

    J1 yaw    axis z, servo standing in the base foot, shaft up
    J2 pitch  axis y at height H2, servo in the shoulder tower on the J1 turntable
    J3 pitch  axis y at L2 along the upper arm (servo in the upper arm's distal end)
    J4 pitch  axis y at L3 along the forearm (servo in the forearm's distal end)
    J5 roll   axis along the wrist link, flange L4 beyond J4 (servo in the wrist link)

Angles: q2 = elevation of the upper arm above horizontal, q3 / q4 = relative pitch (positive = up), so the tool
axis elevation is q2 + q3 + q4.  At q5 = 0 the flange z axis lies in the arm's vertical plane, pointing up.

Desk frame: base plate top, origin at the plate centre, x from the holder arm toward the operator arm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

from ..model import params as P
from ..model import sts3215 as SV

SERVO = P.STS3215_HV                     # J1..J5 of both arms
HAND_SERVO = P.SCS0009                   # the operator hand's two index drives
SHAFT_OFF = SV.SHAFT_OFF                 # 12.5: STS3215 output shaft from the body centre, along L
HORN_D = SV.HORN_D                       # 19.95
HORN_PCD = SV.HORN_PCD                   # 14 (4 x M3 threads)
SL, SW = SV.L, SV.W                      # the case; its depths along the shaft: model/sts3215.py
BOSS_R, BOSS = 9.7, 1.0                  # what turns with a horn stands on it on a boss this high: the horn's face is
                                         # only 1.7 mm above the case, so the case's front wall needs the room

WALL = 2.4                               # shell wall
LINK_HW = 22.0                           # link wall on the horn side (y)
LINK_IW = 24.0                           # ... and on the other side: the servo's plugs and wires need more room there
LINK_HH = 19.5                           # link half height (z): servo pocket corner (17.3 from the axis) + wall
ROUND_R = 19.5                           # round end radius around a joint axis (= LINK_HH)
CHEEK_T = 4.0                            # fork cheek thickness (y)
CHEEK_R = 24.0                           # fork cheek radius around the joint axis
CHEEK_IN = LINK_HW + 0.5                 # 22.5: cheek inner face, 0.5 mm off the link wall; its boss sits on the horn
CHEEK_OUT = CHEEK_IN + CHEEK_T           # 26.5
IDLER_IN, IDLER_OUT = LINK_IW + 0.5, LINK_IW + 0.5 + CHEEK_T      # 24.5, 28.5: the cheek on the bearing side
HORN_Y = CHEEK_IN - BOSS                 # 21.5: horn face
CAP_D, CAP_T = 44.0, 4.0                 # dark snap-on joint caps over the cheek screws
FORK_CLEAR = 3.0                         # fork bridge starts ROUND_R + FORK_CLEAR from the axis
U_LEN = 88.0                             # forearm: its cheeks run out this far before the bridge (deep elbow fold)
BRG = (4.0, 9.0, 4.0, 10.5, 0.6)         # F684ZZ flanged bearing: bore, OD, width, flange OD, flange t


@dataclass
class ArmSpec:
    H2: float = 92.0                     # J2 axis height above the plate
    L2: float = 116.0                    # J2 -> J3 (upper arm)
    L3: float = 135.0                    # J3 -> J4 (forearm)
    L4: float = 67.0                     # J4 -> J5 flange face (wrist); the horn is BOSS lower
    foot_top: float = 46.0               # turntable underside (its boss sits on the J1 horn, 1 mm lower)
    turntable_t: float = 6.0
    turntable_r: float = 32.0
    # joint limits (deg) - the CAD collision sweep in desk.analysis confirms them
    lim: Tuple[Tuple[float, float], ...] = ((-150, 150), (-5, 185), (-152, 152), (-91, 95), (-180, 180))


ARM = ArmSpec()


# ----------------------------------------------------------------------------- holder arm: spring phone clamp
@dataclass
class ClampSpec:
    hub_t: float = 5.0                   # disc on the J5 horn
    rail_x: Tuple[float, float] = (5.0, 17.0)   # rail body depth along the flange x
    rail_hw: float = 30.0                # rail body half length along the phone width (fits the bumper back window)
    rail_hh: float = 13.0                # rail half height along the phone long axis
    pad_t: float = 1.0                   # TPU pad on the rail face, touches the phone back glass
    rod_d: float = 4.0                   # 2 x steel guide rods
    rod_z: float = 7.0                   # rods at flange z = +-rod_z
    rod_half: float = 56.0
    jaw_len: float = 12.0                # jaw block along the rods
    jaw_pad_t: float = 1.5               # TPU pad on each jaw's inner face
    lip_over: float = 2.5                # jaw lip over the bumper front rim (screen glass stays free)
    open_max: float = 92.0               # largest bumper width the jaws open to (6.7in phone + bumper = 80)
    spring: str = "extension spring 0.5 x 5 x 25 mm, ~0.35 N/mm (4 pcs: each jaw, each rod)"
    foot_y: Tuple[float, float] = (11.0, 19.0)  # two bottom feet at phone-width +-11..19: port window is +-6.5
    foot_bar_z: float = -60.0            # central foot bar ends here, the feet go on to the bumper bottom


CLAMP = ClampSpec()
BUMPER_T = P.PHONE.body[2] + 2.0          # bumper from 1 mm behind the back to 1 mm over the screen
PHONE_BACK_X = CLAMP.rail_x[1] + CLAMP.pad_t   # flange x of the phone back glass (18)
SCREEN_X = PHONE_BACK_X + P.PHONE.body[2]      # flange x of the screen surface (25.8)


# ----------------------------------------------------------------------------- operator arm: human hand
# The operator carries a human-size index finger + thumb (desk/hand.py, desk/hand_cad.py): taps with the index
# pulp, pinches the cable's sleeve flag between the index and thumb pads.


@dataclass
class DeskSleeveSpec:
    """The grip flag on the magnetic head (head frame: z = head axis toward the magnet face, origin on the face).
    A flat flag in the head's own y-z plane: the index and thumb pads pinch it along the head's x axis."""
    pinch: Tuple[float, float, float] = (0.0, -18.0, -14.0)   # pinch point on the flag (head frame)
    flag_y: Tuple[float, float] = (-23.5, -5.0)               # flag extent sideways from the head axis: the fingertips
                                                              # overhang the outer edge (only the pads touch the flag)
    flag_z: Tuple[float, float] = (-22.0, -5.0)               # flag extent behind the face (flush with the tube end:
                                                              # the part prints standing on that end)
    t: float = 9.0                                            # flag thickness (the pads squeeze it ~0.9 mm each: 7.15 mm pinch gap)


SLEEVE = DeskSleeveSpec()


# ----------------------------------------------------------------------------- desk layout
@dataclass
class DeskLayout:
    plate: Tuple[float, float, float] = (600.0, 340.0, 6.0)
    holder_base: Tuple[float, float] = (-210.0, 0.0)     # yaw 0 faces +x (toward the operator)
    operator_base: Tuple[float, float] = (210.0, 0.0)    # yaw 0 faces -x (toward the holder)
    operator_riser: float = 40.0                          # printed riser under the operator's foot (mm)
    # where the holder keeps the phone: screen centre, screen tilt (screen normal elevation) like a hand
    # holding a phone in front of the face: screen faces the operator arm and the eyes above it
    hold_screen: Tuple[float, float, float] = (-50.0, 0.0, 150.0)
    hold_tilt: float = 30.0
    # magnetic seat for the cable head between charges: it holds the head the way the phone's port does
    # (axis leaning dock_tilt from vertical toward the holder, magnet face looking down), so the hand carries
    # the head from the dock to the port without changing its grasp.  The seat hangs from a post that stands
    # dock_post_off mm on the -y side of it, away from the hand.
    dock_seat: Tuple[float, float, float] = (62.0, -102.0, 136.0)   # magnet face centre (desk frame); reached
                                                                    # exactly within +-8 mm of it (desk.analysis)
    dock_tilt: float = 30.0
    dock_post_off: float = 30.0

    @property
    def dock(self) -> Tuple[float, float]:
        """The dock foot's centre on the plate (under the post)."""
        return (self.dock_seat[0], self.dock_seat[1] - self.dock_post_off)
    mast: Tuple[float, float] = (250.0, 120.0)
    eyes_h: float = 470.0                                  # eye centre height above the plate


DESK = DeskLayout()

# ----------------------------------------------------------------------------- masses (g) for the torque check
MASS = {
    "servo": SERVO.mass, "upper_arm": 62.0, "forearm": 66.0, "wrist": 34.0, "lids": 8.0, "caps": 4.0 * 2,
    "clamp": 58.0, "phone": P.PHONE.mass + 26.0,          # phone + TPU bumper
    "cable_pull": 15.0,                                  # the hand: desk.build.hand_mass_com (from its parts)
}

# colours (0..1) for the assembly / renders, in the reference picture's style
WHITE = (0.93, 0.929, 0.917)
DARK = (0.09, 0.09, 0.105)
GREY = (0.55, 0.56, 0.58)
TPU = (0.20, 0.21, 0.24)


def nm(q) -> str:
    return " ".join(f"{math.degrees(x):6.1f}" for x in q)


