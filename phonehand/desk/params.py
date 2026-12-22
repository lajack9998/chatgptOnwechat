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

SERVO = P.STS3215_HV                     # J1..J5 of both arms
GRIP_SERVO = P.SCS0009                   # mini gripper on the operator tool
SHAFT_OFF = P.FOREARM.servo_shaft_offset  # 10.5: STS3215 output shaft from the body centre, along L
HORN_D = P.FOREARM.horn_d                # 22
HORN_PCD = P.FOREARM.horn_pcd            # 14 (4 x M2)
HORN_FACE = 5.0                          # horn outer face beyond the servo case face (spline + 3 mm horn)
SL, SW, SH = SERVO.body                  # 45.2 x 24.7 x 35.0 (shaft along H)

WALL = 2.4                               # shell wall
LINK_HW = SH / 2 + HORN_FACE - 0.5       # 22.0: link half width (y); the horn face stands 0.5 mm proud of it
LINK_HH = 19.5                           # link half height (z): servo pocket corner (17.3 from the axis) + wall
ROUND_R = 19.5                           # round end radius around a joint axis (= LINK_HH)
CHEEK_T = 4.0                            # fork cheek thickness (y)
CHEEK_R = 24.0                           # fork cheek radius around the joint axis
CHEEK_IN = SH / 2 + HORN_FACE            # 22.5: cheek inner face sits on the horn face, 0.5 mm off the link wall
CHEEK_OUT = CHEEK_IN + CHEEK_T           # 26.5
CAP_D, CAP_T = 44.0, 3.0                 # dark snap-on joint caps over the cheek screws
FORK_CLEAR = 3.0                         # fork bridge starts ROUND_R + FORK_CLEAR from the axis
U_LEN = 88.0                             # forearm: its cheeks run out this far before the bridge (deep elbow fold)
BRG = (4.0, 9.0, 4.0, 10.5, 0.6)         # F684ZZ flanged bearing: bore, OD, width, flange OD, flange t


@dataclass
class ArmSpec:
    H2: float = 92.0                     # J2 axis height above the plate
    L2: float = 116.0                    # J2 -> J3 (upper arm)
    L3: float = 135.0                    # J3 -> J4 (forearm)
    L4: float = 62.0                     # J4 -> J5 flange face (wrist)
    foot_top: float = 46.0               # J1 horn top / turntable underside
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


# ----------------------------------------------------------------------------- operator arm: finger + mini gripper
@dataclass
class ToolSpec:
    hub_t: float = 5.0
    body_x: Tuple[float, float] = (5.0, 40.0)
    body_hw: float = 14.0
    body_z: Tuple[float, float] = (-44.0, 14.0)
    finger_d: float = 14.0
    finger_x: Tuple[float, float] = (40.0, 78.0)
    nib_d: float = 8.0                   # conductive stylus nib (replaceable, push fit)
    tip_x: float = 86.0                  # nib tip along the flange x (finger on the roll axis), 14 mm ahead of the jaws
    nib_travel: float = 1.0              # nib carrier slides back onto the FSR 400
    # gripper pinch point (flange frame): 24 mm ahead of the tool body, so with the head on the port the body and
    # the racks stay in front of the screen, clear of the bumper and the clamp's feet (desk.analysis)
    pinch: Tuple[float, float, float] = (64.0, 0.0, -34.0)
    jaw_open: float = 20.0               # gap fully open
    jaw_closed: float = 7.0              # gap at full close (flag is 9 mm: TPU pads squeeze)
    pinion_m: float = 0.8                # rack pitch line on the pinion's pitch circle (full 1.8 mm tooth depth)
    pinion_z: int = 16
    rack_end: float = 18.0               # jaw racks end this far out (clear of the bumper's ArUco ears)


TOOL = ToolSpec()


@dataclass
class DeskSleeveSpec:
    """The desk gripper's grip flag on the magnetic head (head frame: z = head axis toward the magnet face, origin
    on the face).  A flat flag in the head's own y-z plane: the jaws close along the head's x axis."""
    pinch: Tuple[float, float, float] = (0.0, -18.0, -14.0)   # pinch point on the flag (head frame)
    flag_y: Tuple[float, float] = (-26.0, -5.0)               # flag extent sideways from the head axis
    flag_z: Tuple[float, float] = (-22.0, -5.0)               # flag extent behind the face (flush with the tube end:
                                                              # the part prints standing on that end)
    t: float = 9.0                                            # flag thickness (the jaws squeeze it)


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
    dock: Tuple[float, float] = (20.0, -120.0)            # shallow magnetic seat for the cable head
    dock_cup_top: float = 62.0                             # = the head's magnet face + 2 mm (shallow seat)
    mast: Tuple[float, float] = (250.0, 120.0)
    eyes_h: float = 470.0                                  # eye centre height above the plate


DESK = DeskLayout()

# ----------------------------------------------------------------------------- masses (g) for the torque check
MASS = {
    "servo": SERVO.mass, "upper_arm": 62.0, "forearm": 66.0, "wrist": 34.0, "lids": 8.0, "caps": 4.0 * 2,
    "clamp": 58.0, "phone": P.PHONE.mass + 26.0,          # phone + TPU bumper
    "tool": 48.0, "grip_servo": GRIP_SERVO.mass, "cable_pull": 15.0,
}

# colours (0..1) for the assembly / renders, in the reference picture's style
WHITE = (0.93, 0.929, 0.917)
DARK = (0.09, 0.09, 0.105)
GREY = (0.55, 0.56, 0.58)
TPU = (0.20, 0.21, 0.24)


def nm(q) -> str:
    return " ".join(f"{math.degrees(x):6.1f}" for x in q)


# SCS0009 mounting ears (SG90-class case: measure your servo before printing the tool body)
GRIP_EAR_SPAN = 32.5                      # ear tip to ear tip, along the case length
GRIP_EAR_T = 2.5                          # ear thickness, along the shaft axis
GRIP_EAR_BELOW_TOP = 4.2                  # ear top face below the case top (shaft side) face
