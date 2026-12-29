"""Desk edition hand: a human right hand reduced to thumb + index finger, the same size, joints and fingertips
as the hand edition (model/params.py FINGERS["index"], THUMB; Buchholz proportions of a 189 mm adult hand).

* Index finger: the hand edition's three phalanges, MCP yoke, magnetic-skin pad and nail.  MCP and PIP are
  driven by two closed tendon loops (flexor + extensor in one loop, like the hand edition); the DIP follows the
  PIP through the built-in coupling cables (0.77, like a human finger).  Abduction is locked (lock pin).
* Thumb: held still in opposition, the way a person steadies an object with the thumb in a pinch: the
  CMC, MCP and IP are set at the hand edition's thumb-index pinch (model/charger.py PINCH_THUMB).  The CMC fork
  is printed with the palmar shell, the metacarpal and proximal phalanx are one print, and the CMC and IP are
  pinned (3 mm pin + two 1.5 mm lock dowels each).  There is no room for a third servo inside a human-sized palm
  next to the two index drives (desk/hand.py LAYOUT notes); the index alone opens and closes the pinch.
* Two Feetech SCS0009 in the palm drive the index loops through printed spools (r = SPOOL_R).  They sit in the
  index finger's own frame, in line behind the knuckle, so each loop runs straight from its spool groove to its
  joint groove - no Bowden sheaths, no sheath friction.
* The palm is the hand edition's palm shape (cad.palm.outer_shape), hollow, split into a dorsal cover and a
  palmar tray, and screwed onto the J5 horn of the operator arm (palm frame = flange frame moved PALM_X).

Frames: palm frame as in the hand edition (x wrist -> knuckles, y toward the thumb, z dorsal); joint angles in
degrees, flexion positive.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..model import charger as CH
from ..model import params as P
from ..model.kinematics import FingerKin, ThumbKin, apply, rx, ry, rz, tr

INDEX = dataclasses.replace(P.FINGERS["index"], abd_actuated=False, abd_lo=0.0, abd_hi=0.0)
THUMB = P.THUMB
FK = FingerKin(INDEX)
TK = ThumbKin(THUMB)
THUMB_POSE = tuple(CH.PINCH_THUMB)                      # (CMC abd, CMC flex, MCP, IP): fixed
PALM_X = -7.0                                           # palm origin on the roll axis, 7 mm behind the J5 horn face:
                                                        # the palm's wrist face (palm x 12) sits on the horn hub (x 5)
SERVO = P.SCS0009
SPOOL_R = 4.5                                           # spool groove radius (tendon centre)

# hand poses (index MCP, PIP); the DIP follows the PIP (coupling)
POSES: Dict[str, Tuple[float, float]] = {
    "tap": (0.0, 0.0),                # pointing press: index straight, the forearm aimed at the screen, the tip pulp
                                      # meets the glass with the finger ~70 deg to it (desk.build.tap_frame)
    "pinch": (62.3, 0.0),             # fingertip surfaces 7.15 mm apart (meshes): the 9 mm flag squeezes ~0.9 mm into each pad
    "open": (30.0, 0.0),              # before / after a pinch: the index pad ~25 mm off the thumb pad
    "rest": (35.0, 40.0),
}
LIMITS = {"index_mcp": (INDEX.joints[0].lo, INDEX.joints[0].hi), "index_pip": (INDEX.joints[1].lo, INDEX.joints[1].hi)}


def palm_in_flange() -> np.ndarray:
    return tr(PALM_X, 0.0, 0.0)


def index_frames(mcp: float, pip: float) -> List[np.ndarray]:
    """[yoke (flexion axis), proximal, middle, distal, tip] in the palm frame."""
    return FK.frames((0.0, mcp, pip))


def thumb_frames() -> List[np.ndarray]:
    """[CMC, metacarpal, proximal, distal, tip] in the palm frame (the thumb is fixed)."""
    return TK.frames(THUMB_POSE)


def pose_q(name: str) -> Tuple[float, float, float]:
    return POSES[name]


# ----------------------------------------------------------------------------- servos and loops
# LAYOUT: both drives in the index finger frame (x along the finger, y = flexion axis, origin on the MCP axis).
# Each spool groove lies in the plane of its loop (MCP loop y = -2, PIP loop y = +2, as the phalanges route
# them), SPOOL_STACK above the servo's case top, so the case hangs clear of the loop planes:
#   * MCP drive: spool at x = -31; case forward of the shaft (x -36.7 .. -13.5), its top at y = -10, just
#     outside the MCP yoke pocket (|y| <= 9.55) and behind the proximal phalanx's sweep (x >= -12);
#   * PIP drive: spool at x = -49; case behind the shaft (x -66.5 .. -43.3), top at y = -6; its ears end 0.7 mm
#     in front of the palm's back wall.  The PIP loop passes the MCP spool (top face at y = +0.15) at y = +2.
# A third servo for the thumb does not fit beside them inside a human-sized palm (a layout search over every
# axis-aligned position found none; in the thenar it would hang 18-28 mm under the palm and into the wrist).
SPOOL_STACK = 8.0       # case top -> groove mid-plane: the spool sits 0.5 mm above the case top directly on the
                        # output spline (no horn: its bore is pressed onto the spline hot, desk/hand_cad.spool)
SHAFT_OFF = 5.9         # SCS0009 shaft from the case centre along L
EAR_SPAN = 32.5         # SCS0009 ear tip to ear tip, along L
EAR_T = 2.5
EAR_BELOW_TOP = 4.2


@dataclasses.dataclass(frozen=True)
class Drive:
    """One SCS0009 + spool driving one index loop.  Servo frame (in the finger frame): x along the case length
    L, y = shaft axis (out of the case top), z across W; origin at the shaft on the case top face.  The case
    centre is at x = +SHAFT_OFF (case forward of the shaft) or -SHAFT_OFF (behind)."""
    name: str
    x_spool: float             # spool axis position along the finger (finger frame x)
    groove_y: float            # loop plane (finger frame y)
    forward: bool              # case forward of the shaft
    r_joint: float             # groove radius at the driven joint

    @property
    def frame_f(self) -> np.ndarray:
        return tr(self.x_spool, self.groove_y - SPOOL_STACK, 0.0)

    @property
    def frame(self) -> np.ndarray:
        """Servo frame in the palm frame."""
        return finger_frame() @ self.frame_f

    @property
    def case_cx(self) -> float:
        return SHAFT_OFF if self.forward else -SHAFT_OFF


def finger_frame() -> np.ndarray:
    """Index finger frame at the MCP axis, abduction locked at 0 (x along the finger, y = flexion axis)."""
    return index_frames(0.0, 0.0)[0]


DRIVES = (Drive("index_mcp", -31.0, -2.0, True, INDEX.joints[0].r_tendon),
          Drive("index_pip", -49.0, +2.0, False, INDEX.joints[1].r_tendon))


def servo_angles(mcp: float, pip: float) -> Dict[str, float]:
    """Servo angles (deg, from the straight-finger zero) for a hand pose: closed loops, so a servo turns by
    r_joint / r_spool per degree of its joint; the PIP loop also wraps the MCP pass groove (r_pass)."""
    jm, jp = INDEX.joints[0], INDEX.joints[1]
    return {"index_mcp": jm.r_tendon / SPOOL_R * mcp,
            "index_pip": (INDEX.r_pass * mcp + jp.r_tendon * pip) / SPOOL_R}


def servo_travel() -> Dict[str, Tuple[float, float]]:
    """Servo travel needed over the joint limits (deg); an SCS0009 turns 300 deg."""
    (lo_m, hi_m), (lo_p, hi_p) = LIMITS["index_mcp"], LIMITS["index_pip"]
    a = [servo_angles(m, p) for m in (lo_m, hi_m) for p in (lo_p, hi_p)]
    return {k: (min(x[k] for x in a), max(x[k] for x in a)) for k in a[0]}


# fingertip contact geometry (tap frame, pinch frame) comes from the CAD meshes: desk.build.tap_frame,
# desk.build.pinch_frame
