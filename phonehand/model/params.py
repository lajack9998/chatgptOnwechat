"""PhoneHand single source of truth: every dimension used by CAD, simulation and runtime.

All lengths in millimetres, angles in degrees (converted where needed), masses in grams.

Anthropometry
-------------
Segment lengths follow Buchholz, Armstrong & Goldstein (1992) "Anthropometric data for
describing the kinematics of the human hand", Ergonomics 35(3): segment length (joint centre
to joint centre, distal segments to the tip) = coefficient x hand length (HL).
Default HL = 189 mm, hand breadth HB = 86 mm (approx. 50th percentile adult male, ANSUR II).
Widths / thicknesses are typical adult-male values (Garrett 1971 / ANSUR) rounded to 0.5 mm.

Ranges of motion (ROM) targets follow AAOS normative values (Greene & Heckman 1994);
each robot joint gets a mechanical hard stop a few degrees beyond the software limit.

Frames (right hand, canonical; the left hand is the mirror image y -> -y)
-----------------------------------------------------------------------
Palm frame P : origin = wrist centre (intersection of wrist flexion and deviation axes)
               +x towards the middle-finger MCP, +z dorsal (back of hand), +y radial (thumb side).
Finger frames: x along the segment (distal), z dorsal, y lateral.  Flexion = +rotation about +y
               (tip moves to -z, palmar).  Abduction = rotation about local +z.
Phone frame  : origin = screen centre, +u right (as viewed), +v up, +n out of the screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

HAND_LENGTH = 189.0   # wrist crease to middle fingertip
HAND_BREADTH = 86.0   # across the MCP heads incl. skin

# Buchholz 1992 coefficients (fraction of HL): (metacarpal, proximal, middle, distal)
BUCHHOLZ = {
    "thumb":  (0.251, 0.196, None, 0.158),
    "index":  (0.374, 0.265, 0.143, 0.097),
    "middle": (0.373, 0.277, 0.170, 0.108),
    "ring":   (0.336, 0.259, 0.165, 0.107),
    "little": (0.295, 0.206, 0.117, 0.093),
}

# ---------------------------------------------------------------- print / hardware tolerances
PIN_D = 3.0                 # ISO 2338 3m6 stainless dowel pins for all finger joints
PIN_HOLE_PRESS = 2.90       # printed hole in fork plates (drill/ream 2.95 -> press fit)
PIN_HOLE_RUN = 3.25         # printed hole in tongues (running fit after printing shrink)
JOINT_GAP = 0.30            # axial clearance tongue <-> fork plate, per side
RADIAL_GAP = 0.60           # radial clearance between rotating envelopes
TENDON_D = 0.50             # UHMWPE (Dyneema) braided line, 0.5 mm, MBS ~ 265 N (PE #4)
TENDON_HOLE = 1.20          # printed tendon channel diameter (PTFE-sleeved where curved)
SHEATH_OD = 2.00            # PTFE Bowden sheath 1.0 ID / 2.0 OD
SHEATH_ID = 1.00
WIRE_CHANNEL = 2.40         # 3 x AWG32 silicone wires (FSR x2 + capacitive tip x1)
MIN_WALL = 1.20             # minimum printed wall (3 perimeters of a 0.4 nozzle)
NOZZLE = 0.4

PRINT_BED = (256.0, 256.0, 256.0)  # Bambu Lab P1S / X1C class; all parts must fit


@dataclass
class JointSpec:
    """A 1-DOF pin joint between a parent (fork) and child (tongue) segment.

    The parent carries two fork plates (discs of radius R) at |y| in [t/2+g, w/2];
    the child carries a central tongue disc of radius R, width t.  Bodies outside the
    rotating envelope are limited to wedges whose palmar/dorsal reliefs set the hard stops:
        max flexion   = c_parent + c_child
        max extension = d_parent + d_child
    """
    name: str
    R: float                       # tongue/fork disc radius
    t: float                       # tongue width
    lo: float                      # software lower limit (deg, negative = extension)
    hi: float                      # software upper limit (deg)
    c_parent: float                # palmar relief angle on parent (deg)
    c_child: float
    d_parent: float                # dorsal relief angle on parent (deg)
    d_child: float
    r_tendon: float                # flexor/extensor groove radius (moment arm)
    human_lo: float = 0.0          # AAOS normative range, for fidelity scoring
    human_hi: float = 90.0

    @property
    def hard_hi(self) -> float:
        return self.c_parent + self.c_child

    @property
    def hard_lo(self) -> float:
        return -(self.d_parent + self.d_child)


@dataclass
class SegmentSpec:
    name: str
    L: float                       # joint-to-joint (or joint-to-tip) length
    w0: float                      # width at proximal end
    w1: float                      # width at distal end
    h0: float                      # thickness at proximal end
    h1: float                      # thickness at distal end


@dataclass
class FingerSpec:
    name: str
    mcp_pos: Tuple[float, float, float]   # MCP centre in palm frame (right hand)
    splay: float                           # yaw of the finger at rest (deg, + towards thumb)
    roll: float                            # roll about finger axis (palm arch), deg
    segments: List[SegmentSpec]
    joints: List[JointSpec]                # MCP flex, PIP, DIP
    abd_lo: float
    abd_hi: float
    abd_actuated: bool
    r_pass: float = 3.50                    # groove radius for tendons passing a joint (MCP)
    coupling_ratio: float = 0.77            # DIP/PIP coupling (human free motion ~0.67-0.84)

    @property
    def abd_offset(self) -> float:
        """Abduction hinge axis lies this far behind the MCP flexion axis (inside the palm)."""
        return round(self.joints[0].R + 4.5, 1)

    @property
    def dip_coupling(self) -> Tuple[float, float]:
        """(r at PIP fork disc, r at DIP tongue): figure-free twin cables, theta_dip = r_p/r_d * theta_pip."""
        r_d = self.joints[2].r_tendon
        return (round(self.coupling_ratio * r_d, 2), r_d)


def _seg(name, coef, w0, w1, h0, h1):
    return SegmentSpec(name, round(coef * HAND_LENGTH, 1), w0, w1, h0, h1)


def _finger(name, mcp_pos, splay, roll, dims, abd, abd_act, ratio=0.77):
    mc, p, m, d = BUCHHOLZ[name]
    (pw0, pw1, ph0, ph1), (mw0, mw1, mh0, mh1), (dw0, dw1, dh0, dh1) = dims
    segs = [
        _seg(f"{name}_proximal", p, pw0, pw1, ph0, ph1),
        _seg(f"{name}_middle", m, mw0, mw1, mh0, mh1),
        _seg(f"{name}_distal", d, dw0, dw1, dh0, dh1),
    ]
    Rm = round(0.40 * min(ph0, 20.0), 1)
    Rp = round(0.41 * min(ph1, mh0), 1)
    Rd = round(0.41 * min(mh1, dh0), 1)
    joints = [
        JointSpec(f"{name}_mcp", R=Rm, t=9.0, lo=-20, hi=90, c_parent=50, c_child=50,
                  d_parent=12.5, d_child=12.5, r_tendon=Rm - 1.8, human_lo=-30, human_hi=90),
        JointSpec(f"{name}_pip", R=Rp, t=8.0, lo=0, hi=105, c_parent=55, c_child=55,
                  d_parent=4, d_child=4, r_tendon=Rp - 1.8, human_lo=0, human_hi=110),
        JointSpec(f"{name}_dip", R=Rd, t=7.0, lo=0, hi=80, c_parent=45, c_child=45,
                  d_parent=4, d_child=4, r_tendon=round(Rd - 0.75, 2), human_lo=0, human_hi=80),
    ]
    return FingerSpec(name, mcp_pos, splay, roll, segs, joints, abd[0], abd[1], abd_act, coupling_ratio=ratio)


# MCP heads lie on the distal transverse (metacarpal) arch: ring/little sit lower (palmar)
FINGERS: Dict[str, FingerSpec] = {
    "index": _finger("index", (86.0, 28.0, 0.0), 5.0, 6.0,
                     ((20.0, 18.5, 19.0, 16.5), (18.5, 16.5, 16.5, 14.0), (16.5, 15.0, 14.0, 11.0)),
                     (-15, 20), True),
    "middle": _finger("middle", (88.0, 7.0, 1.0), 0.0, 2.0,
                      ((21.0, 19.5, 20.0, 17.0), (19.5, 17.5, 17.0, 14.5), (17.5, 15.5, 14.5, 11.5)),
                      (0, 0), False),
    "ring": _finger("ring", (82.0, -13.0, -1.5), -4.0, -4.0,
                    ((19.5, 18.0, 19.0, 16.0), (18.0, 16.0, 16.0, 13.5), (16.0, 14.5, 13.5, 11.0)),
                    (0, 0), False),
    "little": _finger("little", (72.5, -31.0, -5.0), -10.0, -10.0,
                      ((17.0, 15.5, 16.5, 14.0), (15.5, 14.0, 14.0, 12.0), (14.0, 13.0, 12.0, 10.0)),
                      (-20, 15), True, ratio=0.80),
}


@dataclass
class ThumbSpec:
    cmc_pos: Tuple[float, float, float]
    base_rpy: Tuple[float, float, float]   # fixed rotation of the CMC abduction axis frame (deg)
    segments: List[SegmentSpec]            # metacarpal, proximal, distal
    joints: List[JointSpec]                # MCP, IP (pin joints)
    cmc_abd: Tuple[float, float]           # gimbal axis 1 (about local z)
    cmc_flex: Tuple[float, float]          # gimbal axis 2 (about local y)
    cmc_R: float = 10.0                    # metacarpal tongue radius at the CMC flexion axis
    cmc_t: float = 9.0
    cmc_r_pulley: float = 8.2              # CMC flexion loop groove radius (moment arm)
    abd_r_pulley: float = 9.0              # CMC abduction sector radius on the yoke
    abd_offset: float = 14.5               # abduction axis sits this far behind the flexion axis


def _thumb():
    mc, p, _, d = BUCHHOLZ["thumb"]
    segs = [
        _seg("thumb_metacarpal", mc, 24.0, 22.0, 21.0, 19.0),
        _seg("thumb_proximal", p, 22.0, 20.5, 19.0, 16.5),
        _seg("thumb_distal", d, 20.5, 18.5, 16.5, 12.0),
    ]
    joints = [
        JointSpec("thumb_mcp", R=7.6, t=9.0, lo=-5, hi=55, c_parent=32, c_child=32,
                  d_parent=5, d_child=5, r_tendon=5.8, human_lo=0, human_hi=55),
        JointSpec("thumb_ip", R=6.6, t=8.0, lo=-15, hi=80, c_parent=45, c_child=45,
                  d_parent=10, d_child=10, r_tendon=5.0, human_lo=-20, human_hi=80),
    ]
    return ThumbSpec(cmc_pos=(20.0, 34.0, -24.0), base_rpy=(-126.0, 56.0, 55.0), segments=segs,
                     joints=joints, cmc_abd=(-10.0, 60.0), cmc_flex=(-20.0, 45.0))


THUMB = _thumb()


@dataclass
class PalmSpec:
    length: float = 90.0               # wrist centre to MCP line (outer shell)
    width_wrist: float = 58.0
    width_mcp: float = HAND_BREADTH - 2.0
    thick_wrist: float = 36.0
    thick_mcp: float = 30.0
    wall: float = 2.4
    split_z: float = 2.0               # dorsal cover / palmar shell split plane
    yoke_pin_d: float = 3.0            # MCP abduction hinge pins (top & bottom)
    screw: str = "M2x8 into M2 heat-set inserts (OD 3.2, L 3.0)"


PALM = PalmSpec()


@dataclass
class WristSpec:
    dev_lo: float = -20.0              # radial deviation
    dev_hi: float = 30.0               # ulnar deviation
    flex_lo: float = -70.0             # extension
    flex_hi: float = 75.0              # flexion
    ring_od: float = 44.0
    ring_id: float = 22.0              # hollow cardan: sheath bundle passes through
    pin_d: float = 4.0                 # 4 mm dowel pins, 4 places
    r_pulley: float = 15.0             # wrist tendon pulley sectors


WRIST = WristSpec()


@dataclass
class ServoSpec:
    model: str
    body: Tuple[float, float, float]   # L x W x H excluding horn
    mass: float
    stall_kgcm: float
    voltage: float
    rated_kgcm: float                  # continuous rating used for design (~1/3 stall)
    steps_per_rev: int
    endian: str                        # protocol byte order of 16-bit registers


STS3215 = ServoSpec("Feetech STS3215 (7.4 V)", (45.2, 24.7, 35.0), 55.0, 19.5, 7.4, 6.5, 4096, "little")
SCS0009 = ServoSpec("Feetech SCS0009", (23.2, 12.1, 25.25), 13.0, 2.3, 6.0, 0.8, 1024, "big")


@dataclass
class ForearmSpec:
    length: float = 265.0             # wrist centre to elbow end (adult forearm 255-275 mm)
    width: float = 86.0
    height: float = 64.0
    cols: int = 3
    rows: int = 5
    capstan_r: float = 10.0           # tendon capstan radius on STS3215 horns
    wall: float = 2.4
    row_pitch: float = 47.0
    row0_x: float = -52.0             # x of the first servo row centre (forearm frame)
    col_pitch: float = 26.5
    split_x: float = -166.0           # front / rear tray joint (both halves fit a 256 mm bed)
    floor_z: float = -32.0
    servo_shaft_offset: float = 10.5  # STS3215 output shaft is offset from the body centre along L
    horn_d: float = 22.0              # stock round horn; capstan recess
    horn_pcd: float = 14.0            # 4 x M2 on the stock horn (verify on your servos)
    pushrod_horn_r: float = 15.0


FOREARM = ForearmSpec()

# Forearm capstan channels: name -> (tendon pair driven, servo slot (row, col))
# Each capstan drives a closed antagonistic loop (flexor wound one way, extensor the other).
CAPSTANS: Dict[str, Tuple[int, int]] = {
    "wrist_a": (0, 0), "thumb_cmc_abd": (0, 1), "wrist_b": (0, 2),
    "thumb_cmc_flex": (1, 0), "thumb_mcp": (1, 1), "thumb_ip": (1, 2),
    "index_mcp": (2, 0), "index_pip": (2, 1), "middle_mcp": (2, 2),
    "middle_pip": (3, 0), "ring_mcp": (3, 1), "ring_pip": (3, 2),
    "little_mcp": (4, 0), "little_pip": (4, 2),
}
# wrist_a / wrist_b are the two pushrod servos of the parallel wrist (not capstans).
# slot (4,1) holds the electronics board (fingertip MCU + bus hub + PhotoMOS switches)


@dataclass
class PhoneSpec:
    name: str
    body: Tuple[float, float, float]   # W x H x T
    screen: Tuple[float, float]        # active area W x H
    corner_r: float
    mass: float
    px: Tuple[int, int]                # native resolution (portrait)


PHONES = {
    "6.1in": PhoneSpec("6.1in reference", (71.6, 147.6, 7.8), (64.0, 139.0), 9.0, 171.0, (1179, 2556)),
    "6.7in": PhoneSpec("6.7in reference", (77.6, 160.9, 7.8), (70.0, 152.0), 10.0, 221.0, (1290, 2796)),
}
PHONE = PHONES["6.1in"]


@dataclass
class GripSpec:
    """Holding-hand grip (canonical right hand; the left hand uses the mirror image).

    Screen point (u, v) maps to the palm frame as  x = cx - u,  y = cy + v,  z = z_screen.
    The phone back sits `gap` mm below the palmar skin: a fingers-and-thenar grip
    (the phone rests on the curled middle phalanges, the thumb works over the screen).
    """
    cx: float = 100.0
    cy: float = 30.0
    palm_half: float = 15.5
    skin: float = 1.5
    gap: float = 12.0

    @property
    def z_back(self) -> float:
        return -(self.palm_half + self.skin + self.gap)

    @property
    def z_screen(self) -> float:
        return self.z_back - PHONE.body[2]


GRIP = GripSpec()


@dataclass
class EyeSpec:
    ipd: float = 63.0                  # human inter-pupillary distance
    view_dist: float = 300.0           # eye-to-screen distance (human reading 250-400)
    cam_board: Tuple[float, float] = (38.0, 38.0)   # common 38 mm USB UVC module board
    cam_hole_pitch: float = 34.0
    lens_m12: bool = True
    sensor_px: Tuple[int, int] = (3840, 2160)       # IMX415 4K UVC module
    hfov_deg: float = 62.0                           # M12 4.35 mm lens on 1/2.8"
    pan: Tuple[float, float] = (-40.0, 40.0)
    tilt: Tuple[float, float] = (-35.0, 25.0)


EYES = EyeSpec()

# Fingertip sensing
FSR_MODEL = "Interlink FSR 400 Short (5.6 mm active, 7.6 mm head)"
FSR_HEAD_D = 7.6
TOUCH_SWITCH = "Panasonic AQY212EH PhotoMOS (fingertip <-> ground, isolates/enables capacitive touch)"
FIDUCIAL_NAIL = (7.0, 7.0)   # ArUco DICT_4X4_50 sticker (1.17 mm modules) on thumb & index nails
