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

import math

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from . import sts3215 as SV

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
WIRE_CHANNEL = 2.40         # 5 x AWG32 silicone wires (touch board VDD/GND/SDA/SCL + conductive skin)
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
    def yoke_w(self) -> float:
        """MCP yoke (fork) width: narrower than the proximal phalanx so neighbouring yokes,
        which converge toward the palm, keep >= 1 mm clearance at rest splay."""
        return round(self.segments[0].w0 - 3.5, 1)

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
                     (-4, 20), True),        # adduction stops at contact with the middle finger (mesh check)
    "middle": _finger("middle", (88.0, 7.0, 1.0), 0.0, 2.0,
                      ((21.0, 19.5, 20.0, 17.0), (19.5, 17.5, 17.0, 14.5), (17.5, 15.5, 14.5, 11.5)),
                      (0, 0), False),
    "ring": _finger("ring", (82.0, -13.0, -1.5), -4.0, -4.0,
                    ((19.5, 18.0, 19.0, 16.0), (18.0, 16.0, 16.0, 13.5), (16.0, 14.5, 13.5, 11.0)),
                    (0, 0), False),
    "little": _finger("little", (72.5, -31.0, -5.0), -10.0, -10.0,
                      ((17.0, 15.5, 16.5, 14.0), (15.5, 14.0, 14.0, 12.0), (14.0, 13.0, 12.0, 10.0)),
                      (-20, 4), True, ratio=0.80),  # adduction stops at contact with the ring finger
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
    # CMC circumduction boundary (like the human trapeziometacarpal joint the gimbal is not a full
    # box): past `abd_knee` palmar abduction the flexion limit falls by `slope` deg/deg, which keeps
    # the thenar cover out of the palmar shell in deep opposition (mesh-checked, 1 deg margin)
    cmc_cone: Tuple[float, float, float] = (47.0, 44.0, 0.85)   # (abd_knee, flex at the knee, slope)

    def cmc_flex_max(self, abd: float) -> float:
        a0, f0, k = self.cmc_cone
        return float(min(self.cmc_flex[1], f0 - k * (abd - a0)))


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
    return ThumbSpec(cmc_pos=(30.0, 34.0, -24.0), base_rpy=(-126.0, 56.0, 55.0), segments=segs,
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
    dev_lo: float = -17.5              # radial deviation (thumb base meets the forearm past this in flexion)
    dev_hi: float = 30.0               # ulnar deviation
    flex_lo: float = -70.0             # extension
    flex_hi: float = 60.0              # flexion (thumb CMC yoke / thenar meets the forearm tray beyond)
    ring_od: float = 32.0
    ring_id: float = 20.0              # hollow cardan: sheath bundle (30 x 2 mm PTFE) passes through
    lug_t: float = 6.5                 # fork lug thickness
    lug_r: float = 7.0                 # fork lug boss radius around the 4 mm pin
    fa_gap: float = 1.1                # ring -> forearm lug clearance (the flex stop legs pass under it)
    palm_gap: float = 0.6              # ring -> palm lug clearance
    pin_d: float = 4.0                 # 4 mm dowel pins, 4 places
    r_pulley: float = 14.0             # wrist flexion pulley groove radius (palm fork)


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


# case only, label plate to rear plateau; the real shape with its steps, horn and plugs: model/sts3215.py
STS3215 = ServoSpec("Feetech STS3215 (7.4 V)", (45.4, 24.8, 34.7), 55.0, 19.5, 7.4, 6.5, 4096, "little")
SCS0009 = ServoSpec("Feetech SCS0009", (23.2, 12.1, 25.25), 13.0, 2.3, 6.0, 0.8, 1024, "big")
# 12 V high-torque STS3215 (the variant the LeRobot SO-101 follower arm uses): same case, bus and
# protocol, ~30 kg.cm stall; both shoulders run it from a separate 12 V rail
STS3215_HV = ServoSpec("Feetech STS3215 (12 V, 30 kg.cm)", (45.4, 24.8, 34.7), 55.0, 30.0, 12.0, 10.0, 4096, "little")


@dataclass
class ForearmSpec:
    length: float = 283.5             # wrist centre to elbow end (adult forearm 255-275 mm; the rest is for the sheath
                                      # stops in front of the first servo row, see cad.arm_parts.forearm_deck)
    width: float = 86.0
    height: float = 64.0
    cols: int = 3
    rows: int = 5
    capstan_r: float = 10.0           # tendon capstan radius on STS3215 horns
    wall: float = 2.4
    row_pitch: float = 47.0
    row0_x: float = -68.5             # x of the first servo row centre (forearm frame): behind the tray front
                                      # wall (x -34.4), the fork screw bosses and the row-0 sheath stops
    col_pitch: float = 26.5
    split_x: float = -166.0           # front / rear tray joint (both halves fit a 256 mm bed)
    floor_z: float = -36.6            # 7.7 mm under the servos: their plugs and wires are on the rear
    servo_shaft_offset: float = SV.SHAFT_OFF     # 12.5: STS3215 output shaft from the case centre along L
    horn_d: float = SV.HORN_D         # 19.95: the metal horn
    horn_pcd: float = SV.HORN_PCD     # 14: its 4 x M3 threads
    pushrod_horn_r: float = 7.5        # wrist deviation pushrod horn: torque ratio 1.56-2.5, transmission <= 43 deg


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
# wrist_a drives the wrist flexion tendon loop (capstan); wrist_b drives deviation by a pushrod to the ring.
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
BUMPER_WALL = 1.2           # TPU bumper wall beyond the phone edge (fingers grip the bumper)


@dataclass
class GripSpec:
    """Holding-hand grip (canonical right hand; the left hand uses the mirror image).

    Screen point (u, v) maps to the palm frame as  x = cx - u,  y = cy + v,  z = z_screen.
    A hook grip: the index, middle and ring fingertips pull the far edge toward the palm (model/scene.solve_grip),
    and the near bumper wall bears on the thumb's rigid CMC yoke (cx).  The phone back sits `gap` mm below the
    palm shell's reference plane: the bumper rim rests on the PETG palm and the glass back stays ~0.8-1 mm off
    it.  Checked on the meshes in analysis.checks grip_checks.  The left thumb rests folded beside the phone;
    the right index finger does the tapping.
    """
    cx: float = 78.0
    cy: float = 22.0                   # index near the phone edge's mid-length (the little finger hangs behind the back)
    palm_half: float = 15.5
    skin: float = 1.5
    gap: float = 0.9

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
TOUCH_SWITCH = "Panasonic AQY212EH PhotoMOS (fingertip <-> ground, isolates/enables capacitive touch)"
FIDUCIAL_NAIL = (7.0, 7.0)   # ArUco DICT_4X4_50 sticker (1.17 mm modules) on thumb & index nails


@dataclass
class ShoulderSpec:
    """Powered 2-DOF shoulder (both arms): 12 V STS3215 + one spur stage per axis."""
    servo: ServoSpec = field(default_factory=lambda: STS3215_HV)
    ratio: float = 3.0                  # 12T pinion -> 36T gear, module 2
    gear_eff: float = 0.90
    # gravity-compensation extension spring (one, in the y=0 plane behind/below the pitch axis);
    # anchor points in the pitch frame (x forward, z up, mm, origin on the pitch axis)
    spring_A: Tuple[float, float] = (-16.0, -26.0)      # on the turret (fixed)
    spring_B: Tuple[float, float] = (-55.0, 15.0)       # on the saddle (moves with pitch)
    spring_k: float = 1.10              # N/mm
    spring_L0: float = 39.5             # free length between hook centres (mm)
    spring_Fi: float = 10.0             # initial tension (N)
    spring_max_ext: float = 36.0        # allowed extension (mm)
    spring_max_F: float = 50.0          # max working load (N)
    spring_desc: str = ("extension spring, music wire 1.2 mm, OD 10 mm, ~25 active coils, rate ~1.1 N/mm, "
                        "initial tension ~10 N, 39.5 mm between hook centres, max extension 36 mm")
    # printed PA12-CF pinion (12T, module 2, 8 mm face): Lewis tooth bending.  At the 12 V servo's stall
    # (2.9 N.m) the tooth root would see ~62 MPa, beyond printed PA12-CF, so the servo's own torque limit
    # (EEPROM Max_Torque, motion/feetech.configure_shoulder) caps the pinion torque at the gear's allowable.
    gear_module: float = 2.0
    pinion_teeth: int = 12
    pinion_face: float = 7.0            # mm, engaged face (8 mm pinion over the 7 mm sector / 10 mm yaw gear)
    lewis_y_pinion: float = 0.245       # Lewis form factor, 12 teeth, 20 deg full depth
    gear_allow_mpa: float = 35.0        # printed PA12-CF tooth root, ~40 % of its XY tensile strength

    def pinion_stress_mpa(self, torque_nm: float) -> float:
        ft = torque_nm / (self.gear_module * self.pinion_teeth / 2 / 1000)
        return ft / (self.pinion_face * self.gear_module * self.lewis_y_pinion)

    @property
    def max_torque_frac(self) -> float:
        """Servo torque limit (fraction of stall) that keeps the pinion at its allowable bending stress, rounded
        down to the servo's torque-limit register step (0.1 % of stall)."""
        stall = self.servo.stall_kgcm * 9.80665 / 100
        frac = self.gear_allow_mpa * self.pinion_face * self.gear_module * self.lewis_y_pinion \
            * (self.gear_module * self.pinion_teeth / 2 / 1000) / stall
        return min(1.0, math.floor(frac * 1000.0) / 1000.0)


SHOULDER = ShoulderSpec()

# firmware torque cap of the forearm's tendon servos (STS3215 reg 48/16 = 500/1000): the tendon tension at the
# cap stays >= 1.5x under what the crimped Dyneema holds (written by motion/feetech.Bus.configure_tendons)
TENDON_TORQUE_FRAC = 0.50
