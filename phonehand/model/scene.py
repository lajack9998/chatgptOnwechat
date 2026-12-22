"""Workcell layout: left hand holds the phone, left thumb or right index operates it, eyes watch.

World frame W = table: origin on the table top below the phone, +z up, +y towards the eyes/viewer.
Phone frame Ph: origin at screen centre, +u right, +v up the screen, +n out of the screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .kinematics import (D2R, MIRROR, FingerKin, HandKin, HandPose, IKResult, ThumbKin, apply, rx, ry, rz,
                         solve_pad_ik, tr)
from .params import BUMPER_WALL, EYES, FINGERS, GRIP, PHONE, THUMB, WRIST

PHONE_TILT = 35.0          # screen tilted up from horizontal (deg), like a phone held in front of the chest
PHONE_H = 208.4            # screen-centre height above the table (eyes / right arm layout)
MAX_LEFT_ROLL = 40.0       # largest fixed forearm roll wedge on the left shoulder
FLIP_X = rx(180.0)


def phone_to_canon_palm() -> np.ndarray:
    """Phone coords -> canonical right holding-palm coords (x = cx-u, y = cy+v, z = zs-n)."""
    return np.array([[-1, 0, 0, GRIP.cx], [0, 1, 0, GRIP.cy], [0, 0, -1, GRIP.z_screen], [0, 0, 0, 1.0]])


def phone_to_left_palm() -> np.ndarray:
    F = np.diag([-1.0, 1.0, 1.0, 1.0])            # (u,v,n) -> (-u,v,n): mirrored use of the canonical grip
    return MIRROR @ phone_to_canon_palm() @ F


SHOULDER_YAW = (-45.0, 45.0)          # powered shoulders (STS3215 + 3:1 spur stage each, both arms)
SHOULDER_PITCH = (-35.0, 22.5)        # right arm: the saddle meets the turret beyond +25 (analysis/shoulder_fit.py)
LEFT_SHOULDER_YAW = (-20.0, 20.0)     # holding arm: postural sway, re-orientation and tap bracing only
LEFT_SHOULDER_PITCH = (-18.0, 20.0)     # lower end: gravity spring at its rated extension
SADDLE_TOP = 36.0                      # shoulder saddle plate top above the pitch axis
RIGHT_ROLL = -28.5                      # fixed roll adapter angle (wedge) between saddle and forearm
WEDGE_MID = 4.0 + 30.0 * np.tan(np.radians(abs(RIGHT_ROLL)))   # mid thickness of the roll wedge


def right_forearm(pivot_w: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """pivot (pitch axis centre, on the yaw axis) -> saddle -> roll wedge -> forearm ventral face."""
    return (tr(*pivot_w) @ rz(yaw) @ ry(-pitch) @ tr(0, 0, SADDLE_TOP + wedge_mid(roll)) @ rx(roll)
            @ tr(225.0, 0.0, 32.0))


# ----------------------------------------------------------------------------- left (holding) arm
# The holding arm hangs in free space like a human's: the same powered 2-DOF shoulder module as the
# right arm (yaw about the vertical column, pitch), saddle on the dorsal cover of the semi-supinated
# forearm through a fixed roll wedge.  The shoulder and wrist servos make the slow postural sway, the
# piezo stacks in the wrist transmission the physiological tremor (motion/hold.py).
LEFT_FACE_Z = 33.0                     # dorsal cover face above the forearm axis


def wedge_mid(roll: float) -> float:
    return 4.0 + 30.0 * np.tan(np.radians(abs(roll)))


def shoulder_plate(pivot_w, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Top of the roll wedge (saddle plate frame) for a shoulder at pivot_w."""
    return tr(*pivot_w) @ rz(yaw) @ ry(-pitch) @ tr(0, 0, SADDLE_TOP + wedge_mid(roll)) @ rx(roll)


def left_forearm(pivot_w, yaw: float, pitch: float, roll: float) -> np.ndarray:
    return shoulder_plate(pivot_w, yaw, pitch, roll) @ tr(225.0, 0.0, LEFT_FACE_Z) @ FLIP_X


def left_cfg_for_forearm(F: np.ndarray) -> Tuple[float, ...]:
    """(pivot x, y, z, yaw, pitch, roll) of the left shoulder that carries forearm F at zero joint angles."""
    M = F @ FLIP_X @ tr(-225.0, 0.0, -LEFT_FACE_Z)
    R = M[:3, :3]
    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    pitch = float(np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))))
    roll = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
    Rzy = (rz(yaw) @ ry(-pitch))[:3, :3]
    p = M[:3, 3] - Rzy @ np.array([0.0, 0.0, SADDLE_TOP + wedge_mid(roll)])
    return (float(p[0]), float(p[1]), float(p[2]), yaw, pitch, roll)




@dataclass
class Scene:
    phone_h: float = 0.0                       # screen-centre height (solved so the left stand fits)
    left_wrist: Tuple[float, float] = (0.0, 0.0)
    left_mount: np.ndarray = field(default_factory=lambda: np.eye(4))
    left_face: str = "dorsal"            # semi-supinated holding arm: shoulder saddle on the forearm cover
    right_face: str = "ventral"
    right_mount: np.ndarray = field(default_factory=lambda: np.eye(4))
    right_cfg: Tuple[float, ...] = (0, 0, 0, 0, 0)   # ball x, y, yaw, pitch, roll

    # ---------------------------------------------------------------- frames
    left_wrist_offset: Tuple[float, float] = (0.0, 0.0)   # cooperative re-orientation by the holding wrist
    left_cfg: Tuple[float, ...] = (0, 0, 0, 0, 0, 0)      # left shoulder pivot x, y, z, yaw, pitch, roll
    left_shoulder: Tuple[float, float] = (0.0, 0.0)       # left shoulder joint angles (yaw, pitch)

    def nominal_phone_world(self) -> np.ndarray:
        """Viewer sits on the +y side: screen faces +y/up, phone top points away (-y) and up."""
        return tr(0, 0, self.phone_h) @ rz(180.0) @ rx(PHONE_TILT)

    phone_override: Optional[np.ndarray] = None            # measured phone pose (vision) replaces the model
    # where the eyes saw the tapping hand against the phone vs where the joints and the phone estimate put
    # it (phone frame, mm): the hands' clearance is checked for the hand where it really is
    right_shift: Optional[np.ndarray] = None
    # where (phone frame, mm) the eyes measured right_shift: the shift holds there, and the error of the phone
    # estimate's orientation grows with the distance from there (right_clearance); None: the index fingertip
    shift_at: Optional[np.ndarray] = None
    # planning margin per mm from the measured fingertip (right_clearance); None: LEVER_ERR, 0: the plain margin
    lever_err: Optional[float] = None

    def with_phone(self, T_world_phone: np.ndarray) -> "Scene":
        import copy
        sc = copy.copy(self)
        sc.phone_override = np.asarray(T_world_phone, float)
        return sc

    def phone_world(self) -> np.ndarray:
        if self.phone_override is not None:
            return self.phone_override
        if self.left_wrist_offset == (0.0, 0.0) and self.left_shoulder == (0.0, 0.0):
            return self.nominal_phone_world()
        fl = self.left_wrist[0] + self.left_wrist_offset[0]
        dv = self.left_wrist[1] + self.left_wrist_offset[1]
        palm = self.left_mount_now() @ HandKin("left").palm_in_forearm(fl, dv)
        return palm @ phone_to_left_palm()

    def left_mount_now(self) -> np.ndarray:
        """Left forearm frame at the current shoulder angles."""
        if self.left_shoulder == (0.0, 0.0):
            return self.left_mount
        px, py, pz, yaw, pitch, roll = self.left_cfg
        return left_forearm((px, py, pz), yaw + self.left_shoulder[0], pitch + self.left_shoulder[1], roll)

    def with_left_pose(self, shoulder: Tuple[float, float], wrist_off: Tuple[float, float]) -> "Scene":
        """Holding-arm pose (shoulder yaw/pitch, wrist offsets): the phone moves with the hand."""
        import copy
        sc = copy.copy(self)
        sc.left_shoulder = (float(shoulder[0]), float(shoulder[1]))
        sc.left_wrist_offset = (float(wrist_off[0]), float(wrist_off[1]))
        return sc

    def screen_point(self, u: float, v: float, n: float = 0.0) -> np.ndarray:
        return apply(self.phone_world(), (u, v, n))

    def screen_normal(self) -> np.ndarray:
        return self.phone_world()[:3, 2]

    def left_palm_world(self) -> np.ndarray:
        return self.phone_world() @ np.linalg.inv(phone_to_left_palm())

    def with_left_offset(self, off: Tuple[float, float]) -> "Scene":
        import copy
        sc = copy.copy(self)
        sc.left_wrist_offset = (float(off[0]), float(off[1]))
        return sc

    def eye_world(self) -> np.ndarray:
        """Cyclopean eye point: on the screen normal through the upper screen third, view_dist away."""
        return self.screen_point(0.0, 15.0, EYES.view_dist)

    def left(self) -> HandKin:
        return HandKin("left", self.left_mount_now())

    def right(self) -> HandKin:
        return HandKin("right", self.right_mount)


def _forearm_for_palm(palm_w: np.ndarray, side: str, flex: float, dev: float) -> np.ndarray:
    hk = HandKin(side)
    return palm_w @ np.linalg.inv(hk.palm_in_forearm(flex, dev))


@lru_cache(maxsize=1)
def build_scene() -> Scene:
    """Solve the layout: a relaxed left wrist with the elbow below/behind the hand and a modest
    forearm roll (fixed wedge on the left shoulder; the forearm stays semi-supinated as a human's does
    when reading a phone); the left shoulder pivot follows; then the right arm stand pose."""
    sc = Scene(phone_h=PHONE_H)
    best = None
    for flex in np.arange(WRIST.flex_lo, WRIST.flex_hi + 0.1, 2.5):
        for dev in np.arange(WRIST.dev_lo, WRIST.dev_hi + 0.1, 2.5):
            F = _forearm_for_palm(sc.left_palm_world(), "left", flex, dev)
            down = -F[2, 0]                                  # forearm x rising towards the hand
            roll = left_cfg_for_forearm(F)[5]
            if abs(roll) > MAX_LEFT_ROLL or not (0.15 < down < 0.8):
                continue
            score = abs(flex) / 90 + abs(dev) / 60 + abs(down - 0.45) + abs(roll) / 180
            if best is None or score < best[0]:
                best = (score, flex, dev, F)
    if best is None:
        raise RuntimeError("no left-shoulder-compatible wrist pose")
    _, flex, dev, F = best
    sc.left_wrist = (float(flex), float(dev))
    sc.left_mount = _forearm_for_palm(sc.left_palm_world(), "left", flex, dev)
    sc.left_cfg = left_cfg_for_forearm(sc.left_mount)
    sc.right_cfg = RIGHT_STAND
    hx, hy, hz, yaw, pitch, roll = RIGHT_STAND
    sc.right_mount = right_forearm(np.array([hx, hy, hz]), yaw, pitch, roll)
    return sc


RIGHT_STAND = (-328.0, 193.4, 170.3, -10.8, -6.9, RIGHT_ROLL)   # pivot x, y, z, yaw, pitch, roll (analysis/placement.py)

# pointing fist: the thumb wraps across the front of the curled middle/ring fingers (pad on their middle
# phalanges), as in a person tapping with the index; it stays inside the fist envelope, clear of the glass and
# of the holding hand behind the phone (searched over the motor-map postures, >= 17 mm axis distance to the
# other digits)
FIST_POSE = {"thumb": (55.0, 10.0, 45.0, 20.0), "middle": (0.0, 85.0, 100.0),
             "ring": (0.0, 85.0, 100.0), "little": (0.0, 85.0, 100.0)}


def nominal_phone_key() -> np.ndarray:
    """Identifies the nominal phone placement of the workcell (cache keys of derived maps)."""
    return np.r_[np.asarray(PHONE.body, float), np.asarray(PHONE.screen, float),
                 build_scene().nominal_phone_world()[:3, :].ravel()]


def right_mount_q(sc: Scene, sh_yaw: float, sh_pitch: float) -> np.ndarray:
    hx, hy, hz, yaw, pitch, roll = sc.right_cfg
    return right_forearm(np.array([hx, hy, hz]), yaw + sh_yaw, pitch + sh_pitch, roll)


def right_index_fk(sc: Scene, q: Sequence[float]):
    """q = (shoulder yaw, shoulder pitch, wrist flex, wrist dev, index abd, mcp, pip) -> pad (world)."""
    hk = HandKin("right", right_mount_q(sc, q[0], q[1]))
    pose = HandPose(wrist=(q[2], q[3]), index=(q[4], q[5], q[6]))
    return hk.pad_world(pose, "index", toward=-sc.screen_normal())    # the pad's lowest point toward the glass


def right_index_limits():
    f = FINGERS["index"]
    j = f.joints
    lo = np.array([SHOULDER_YAW[0], SHOULDER_PITCH[0], WRIST.flex_lo, WRIST.dev_lo, f.abd_lo, j[0].lo, j[1].lo])
    hi = np.array([SHOULDER_YAW[1], SHOULDER_PITCH[1], WRIST.flex_hi, WRIST.dev_hi, f.abd_hi, j[0].hi, j[1].hi])
    return lo, hi


PALM_PROBES = [(x, y, z) for x in (15.0, 50.0, 85.0) for y in (-36.0, 0.0, 36.0) for z in (-17.0, 17.0)]
CLEAR_PALM = 14.5      # palm / fist joint points must stay this far above the glass where they overlap the phone
                       # (curled digits: joint axes, FIST_FLESH of flesh around them), i.e. >= 14.5 - CONT_MARGIN
                       # - 6.5 = 5.5 mm of skin gap as planned; measured in the 8-world closed-loop run (sim/robot
                       # _monitor_clearance, with pose and zero errors) the smallest skin gap is 6.6 mm
CLEAR_DIGIT = 2.0      # non-contact digit segments


def _above_glass(sc: Scene, pts: np.ndarray, clear: float, depth: float = 40.0) -> np.ndarray:
    """Penalty per point: how far it intrudes below `clear` mm from the phone's glass face, if it is over the
    phone (within `depth` mm behind the glass; the tapping hand uses an unlimited depth: behind the phone is
    the holding hand).  Beside the phone the distance counts from the glass's edge, so the penalty falls off
    continuously to zero `clear` mm out from the edge (no step at an arbitrary halo boundary)."""
    Pinv = np.linalg.inv(sc.phone_world())
    loc = (Pinv[:3, :3] @ pts.T).T + Pinv[:3, 3]
    Wp, Hp, _ = PHONE.body
    dl = np.hypot(np.maximum(np.abs(loc[:, 0]) - Wp / 2, 0.0), np.maximum(np.abs(loc[:, 1]) - Hp / 2, 0.0))
    inside = dl <= 0.0
    dist = np.where(inside, loc[:, 2], np.hypot(dl, np.maximum(loc[:, 2], 0.0)))
    return np.where(loc[:, 2] > -depth, np.maximum(0.0, clear - dist), 0.0)


# holding hand vs tapping hand: the holding hand's palm probes and digit joints (fixed to the phone: the grip
# does not slip) against the tapping hand's; radii are the flesh around each point (palm probes sit on the
# palm's surface, digit points on the joint axes: ~13 mm thick fingers, a 17 mm thick fist knuckle)
R_LEFT_PALM, R_LEFT_DIGIT = 3.0, 7.0
# the holding thumb while the other hand taps: laid along the phone's left side, clear of the screen (a
# person holding a phone in the left hand rests the thumb along the edge, out of the other finger's way)
LEFT_THUMB_REST = (-10.0, -20.0, -5.0, 80.0)
R_RIGHT_PALM, R_RIGHT_DIGIT = 3.0, 7.0
_LEFT_IN_PHONE = {}


def left_hand_in_phone() -> Tuple[np.ndarray, np.ndarray]:
    """Holding-hand points in the phone frame and their radii (from the nominal grip)."""
    if "pts" not in _LEFT_IN_PHONE:
        from .charger import left_hand_points
        sc = build_scene()
        L = left_hand_points(sc)
        Pinv = np.linalg.inv(sc.phone_world())
        _LEFT_IN_PHONE["pts"] = (Pinv[:3, :3] @ L.T).T + Pinv[:3, 3]
        r = np.full(len(L), R_LEFT_DIGIT)
        r[:len(PALM_PROBES)] = R_LEFT_PALM
        _LEFT_IN_PHONE["r"] = r
    return _LEFT_IN_PHONE["pts"], _LEFT_IN_PHONE["r"]


def hands_gap(sc: Scene, pts: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Per tapping-hand point: overlap (mm, >= 0) with the holding hand."""
    L, rl = left_hand_in_phone()
    P = sc.phone_world()
    Lw = (P[:3, :3] @ L.T).T + P[:3, 3]
    D = np.linalg.norm(pts[:, None, :] - Lw[None, :, :], axis=2)
    return np.maximum(0.0, (r[:, None] + rl[None, :]) - D).max(axis=1)


N_GLASS_TERMS = len(PALM_PROBES) + 12 + 2      # right_clearance: glass terms first, then hands, then abduction


HANDS_MARGIN = 3.0     # mm kept between the two hands' flesh when planning (the hand-held phone moves ~1-2 mm
                       # between looks); 0 to measure true contact (sim/robot.py)
HANDS_COMFORT = 1.5    # more than that, where a posture allows it (motion/planner.py ik): a press posture only
                       # just inside the margin is lost as soon as the eyes' re-aim moves it a mm or two
LEVER_ERR = 0.044      # mm of planning margin per mm from the measured fingertip (tan 2.5 deg; right_clearance)


def _right_points(sc: Scene, q: Sequence[float]):
    """Tapping hand: palm probes + the fist digits' joint points (pts), the index's proximal joints (idx), and
    the index frames."""
    hk = HandKin("right", right_mount_q(sc, q[0], q[1]))
    pose = HandPose(wrist=(q[2], q[3]), index=(q[4], q[5], q[6]), **FIST_POSE)
    Pm = hk.palm_world(pose)
    pts = [apply(Pm, p) for p in PALM_PROBES]
    for d in ("thumb", "middle", "ring", "little"):
        F = hk.digit_frames(d, pose.get(d), Pm)
        pts += [F[2][:3, 3], F[3][:3, 3], F[4][:3, 3]]
    F = hk.digit_frames("index", pose.index, Pm)
    return pts, [F[1][:3, 3], F[2][:3, 3]], F


FIST_FLESH = 6.5       # mm of flesh around a curled digit's joint point (13 mm thick fingers)


def right_fist_glass_gap(sc: Scene, q: Sequence[float]) -> Tuple[float, float, int]:
    """Measured (not a capped penalty): the tapping fist's skin gap to the glass where it is over the phone or
    near its edge - (palm surface gap, curled digits' skin gap = joint point height - FIST_FLESH, index of the
    nearest digit point: thumb, middle, ring, little x (MCP-PIP, PIP-DIP, tip))."""
    pts, _, _ = _right_points(sc, q)
    big = 1.0e4
    h = big - _above_glass(sc, np.array(pts), big, np.inf)        # distance to the glass (edge-aware), uncapped
    npb = len(PALM_PROBES)
    return float(h[:npb].min()), float(h[npb:].min() - FIST_FLESH), int(np.argmin(h[npb:]))


def right_clearance(sc: Scene, q: Sequence[float], hands_margin: float = HANDS_MARGIN, truth: bool = False) -> np.ndarray:
    """Penalties (mm, >= 0): fist / digits / index proximal segments too close to the glass (first
    N_GLASS_TERMS), the tapping hand within hands_margin of the holding hand, then the index abduction coupling.
    Planning (truth False) adds LEVER_ERR mm per mm of each point's distance from where the shift was measured
    (sc.shift_at; the index fingertip when unset): the
    eyes measure the fingertip (the shift right_shift corrects the believed hand there), but a point of the
    fist 50 mm away is also off by the rotation errors about it - the stereo phone orientation (~2.5 deg under
    calibration error) and the wrist servos' zero offsets - which once put the tucked thumb 4 mm nearer the
    holding fingers than believed.  The simulator's contact monitor passes truth=True and hands_margin=0: the flesh as it is."""
    pts, idx, F = _right_points(sc, q)
    allp = np.array(pts + idx)
    r = np.full(len(allp), R_RIGHT_DIGIT)
    r[:len(PALM_PROBES)] = R_RIGHT_PALM
    lev = 0.0 if truth else (LEVER_ERR if sc.lever_err is None else sc.lever_err)
    if lev:
        # about the point the shift was measured at (the hand may have moved far from it since, e.g. to park
        # beside the holding hand: once a 6.4 mm shift measured on the screen put the parked thumb 0.9 mm into
        # the holding fingers), else about the index fingertip
        c = F[-1][:3, 3] if sc.shift_at is None else apply(sc.phone_world(), sc.shift_at)
        r = r + lev * np.linalg.norm(allp - c, axis=1)
    hp = allp if sc.right_shift is None else allp + sc.phone_world()[:3, :3] @ np.asarray(sc.right_shift, float)
    pen = np.r_[_above_glass(sc, np.array(pts), CLEAR_PALM, np.inf), _above_glass(sc, np.array(idx), 6.0, np.inf),
                hands_gap(sc, hp, r + hands_margin),
                FingerKin(FINGERS["index"]).abd_excess((q[4], q[5], q[6]))]
    return pen


def left_thumb_clearance(sc: Scene, q: Sequence[float]) -> np.ndarray:
    hk = sc.left()
    pose = HandPose(wrist=sc.left_wrist, thumb=tuple(q))
    F = hk.digit_frames("thumb", q, hk.palm_world(pose))
    pts = np.array([F[1][:3, 3], F[2][:3, 3], apply(F[1], (P_MC_MID, 0, 0))])
    cone = max(0.0, q[1] - THUMB.cmc_flex_max(q[0]))             # CMC circumduction boundary
    return np.r_[_above_glass(sc, pts, CLEAR_DIGIT + 6.0), cone]


P_MC_MID = 0.5 * THUMB.segments[0].L


def left_thumb_fk(sc: Scene, q: Sequence[float]):
    hk = sc.left()
    pose = HandPose(wrist=sc.left_wrist, thumb=tuple(q))      # thumb FK relative to the phone is offset-free
    return hk.pad_world(pose, "thumb", toward=-sc.screen_normal())


def grip_finger_targets(sc: Scene) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Contact target on the phone's far long edge for each holding finger (world, outward normal)."""
    out = {}
    Wp, Hp, Tp = PHONE.body
    hk = sc.left()
    P = sc.left_palm_world()
    for name in ("index", "middle", "ring", "little"):
        v = FINGERS[name].mcp_pos[1] - GRIP.cy               # canonical palm y = cy + v (mirror keeps v)
        v = float(np.clip(v, -Hp / 2 + 8, Hp / 2 - 8))
        pt = sc.screen_point(+Wp / 2 + BUMPER_WALL, v, -Tp / 2 + GRIP_DEPTH.get(name, 0.0))   # far edge is +u
        n = sc.phone_world()[:3, 0]                          # edge outward normal (+u)
        out[name] = (pt, n)
    return out


# The grip (GRIP in model/params.py places the phone in the hand): the phone's back lies on the palm skin,
# its near long edge (-u, in its TPU bumper) against the thumb's root, and the index, middle and ring
# fingertips curl round the far edge (+u) and press it back toward the thumb root - a real three-sided hold,
# checked on the assembled meshes (analysis.checks grip_contacts_from_meshes / grip_checks).
# How far the pad's lowest point toward the edge (kinematics.pad_contact) presses into the edge surface, mm
# (default 0.5 of the 1.8 mm silicone pad): the index curls ~75 deg, where its distal shell is flush with the
# pad, so it presses only 0.3 mm (the shell then rests on the TPU bumper, not on the phone)
GRIP_PRECOMP: Dict[str, float] = {"index": 0.3}
# contact height across the edge thickness (+ toward the glass), mm
GRIP_DEPTH: Dict[str, float] = {}
# largest angle between a pad's normal and the edge normal (the pad-contact model covers tilts up to ~105 deg)
GRIP_MAX_NORMAL = {"index": 75.0, "middle": 100.0, "ring": 100.0}
# mm the contact may move across the edge face from its target (staying 1.5 mm off both faces): the curled
# fingers meet the edge at whatever height they reach
GRIP_SLIDE_T: Dict[str, Tuple[float, float]] = {"index": (-3.0, 2.5), "middle": (-3.0, 2.5), "ring": (-3.0, 2.5)}
# fingers that do not grip the edge, at a fixed pose: the little finger is too short to reach the far edge
# with its pad (it stays >= 3.6 mm off it while its middle phalanx is already inside the phone), and with the
# phone lying in the palm a scan of its flexion (10 deg steps) found no pose with the pad on the back and the
# rigid parts clear: it hangs just behind the phone (rigid parts 1.4 mm, pad 2.1 mm off) and holds nothing.
GRIP_REST = {"little": (0.0, -10.0, 60.0)}


def solve_grip(sc: Scene) -> Dict[str, np.ndarray]:
    hk = sc.left()
    res = {}
    for name, (pt, n) in grip_finger_targets(sc).items():
        if name in GRIP_REST:
            q = np.array(GRIP_REST[name], float)
            r = IKResult(q, 0.0, 0.0, True)
            r.contact = hk.pad_world(HandPose(wrist=sc.left_wrist), name, q, toward=sc.screen_normal())[0]   # onto the back
            r.bearing = False
            res[name] = r
            continue
        fk_ = hk.fingers[name]
        lo, hi = fk_.limits

        vhat = sc.phone_world()[:3, 1]

        Hp = PHONE.body[1]
        v_t = float((np.linalg.inv(sc.phone_world()) @ np.r_[pt, 1.0])[1])
        dv_lo, dv_hi = (-Hp / 2 + 8) - v_t, (Hp / 2 - 8) - v_t

        what = sc.screen_normal()
        Tp = PHONE.body[2]
        w_t = float((np.linalg.inv(sc.phone_world()) @ np.r_[pt, 1.0])[2])
        tl, th = GRIP_SLIDE_T.get(name, (0.0, 0.0))
        dw_lo, dw_hi = max(tl, -Tp + 1.5 - w_t), min(th, -1.5 - w_t)        # stay 1.5 mm off both faces

        def f(q, name=name, pt=pt, vhat=vhat, dv_lo=dv_lo, dv_hi=dv_hi, dw_lo=dw_lo, dw_hi=dw_hi):
            # the contact may slide along the straight part of the edge (not onto the rounded corners), and
            # across the edge face where GRIP_SLIDE_T allows: project out the components inside those bands
            p, nn = hk.pad_world(HandPose(wrist=sc.left_wrist), name, q, toward=-n)   # pressing into the edge
            p = p - float(np.clip((p - pt) @ vhat, dv_lo, dv_hi)) * vhat
            return p - float(np.clip((p - pt) @ what, dw_lo, dw_hi)) * what, nn
        target = pt - n * GRIP_PRECOMP.get(name, 0.5)     # pad pre-compression (mm)
        # the short little finger meets the edge with the side of its pad (as a human's does)
        r = solve_pad_ik(f, np.array([0.0, 40.0, 80.0]), lo, hi, target, n,
                         max_normal_deg=GRIP_MAX_NORMAL.get(name, 50.0),
                         extra=lambda q, fk_=fk_: [fk_.abd_excess(q)], extra_tol=0.05,
                         seeds=[np.array([0, 20, 60]), np.array([0, 60, 90]), np.array([0, 10, 100])], tol_mm=2.0)
        r.contact = hk.pad_world(HandPose(wrist=sc.left_wrist), name, r.q, toward=-n)[0]
        r.bearing = True
        res[name] = r
    return res
