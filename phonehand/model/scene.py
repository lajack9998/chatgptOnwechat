"""Workcell layout: left hand holds the phone, left thumb or right index operates it, eyes watch.

World frame W = table: origin on the table top below the phone, +z up, +y towards the eyes/viewer.
Phone frame Ph: origin at screen centre, +u right, +v up the screen, +n out of the screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .kinematics import (D2R, MIRROR, FingerKin, HandKin, HandPose, ThumbKin, apply, rx, ry, rz,
                         solve_pad_ik, tr)
from .params import EYES, FINGERS, GRIP, PHONE, THUMB, WRIST

PHONE_TILT = 35.0          # screen tilted up from horizontal (deg), like a phone held in front of the chest
STAND_HINGE_Z = 12.0 + 150.0 + 22.0   # base socket floor + column + ball-head centre height
HINGE_IN_FOREARM = np.array([-225.0, 0.0, -32.0 - 26.0])   # 40 mm ball centre under the saddle (ventral face)
HINGE_IN_FOREARM_DORSAL = np.array([-225.0, 0.0, 33.0 + 26.0])  # saddle on the cover (supinated arm)
FLIP_X = rx(180.0)
MAX_NECK_TILT = 70.0                   # ball-head slot allows the saddle neck to tilt this far


def phone_to_canon_palm() -> np.ndarray:
    """Phone coords -> canonical right holding-palm coords (x = cx-u, y = cy+v, z = zs-n)."""
    return np.array([[-1, 0, 0, GRIP.cx], [0, 1, 0, GRIP.cy], [0, 0, -1, GRIP.z_screen], [0, 0, 0, 1.0]])


def phone_to_left_palm() -> np.ndarray:
    F = np.diag([-1.0, 1.0, 1.0, 1.0])            # (u,v,n) -> (-u,v,n): mirrored use of the canonical grip
    return MIRROR @ phone_to_canon_palm() @ F


def forearm_from_hinge(hinge_w: np.ndarray, yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Forearm frame in the world for a lockable ball-head stand centred at hinge_w (ventral saddle)."""
    return tr(*hinge_w) @ rz(yaw) @ ry(-pitch) @ rx(roll) @ tr(*(-HINGE_IN_FOREARM))


SHOULDER_YAW = (-45.0, 45.0)          # powered right shoulder (STS3215 + 3:1 spur stage each)
SHOULDER_PITCH = (-35.0, 35.0)
SADDLE_TOP = 36.0                      # shoulder saddle plate top above the pitch axis
RIGHT_ROLL = 0.0                       # fixed roll adapter angle (wedge) between saddle and forearm
WEDGE_MID = 4.0 + 30.0 * np.tan(np.radians(abs(RIGHT_ROLL)))   # mid thickness of the roll wedge


def right_forearm(pivot_w: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """pivot (pitch axis centre, on the yaw axis) -> saddle -> roll wedge -> forearm ventral face."""
    return (tr(*pivot_w) @ rz(yaw) @ ry(-pitch) @ tr(0, 0, SADDLE_TOP + WEDGE_MID) @ rx(roll)
            @ tr(225.0, 0.0, 32.0))


def saddle_frame(F: np.ndarray, face: str) -> np.ndarray:
    """Saddle frame in the world (saddle modelled for the ventral face; dorsal = flipped about x)."""
    return F if face == "ventral" else F @ FLIP_X


def ball_centre(F: np.ndarray, face: str) -> np.ndarray:
    return apply(saddle_frame(F, face), HINGE_IN_FOREARM)


def neck_tilt(F: np.ndarray, face: str = "ventral") -> float:
    """Angle between the saddle neck and the world -z (deg); 0 = neck straight down to the column."""
    S = saddle_frame(F, face)
    return float(np.degrees(np.arccos(np.clip(S[2, 2], -1, 1))))


@dataclass
class Scene:
    phone_h: float = 0.0                       # screen-centre height (solved so the left stand fits)
    left_wrist: Tuple[float, float] = (0.0, 0.0)
    left_mount: np.ndarray = field(default_factory=lambda: np.eye(4))
    left_face: str = "dorsal"            # supinated holding arm: stand saddle on the forearm cover
    right_face: str = "ventral"
    right_mount: np.ndarray = field(default_factory=lambda: np.eye(4))
    right_cfg: Tuple[float, ...] = (0, 0, 0, 0, 0)   # ball x, y, yaw, pitch, roll

    # ---------------------------------------------------------------- frames
    left_wrist_offset: Tuple[float, float] = (0.0, 0.0)   # cooperative re-orientation by the holding wrist

    def nominal_phone_world(self) -> np.ndarray:
        """Viewer sits on the +y side: screen faces +y/up, phone top points away (-y) and up."""
        return tr(0, 0, self.phone_h) @ rz(180.0) @ rx(PHONE_TILT)

    def phone_world(self) -> np.ndarray:
        if self.left_wrist_offset == (0.0, 0.0):
            return self.nominal_phone_world()
        fl = self.left_wrist[0] + self.left_wrist_offset[0]
        dv = self.left_wrist[1] + self.left_wrist_offset[1]
        palm = self.left_mount @ HandKin("left").palm_in_forearm(fl, dv)
        return palm @ phone_to_left_palm()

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
        return HandKin("left", self.left_mount)

    def right(self) -> HandKin:
        return HandKin("right", self.right_mount)


def _forearm_for_palm(palm_w: np.ndarray, side: str, flex: float, dev: float) -> np.ndarray:
    hk = HandKin(side)
    return palm_w @ np.linalg.inv(hk.palm_in_forearm(flex, dev))


@lru_cache(maxsize=1)
def build_scene() -> Scene:
    """Solve the layout: left wrist angles s.t. the forearm has no roll (stand has yaw+pitch only)
    and the elbow is below/behind the hand; then the phone height that puts the left stand hinge at
    the fixed stand height; then the right arm stand pose that maximises index-finger screen reach."""
    sc = Scene(phone_h=200.0)
    best = None
    for flex in np.arange(WRIST.flex_lo, WRIST.flex_hi + 0.1, 2.5):
        for dev in np.arange(WRIST.dev_lo, WRIST.dev_hi + 0.1, 2.5):
            F = _forearm_for_palm(sc.left_palm_world(), "left", flex, dev)
            down = -F[2, 0]                                  # forearm x rising towards the hand
            if neck_tilt(F, "dorsal") > MAX_NECK_TILT or not (0.15 < down < 0.8):
                continue
            score = abs(flex) / 90 + abs(dev) / 60 + abs(down - 0.45) + neck_tilt(F, "dorsal") / 180
            if best is None or score < best[0]:
                best = (score, flex, dev, F)
    if best is None:
        raise RuntimeError("no stand-compatible left wrist pose")
    _, flex, dev, F = best
    hinge = ball_centre(F, "dorsal")
    sc.phone_h = 200.0 + (STAND_HINGE_Z - hinge[2])
    sc.left_wrist = (float(flex), float(dev))
    sc.left_mount = _forearm_for_palm(sc.left_palm_world(), "left", flex, dev)
    sc.right_cfg = RIGHT_STAND
    hx, hy, hz, yaw, pitch, roll = RIGHT_STAND
    sc.right_mount = right_forearm(np.array([hx, hy, hz]), yaw, pitch, roll)
    return sc


# Right stand pose (hinge x, y in the table frame, yaw, pitch) found by analysis/reach.py
RIGHT_STAND = (-267.0, 203.8, 180.9, -27.5, -5.5, RIGHT_ROLL)   # pivot x, y, z, yaw, pitch, roll

FIST_POSE = {"thumb": (10.0, 20.0, 30.0, 30.0), "middle": (0.0, 85.0, 100.0),
             "ring": (0.0, 85.0, 100.0), "little": (0.0, 85.0, 100.0)}


def right_mount_q(sc: Scene, sh_yaw: float, sh_pitch: float) -> np.ndarray:
    hx, hy, hz, yaw, pitch, roll = sc.right_cfg
    return right_forearm(np.array([hx, hy, hz]), yaw + sh_yaw, pitch + sh_pitch, roll)


def right_index_fk(sc: Scene, q: Sequence[float]):
    """q = (shoulder yaw, shoulder pitch, wrist flex, wrist dev, index abd, mcp, pip) -> pad (world)."""
    hk = HandKin("right", right_mount_q(sc, q[0], q[1]))
    pose = HandPose(wrist=(q[2], q[3]), index=(q[4], q[5], q[6]))
    return hk.pad_world(pose, "index")


def right_index_limits():
    f = FINGERS["index"]
    j = f.joints
    lo = np.array([SHOULDER_YAW[0], SHOULDER_PITCH[0], WRIST.flex_lo, WRIST.dev_lo, f.abd_lo, j[0].lo, j[1].lo])
    hi = np.array([SHOULDER_YAW[1], SHOULDER_PITCH[1], WRIST.flex_hi, WRIST.dev_hi, f.abd_hi, j[0].hi, j[1].hi])
    return lo, hi


PALM_PROBES = [(x, y, z) for x in (15.0, 50.0, 85.0) for y in (-36.0, 0.0, 36.0) for z in (-17.0, 17.0)]
CLEAR_PALM = 12.0      # palm / fist must stay this far above the glass where it overlaps the phone
CLEAR_DIGIT = 2.0      # non-contact digit segments


def _above_glass(sc: Scene, pts: np.ndarray, clear: float) -> np.ndarray:
    """Penalty per point: how far it intrudes below `clear` mm above the screen, if over the phone."""
    Pinv = np.linalg.inv(sc.phone_world())
    loc = (Pinv[:3, :3] @ pts.T).T + Pinv[:3, 3]
    Wp, Hp, _ = PHONE.body
    over = (np.abs(loc[:, 0]) < Wp / 2 + 15) & (np.abs(loc[:, 1]) < Hp / 2 + 15) & (loc[:, 2] > -40)
    return np.where(over, np.maximum(0.0, clear - loc[:, 2]), 0.0)


def right_clearance(sc: Scene, q: Sequence[float]) -> np.ndarray:
    hk = HandKin("right", right_mount_q(sc, q[0], q[1]))
    pose = HandPose(wrist=(q[2], q[3]), index=(q[4], q[5], q[6]), **FIST_POSE)
    Pm = hk.palm_world(pose)
    pts = [apply(Pm, p) for p in PALM_PROBES]
    for d in ("thumb", "middle", "ring", "little"):
        F = hk.digit_frames(d, pose.get(d), Pm)
        pts += [F[2][:3, 3], F[3][:3, 3], F[4][:3, 3]]
    F = hk.digit_frames("index", pose.index, Pm)
    idx = [F[1][:3, 3], F[2][:3, 3]]
    pen = np.r_[_above_glass(sc, np.array(pts), CLEAR_PALM), _above_glass(sc, np.array(idx), 6.0)]
    return pen


def left_thumb_clearance(sc: Scene, q: Sequence[float]) -> np.ndarray:
    hk = sc.left()
    pose = HandPose(wrist=sc.left_wrist, thumb=tuple(q))
    F = hk.digit_frames("thumb", q, hk.palm_world(pose))
    pts = np.array([F[1][:3, 3], F[2][:3, 3], apply(F[1], (P_MC_MID, 0, 0))])
    return _above_glass(sc, pts, CLEAR_DIGIT + 6.0)


P_MC_MID = 0.5 * THUMB.segments[0].L


def left_thumb_fk(sc: Scene, q: Sequence[float]):
    hk = sc.left()
    pose = HandPose(wrist=sc.left_wrist, thumb=tuple(q))      # thumb FK relative to the phone is offset-free
    return hk.pad_world(pose, "thumb")


def grip_finger_targets(sc: Scene) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Contact target on the phone's far long edge for each holding finger (world, outward normal)."""
    out = {}
    Wp, Hp, Tp = PHONE.body
    hk = sc.left()
    P = sc.left_palm_world()
    for name in ("index", "middle", "ring", "little"):
        v = FINGERS[name].mcp_pos[1] - GRIP.cy               # canonical palm y = cy + v (mirror keeps v)
        v = float(np.clip(v, -Hp / 2 + 8, Hp / 2 - 8))
        pt = sc.screen_point(+Wp / 2, v, -Tp / 2)           # far edge for the left hand is +u
        n = sc.phone_world()[:3, 0]                          # edge outward normal (+u)
        out[name] = (pt, n)
    return out


def solve_grip(sc: Scene) -> Dict[str, np.ndarray]:
    hk = sc.left()
    res = {}
    for name, (pt, n) in grip_finger_targets(sc).items():
        fk_ = hk.fingers[name]
        lo, hi = fk_.limits

        vhat = sc.phone_world()[:3, 1]

        def f(q, name=name, pt=pt, vhat=vhat):
            # the contact may slide along the edge (v is free): project out the v component
            p, nn = hk.pad_world(HandPose(wrist=sc.left_wrist), name, q)
            return p - ((p - pt) @ vhat) * vhat, nn
        target = pt - n * 0.5                       # 0.5 mm pad pre-compression
        r = solve_pad_ik(f, np.array([0.0, 40.0, 80.0]), lo, hi, target, n, max_normal_deg=50,
                         seeds=[np.array([0, 20, 60]), np.array([0, 60, 90]), np.array([0, 10, 100])], tol_mm=2.0)
        r.contact = hk.pad_world(HandPose(wrist=sc.left_wrist), name, r.q)[0]
        res[name] = r
    return res
