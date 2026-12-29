"""Charging hardware and the kinematics of plugging / unplugging it with the right hand.

Hardware (off the shelf + two printed parts):
  * a round magnetic USB-C cable (the kind sold as "magnetic charging cable, round head"): a small
    magnetic tip stays in the phone's USB-C port, the cable head (8 mm round magnet face, rotation free)
    snaps onto it from a few millimetres away and breaks away under a 2-4 N pull;
  * `charger_sleeve` (printed TPU): clamps on the cable head and gives it two grip flats 9 mm apart -
    the right hand picks it up with a thumb-index pad pinch, like a person holds a cable plug;
  * `charger_dock` (printed PETG): a cradle with a steel disc that holds the head by its magnet at a fixed
    place on the right stand base, so the hand always finds it at the same spot;
  * the TPU bumper has a cut-out over the port.

Plugging = pinch the head in the dock, lift it out (straight back along its axis), carry it to 15 mm in
front of the port with the axis lined up, advance until the magnet captures it (within ~3 mm and
~15 deg), open the pinch, withdraw.  Unplugging = pinch the head on the phone, pull straight back along
the port axis (break-away), carry it to the dock, release.  The phone's own charging indication (bolt,
toast) is what the eyes check afterwards, like a person does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from . import scene as SC
from .kinematics import FingerKin, HandKin, HandPose, ThumbKin, apply, rx, ry, rz, tr
from .params import BUMPER_WALL, FINGERS, PHONE, THUMB

# thumb-index pad pinch (right hand) found by a pad-opposition search on the CAD pad surface: the two pad
# surfaces 7.5 mm apart along the pinch axis (pinch_pads), inside the coupled thumb cone and index abduction
# limits; the index abducted 2.5 deg so that only the pads, not the rigid distal phalanges, meet
# the sleeve flats (analysis.life_checks charging/sleeve_vs_pinching_hand, charging/pads_squeeze_the_sleeve)
PINCH_THUMB = (17.4, 32.2, 3.4, -11.1)
PINCH_INDEX = (2.5, 58.5, 6.0)
PINCH_PAD_GAP = 7.5           # pad surface to pad surface along the pinch axis in the pinch pose ...
PINCH_GAP = 9.0               # ... on the sleeve flats: the silicone pads squeeze ~0.75 mm each
RELEASE_THUMB = (17.4, 20.0, 0.0, -11.1)    # thumb opened ~12 deg at the CMC: releases the sleeve

HEAD_D = 9.0                  # round magnetic head body diameter
HEAD_FACE_D = 8.0             # its magnet face
HEAD_L = 22.0                 # head body length behind the face (cable strain relief behind it)
# sleeve = grip flag (a plate PINCH_GAP thick that the pads pinch) + a tube clamping the head at the
# flag's far edge: the tube axis passes FLAG_REACH mm beyond the pinch point (in the plate's mid-plane)
# and the magnet face is HEAD_FWD mm ahead of that point along the (tilted) head axis
FLAG_REACH = 16.0
HEAD_FWD = 8.0
CAPTURE_MM = 3.0              # magnetic capture distance (face to tip) - ASSUMED for a typical round magnetic
                              # USB-C cable, not measured: measure yours (docs/ASSEMBLY.md) ...
CAPTURE_DEG = 15.0            # ... and angle
BREAKAWAY_N = 3.0
PULL_MM = 2.0                 # pull-back that breaks the magnetic joint
FLAG_BACK = 9.0               # the sleeve's flag reaches this far behind the pinch point (along w, see flag_frame_in_head)
FLAG_HALF_W = 7.0             # ... and this far to either side (along v)
PAD_MARGIN = 2.0              # the pads' contact patch (~3 mm across) must stay this far inside the flag's edge
DRAPE_N = 0.08                # weight of the free cable span hanging from the port (~0.3 m of a 25 g/m cable)

# port on the phone (phone frame: origin screen centre, +v up, +n out of the glass): bottom edge centre,
# mid-thickness; the magnetic tip sits flush with the bumper's outer face
PORT = np.array([0.0, -PHONE.body[1] / 2 - BUMPER_WALL, -PHONE.body[2] / 2])
PORT_OUT = np.array([0.0, -1.0, 0.0])         # outward port axis


def pinch_pose(wrist=(0.0, 0.0), thumb=PINCH_THUMB) -> HandPose:
    f = SC.FIST_POSE
    return HandPose(wrist=tuple(wrist), thumb=tuple(thumb), index=PINCH_INDEX, middle=f["middle"],
                    ring=f["ring"], little=f["little"])


def pinch_pads(hk: HandKin, pose: HandPose):
    """((thumb contact, normal), (index contact, normal), pinch axis a), world, where a flat flag squeezed between the two
    pads touches them: the flag lies across the pinch axis (the line through the two pulp reference points,
    kinematics.pad_offset), and each pad meets it with its lowest point along that axis (kinematics.pad_contact)
    - so the pad gap is (index contact - thumb contact) . a, the distance between the two pad surfaces along
    the axis (the contacts are offset sideways; checked against the CAD pad meshes in analysis.life_checks
    charging/pads_squeeze_the_sleeve and charging/sleeve_vs_pinching_hand)."""
    pt0, _ = hk.pad_world(pose, "thumb")
    pi0, _ = hk.pad_world(pose, "index")
    a = (pi0 - pt0) / np.linalg.norm(pi0 - pt0)
    return hk.pad_world(pose, "thumb", toward=a), hk.pad_world(pose, "index", toward=-a), a


def _pinch_in_palm() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pinch point, pinch axis (thumb -> index) and the distal reference direction, in the palm frame."""
    hk = HandKin("right")
    pose = pinch_pose()
    Pm = hk.palm_world(pose)
    Pi = np.linalg.inv(Pm)
    (pt, _), (pi, _), a = pinch_pads(hk, pose)
    pt, pi, a = apply(Pi, pt), apply(Pi, pi), Pi[:3, :3] @ a
    mid = (pt + pi) / 2
    # distal reference: from the palm centre toward the pinch point, made orthogonal to the pinch axis
    d = mid - np.array([50.0, 0.0, 0.0])
    e1 = d - a * (d @ a)
    e1 /= np.linalg.norm(e1)
    return mid, a, e1


_PINCH = _pinch_in_palm()


SLEEVE_TILT = 20.0           # bore of the sleeve tilted toward the pinch axis (design parameter, deg; with
                             # DOCK_PHI chosen for the most joint margin at the port and the dock)


def head_in_palm(phi_deg: float, tilt_deg: Optional[float] = None) -> np.ndarray:
    """Cable head frame in the palm frame: origin at the magnet face, z = head axis (toward the face).
    phi = grasp angle of the sleeve about the pinch axis (set when it is picked up); tilt = the sleeve's
    bore angle toward the pinch axis (fixed by the printed sleeve)."""
    mid, a, e1 = _PINCH
    e2 = np.cross(a, e1)
    c, s = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    w = c * e1 + s * e2
    t = math.radians(SLEEVE_TILT if tilt_deg is None else tilt_deg)
    z = math.cos(t) * w + math.sin(t) * a
    x = np.cross(np.cross(z, a), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    T[:3, 3] = mid + FLAG_REACH * w + HEAD_FWD * z
    return T


def pinch_axis_in_palm() -> np.ndarray:
    """Unit pinch axis (thumb pad -> index pad) in the palm frame."""
    return _PINCH[1].copy()


def flag_frame_in_head() -> np.ndarray:
    """The sleeve flag's frame in the head frame (cad.arm_parts.charger_sleeve): origin at the pinch point,
    x = w (in the flag plane, toward the magnet face), y = v (across), z = flag normal (the pinch axis)."""
    g = grip_point_in_head()
    a_h = head_in_palm(0.0)[:3, :3].T @ _PINCH[1]
    w = (np.array([0, 0, 1.0]) - math.sin(math.radians(SLEEVE_TILT)) * a_h) / math.cos(math.radians(SLEEVE_TILT))
    w /= np.linalg.norm(w)
    F = np.eye(4)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = w, np.cross(a_h, w), a_h, g
    return F


def pads_on_flag(T_palm_head: np.ndarray) -> Tuple[bool, float, float]:
    """Where the pinch point (between the pads) is on the sleeve's flag, for a grasp T_palm_head: (still on it
    with the pads' margin, w, v in mm from the flag's own pinch point)."""
    F = flag_frame_in_head()
    p = (np.linalg.inv(T_palm_head) @ np.r_[_PINCH[0], 1.0])[:3]
    d = F[:3, :3].T @ (p - F[:3, 3])
    w, v = float(d[0]), float(d[1])
    on = (-FLAG_BACK + PAD_MARGIN <= w <= FLAG_REACH - PAD_MARGIN) and abs(v) <= FLAG_HALF_W - PAD_MARGIN
    return on, w, v


def grip_point_in_head() -> np.ndarray:
    """The pinch point (between the pads) in the head frame: a fixed point of the printed sleeve."""
    H = head_in_palm(0.0)
    return (np.linalg.inv(H) @ np.r_[_PINCH[0], 1.0])[:3]


def right_palm(sc: SC.Scene, q4: Sequence[float], thumb=PINCH_THUMB) -> np.ndarray:
    hk = HandKin("right", SC.right_mount_q(sc, q4[0], q4[1]))
    return hk.palm_world(pinch_pose((q4[2], q4[3]), thumb))


def head_world(sc: SC.Scene, q4: Sequence[float], phi: float) -> np.ndarray:
    return right_palm(sc, q4) @ head_in_palm(phi)


def port_world(sc: SC.Scene, T_phone: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    T = sc.phone_world() if T_phone is None else T_phone
    return apply(T, PORT), T[:3, :3] @ PORT_OUT


# ----------------------------------------------------------------------------- clearance
def right_hand_points(sc: SC.Scene, q4: Sequence[float], thumb=PINCH_THUMB) -> np.ndarray:
    hk = HandKin("right", SC.right_mount_q(sc, q4[0], q4[1]))
    pose = pinch_pose((q4[2], q4[3]), thumb)
    Pm = hk.palm_world(pose)
    pts = [apply(Pm, p) for p in SC.PALM_PROBES]
    for d in ("thumb", "index", "middle", "ring", "little"):
        F = hk.digit_frames(d, pose.get(d), Pm)
        pts += [F[k][:3, 3] for k in range(1, len(F))]
    return np.array(pts)


_GRIP_CACHE: Dict[tuple, Dict[str, np.ndarray]] = {}


def left_hand_points(sc: SC.Scene) -> np.ndarray:
    """Holding hand (palm probes and digit joints) gripping the phone."""
    key = tuple(np.round(sc.phone_world()[:3, :].ravel(), 3))
    if key not in _GRIP_CACHE:
        _GRIP_CACHE[key] = SC.solve_grip(sc)
    g = _GRIP_CACHE[key]
    hk = sc.left()
    pose = HandPose(wrist=sc.left_wrist, thumb=SC.LEFT_THUMB_REST,
                    **{k: tuple(np.asarray(v.q, float)) for k, v in g.items() if k in ("index", "middle", "ring", "little")})
    Pm = hk.palm_world(pose)
    pts = [apply(Pm, p) for p in SC.PALM_PROBES]
    for d in ("thumb", "index", "middle", "ring", "little"):
        F = hk.digit_frames(d, pose.get(d), Pm)
        pts += [F[k][:3, 3] for k in range(1, len(F))]
    return np.array(pts)


def clearance_pen(sc: SC.Scene, q4: Sequence[float], left_pts: Optional[np.ndarray] = None,
                  r_hand: float = 9.0, r_left: float = 10.0, margin: float = 0.0) -> np.ndarray:
    """Penetrations (mm, >= 0) of the right hand (pinching) into the phone body and the left hand."""
    pts = right_hand_points(sc, q4)
    Ti = np.linalg.inv(sc.phone_world())
    loc = (Ti[:3, :3] @ pts.T).T + Ti[:3, 3]
    Wp, Hp, Tp = PHONE.body
    hx, hy = Wp / 2 + BUMPER_WALL, Hp / 2 + BUMPER_WALL
    # distance outside the phone box (z from back -Tp-1 to glass +0.6), minus the probe radius
    dx = np.maximum(np.abs(loc[:, 0]) - hx, 0)
    dy = np.maximum(np.abs(loc[:, 1]) - hy, 0)
    dz = np.maximum(np.maximum(loc[:, 2] - 0.6, (-Tp - 1.0) - loc[:, 2]), 0)
    dist = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    # the thumb and index tip segments hold the sleeve at the port: they may come within 2 mm
    r = np.full(len(pts), r_hand + margin)
    r[len(SC.PALM_PROBES):] = 7.0 + margin
    pen_phone = np.maximum(0.0, r - dist)
    L = left_pts if left_pts is not None else left_hand_points(sc)
    D = np.linalg.norm(pts[:, None, :] - L[None, :, :], axis=2)
    pen_left = np.maximum(0.0, (r[:, None] + r_left) - D).max(axis=1)
    return np.r_[pen_phone, pen_left]


# ----------------------------------------------------------------------------- IK
@dataclass
class HeadIK:
    q4: np.ndarray
    phi: float
    pos_err: float
    axis_err_deg: float
    clear_pen: float
    ok: bool


def limits4():
    lo, hi = SC.right_index_limits()
    return lo[:4], hi[:4]


def solve_head(sc: SC.Scene, target: np.ndarray, axis: np.ndarray, phi: Optional[float] = None,
               seeds: Sequence[Sequence[float]] = (), axis_tol: float = 10.0, tol_mm: float = 0.5,
               left_pts: Optional[np.ndarray] = None, axis_dead: Optional[float] = None,
               phi_seed: Optional[float] = None) -> HeadIK:
    """Place the head face at `target` with its axis along `axis` (unit, world).  phi free (pick-up) or
    fixed (the head is already in the hand).

    The axis is free within `axis_dead` deg (default half of axis_tol): enough to put a head in the hand onto
    the port or into the dock, which the magnet lines up.  To close the pinch on a head lying somewhere (dock
    or port) pass axis_dead=0 with phi free: four arm joints plus the grasp angle meet the face position and
    the axis exactly, so the sleeve's flag (23 mm behind the face) lies between the pads; a 5 deg axis slack
    alone would put it ~2 mm off."""
    lo, hi = limits4()
    axis = axis / np.linalg.norm(axis)
    L = left_pts if left_pts is not None else left_hand_points(sc)
    free_phi = phi is None
    lo_x = np.r_[lo, -180.0] if free_phi else lo
    hi_x = np.r_[hi, 180.0] if free_phi else hi

    dead = 0.5 * axis_tol if axis_dead is None else axis_dead

    def unpack(x):
        return (x[:4], x[4]) if free_phi else (x, phi)

    def res(x):
        q4, ph = unpack(x)
        H = head_world(sc, q4, ph)
        r = list(H[:3, 3] - target)
        ang = math.degrees(math.acos(np.clip(H[:3, 2] @ axis, -1, 1)))
        r.append(0.5 * max(0.0, ang - dead))
        r.extend(list(0.5 * clearance_pen(sc, q4, L, margin=3.0)))     # keep a 3 mm safety margin
        r.extend(list(0.01 * (np.asarray(q4) - np.array([0, 0, 10.0, 0]))))
        return np.array(r)

    best = None
    base = [np.zeros(4), np.array([0, 0, 30.0, 0]), np.array([10.0, 10, 20, 10]), np.array([-10.0, -10, 0, -10]),
            np.array([-20.0, 15, 40, 15]), np.array([20.0, -15, -20, -10])]
    starts = [np.asarray(s, float) for s in seeds] + base
    phis = ([phi_seed] if phi_seed is not None else []) + [0.0, 90.0, -90.0, 180.0] if free_phi else [phi]
    for s in starts:
        for p0 in phis:
            x0 = np.r_[np.clip(s, lo + 1e-6, hi - 1e-6), p0] if free_phi else np.clip(s, lo + 1e-6, hi - 1e-6)
            sol = least_squares(res, x0, bounds=(lo_x, hi_x), max_nfev=300)
            q4, ph = unpack(sol.x)
            H = head_world(sc, q4, ph)
            e = float(np.linalg.norm(H[:3, 3] - target))
            ang = math.degrees(math.acos(np.clip(H[:3, 2] @ axis, -1, 1)))
            pen = float(np.max(clearance_pen(sc, q4, L)))
            cand = HeadIK(np.asarray(q4, float), float(ph), e, ang, pen, e <= tol_mm and ang <= axis_tol and pen <= 0.5)
            k = (not cand.ok, e + 0.05 * ang + pen)
            if best is None or k < (not best.ok, best.pos_err + 0.05 * best.axis_err_deg + best.clear_pen):
                best = cand
            if cand.ok:
                return best
    return best


def plug_approach(sc: SC.Scene, standoff: float = 15.0, T_phone: Optional[np.ndarray] = None):
    """Head targets for plugging: (pre-insert point standoff mm out of the port, seated point), axis into
    the port."""
    p, out = port_world(sc, T_phone)
    return p + standoff * out, p, -out


# ----------------------------------------------------------------------------- dock
# Cable head pose in the dock (world frame of the workcell, mm).  Position and axis chosen by a posture
# search: the dock is 115 mm under the phone, >= 8 mm clear of both hands, and the head lies with its face
# 18 deg above horizontal against the dock's steel disc (the magnet holds it, 3 N >> head + cable drag).
# SLEEVE_TILT and DOCK_PHI re-solved together for the pinch pose above: port (seated, pre-insert) and dock
# (seated, pre) all reached, axis within the 5 deg dead band (the magnet captures <= 15), and every arm joint
# >= 16 deg inside its limits.  The round head's turn about its own axis in the dock (where its sleeve flag
# points) is the one an exact pinch on the docked head gives (solve_head, grasp angle free, axis exact:
# phi -99.8 deg), so the hand finds the flag where it left it.
DOCK_PHI = -103.0
DOCK_HEAD = np.array([[0.8773, -0.1770, 0.4461, -16.7],
                      [0.4784, 0.2475, -0.8426, 95.8],
                      [0.0387, 0.9526, 0.3018, 45.9],
                      [0.0, 0.0, 0.0, 1.0]])


def _orthonormal(T: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(T[:3, :3])
    out = T.copy()
    out[:3, :3] = U @ Vt
    return out


DOCK_HEAD = _orthonormal(DOCK_HEAD)
DOCK_PULL = 15.0              # the head is lifted out of the dock cup along its axis by this much


def dock_targets():
    """(pre-grasp point = head pulled DOCK_PULL mm back out of the cup, seated point, axis into the cup)."""
    p, z = DOCK_HEAD[:3, 3], DOCK_HEAD[:3, 2]
    return p - DOCK_PULL * z, p, z
