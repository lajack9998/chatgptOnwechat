"""CadQuery parts of the desk edition's human hand (desk/hand.py has the design and the frames).

Reused from the hand edition unchanged: the three index phalanges, both magnetic-skin pads, nails and pad
molds, and the thenar cover.  Made for the desk: the palm (dorsal cover + palmar tray with the thumb's CMC
fork), the index MCP yoke without the abduction lever (locked), the thumb (metacarpal + proximal phalanx in one
print), the thumb's distal phalanx with lock-dowel holes, and the two tendon spools.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List, Tuple

import cadquery as cq
import numpy as np

from ..cad import hand_parts as H
from ..cad import palm as PL
from ..cad.lib import BIG, box, cyl_x, cyl_y, cyl_z, place, rod, rrect_loft, union_all
from ..model import params as P
from ..model.kinematics import ry, rz, tr
from . import hand as HD
from . import params as D

WALL = 2.4
SPLIT_Z = -0.8                 # dorsal cover / palmar tray (through the middle of both servos)
CLR = 0.2
M2_TAP, M2_CLR, M2_HEAD = 1.7, 2.3, 4.2
LOCK_D = 1.55                  # 1.5 mm steel lock dowels (printed hole, ream 1.5)
SPOOL = dict(r=HD.SPOOL_R, flange_r=6.5, hub_r=5.5, bottom=0.5, groove_w=1.3, flange_t=1.0)
# line anchors: each loop end runs through a Ø1.0 chord hole across the hub (axis along z, x = +-SPOOL_ANCHOR_X,
# at height SPOOL_ANCHOR_Y above the spline bore) and is stopped by a knot on the hole's +z (dorsal) end.  Both
# ends of each hole open on a flat spot face (|z| >= SPOOL_SPOT_Z: no knife edge where a hole breaks out of the
# round hub; the knot seats on it) at the bottom of a pocket SPOOL_POCKET tall under the lower flange.  The line
# reaches the hole's -z end down a notch in the lower flange that stays on the pocket's side of the face
# (z <= -SPOOL_SPOT_Z), so the hole's upper edge, where the line turns 90 deg into it, is backed by the hub and
# the whole flange (>= 1.26 mm measured on the mesh, at the 0.3 mm 45 deg break on that edge).  Walls: >= 0.97 mm to the hub skin (at the spot
# face), 1.08 mm to the spline bore's rim, 1.55 mm to the horn-screw hole, the bend edge's backing
# (desk.analysis spool_walls)
SPOOL_ANCHOR_X = 3.2
SPOOL_SPOT_Z = 2.9             # wall from hole to skin at the spot face: sqrt(5.5^2 - 2.9^2) - (3.2 + 0.5) = 0.97 mm
SPOOL_ANCHOR_Y = 5.3
SPOOL_ANCHOR_R = 0.5
SPOOL_POCKET = (3.8, 1.9)      # knot pocket: floor height (y) and inner wall (|x|); roof = the lower flange (y 6.3)
SPOOL_EDGE_BREAK = 0.3         # 45 deg break on the hole's upper edge at its -z (line) end


# ----------------------------------------------------------------------------- shapes in the palm frame
def _inner() -> cq.Workplane:
    """The palm's cavity: the outer palm shape (cad.palm.outer_shape stations) shrunk by the wall."""
    w = WALL
    st = [(12.0 + 4.0, 56.0 - 2 * w, 34.0 - 2 * w, 0.0), (35.0, 72.0 - 2 * w, 33.0 - 2 * w, -0.5),
          (60.0, 82.0 - 2 * w, 32.0 - 2 * w, -1.0), (80.0, 86.0 - 2 * w, 31.0 - 2 * w, -1.5),
          (93.0 - w - 1.0, 80.0 - 2 * w, 26.0 - 2 * w, -1.5)]
    return rrect_loft(st, n=4.0)


def _servo_local(clr: float = CLR) -> Dict[str, cq.Workplane]:
    """SCS0009 envelope in its servo frame (x along L, y = shaft up, origin on the case top at the shaft)."""
    L, W, Hh = P.SCS0009.body
    return {"case": box(-L / 2 - clr, L / 2 + clr, -Hh - clr, clr, -W / 2 - clr, W / 2 + clr),
            "ears": box(-HD.EAR_SPAN / 2 - clr, HD.EAR_SPAN / 2 + clr, -HD.EAR_BELOW_TOP - HD.EAR_T - clr,
                        -HD.EAR_BELOW_TOP + clr, -W / 2 - clr, W / 2 + clr)}


def _drive_T(d: "HD.Drive") -> np.ndarray:
    return d.frame


def drive_pocket(d: "HD.Drive") -> cq.Workplane:
    """Pocket for one drive (palm frame): case, ears (captured front and back: the servo cannot slide along its
    shaft), spool clearance, and a cable slot at the case bottom."""
    L, W, Hh = P.SCS0009.body
    s = _servo_local()
    cx = d.case_cx
    pk = place(s["case"], tr(cx, 0, 0)).union(place(s["ears"], tr(cx, 0, 0)))
    pk = pk.union(cyl_y(SPOOL["flange_r"] + 1.0, 0.0, HD.SPOOL_STACK + 2.6))
    pk = pk.union(box(cx - 3.0, cx + 3.0, -Hh - 4.0, -Hh + 0.5, -2.0, 2.0))          # servo cable out of the case bottom
    return place(pk, _drive_T(d))


def drive_cradle(d: "HD.Drive") -> cq.Workplane:
    """Solid around the pocket (clipped to the palm later): carries the servo between the two shells."""
    L, W, Hh = P.SCS0009.body
    cx = d.case_cx
    c = box(cx - HD.EAR_SPAN / 2 - 1.6, cx + HD.EAR_SPAN / 2 + 1.6, -Hh - 1.6, -HD.EAR_BELOW_TOP + 1.6, -W / 2 - 2.0, W / 2 + 2.0)
    return place(c, _drive_T(d))


def yoke_pocket() -> List[cq.Workplane]:
    """MCP yoke envelope (abduction locked at 0) + the proximal phalanx's flexion sweep + hinge and lock pins
    (as cad.palm.finger_pockets does for the hand edition's passive fingers)."""
    s = HD.INDEX
    jm = s.joints[0]
    a = s.abd_offset
    wy = s.yoke_w + 1.0
    env = box(-(a + 7.0), jm.R + 3.0, -(wy / 2 + 0.8), wy / 2 + 0.8, -(PL.YOKE_HZ / 2 + 0.7), PL.YOKE_HZ / 2 + 0.7)
    sweep = PL.flex_sweep(jm.R, s.segments[0].h0, s.segments[0].w0 + 1.0, jm.lo, jm.hi)
    T = HD.finger_frame()
    out = [place(env, T), place(sweep, T)]
    B = HD.FK.base()
    c, ax = B[:3, 3], B[:3, 2]
    out.append(rod(c - ax * 40, c + ax * 40, P.PIN_HOLE_PRESS / 2))
    lock = (B @ tr(a) @ np.array([-(a + 4.0), s.yoke_w / 2 - 3.0, 0, 1]))[:3]
    out.append(rod(lock - ax * 40, lock + ax * 40, 1.05))
    return out


def yoke_seat() -> cq.Workplane:
    """Solid block around the yoke envelope (clipped to the palm): the palm's knuckle."""
    s = HD.INDEX
    jm = s.joints[0]
    a = s.abd_offset
    wy = s.yoke_w + 1.0
    # +-(wy/2 + 4.3): past the flex-sweep cut's +-11.5 mm (with only +-3.5 the shells kept 0.75 mm knuckle fins
    # between the two).  The sweep cut itself is a union of boxes at 12 deg steps (cad/palm.flex_sweep): its
    # teeth still leave a few thin bits in the PETG shells (0.44-0.69 mm, docs/DESK.md) - none carries load
    return place(box(-(a + 7.0) - 3.0, jm.R + 1.0, -(wy / 2 + 4.3), wy / 2 + 4.3, -BIG, BIG), HD.finger_frame())


# ----------------------------------------------------------------------------- thumb
def _lock_point(R_lock: float, angle: float) -> Tuple[float, float]:
    """(x, z) of a lock dowel at radius R_lock behind a joint axis (in the parent frame), seen in the child frame
    after the child turned by `angle` deg of flexion."""
    p = ry(-angle)[:3, :3] @ np.array([-R_lock, 0.0, 0.0])
    return float(p[0]), float(p[2])


def _lock_holes_child(t: float, R_lock: float, angle: float, depth: float = 2.0) -> cq.Workplane:
    """Blind lock-dowel holes into both side faces of a child tongue (width t), in the child frame."""
    x, z = _lock_point(R_lock, angle)
    return cyl_y(LOCK_D / 2, t / 2 - depth, BIG, x=x, z=z).union(cyl_y(LOCK_D / 2, -BIG, -(t / 2 - depth), x=x, z=z))


def _lock_holes_parent(xj: float, w_fork: float, R_lock: float) -> cq.Workplane:
    """Through holes in both fork plates of a parent joint at x = xj, R_lock behind the axis."""
    return cyl_y(LOCK_D / 2, -w_fork, w_fork, x=xj - R_lock, z=0.0)


CMC_LOCK_R = 6.5               # CMC tongue R 10, groove at y = 0: dowels at r 6.5 into the side faces
IP_LOCK_R = 4.6                # IP tongue R 6.6, groove (r 5.0) at y = 0: dowels at r 4.6


def thumb_one_piece() -> cq.Workplane:
    """Thumb metacarpal + proximal phalanx in one print (metacarpal frame), at the fixed MCP angle; lock-dowel
    holes into the CMC tongue (the palm's CMC fork holds it) and through the IP fork plates."""
    T = HD.THUMB
    _, fl, mcp, ip = HD.THUMB_POSE
    mc = H.thumb_segment(0).solid
    pp = place(H.thumb_segment(1).solid, tr(T.segments[0].L) @ ry(mcp))
    jm = T.joints[0]
    th = mc.union(pp).union(cyl_y(jm.R + P.RADIAL_GAP, -T.segments[0].w1 / 2, T.segments[0].w1 / 2, x=T.segments[0].L))   # MCP fused
    th = th.cut(_lock_holes_child(T.cmc_t, CMC_LOCK_R, fl))
    th = th.cut(place(_lock_holes_parent(T.segments[1].L, T.segments[1].w1 + 4, IP_LOCK_R), tr(T.segments[0].L) @ ry(mcp)))
    return th


def thumb_distal() -> cq.Workplane:
    T = HD.THUMB
    ip = HD.THUMB_POSE[3]
    return H.thumb_segment(2).solid.cut(_lock_holes_child(T.joints[1].t, IP_LOCK_R, ip))


def cmc_fork() -> cq.Workplane:
    """The hand edition's CMC yoke, locked at the pinch abduction and fused into the palmar tray (palm frame),
    with lock-dowel holes through its fork plates."""
    T0 = HD.thumb_frames()[0]
    y = H.cmc_yoke()
    y = y.cut(_lock_holes_parent(0.0, HD.THUMB.segments[0].w0 + 6, CMC_LOCK_R))
    return place(y, T0)


def cmc_bridge() -> cq.Workplane:
    """Solid web from the palm's palmar wall to the CMC fork."""
    T0 = HD.thumb_frames()[0]
    c, inside = _bridge_ends()
    a = HD.THUMB.abd_offset
    back = (T0 @ np.array([-a, 0, 0, 1.0]))[:3]
    return rod(back, inside, 9.0).union(rod(c, inside, 7.0))


def _bridge_ends():
    T0 = HD.thumb_frames()[0]
    a = HD.THUMB.abd_offset
    back = (T0 @ np.array([-a, 0, 0, 1.0]))[:3]
    return T0[:3, 3], np.array([back[0] + 4.0, back[1] - 8.0, -6.0])


# ----------------------------------------------------------------------------- index yoke
def index_yoke() -> cq.Workplane:
    """The hand edition's MCP yoke for a passive finger (lock hole, no abduction lever), with the tendon slot
    opened to +-7.2 mm and run through to 1 mm behind the joint axis, so the MCP loop strands (z +-5.8 at the
    groove, 0.5 mm line) pass the yoke with ~0.95 mm clearance all the way into the groove (the hinge dowel
    sockets now open into the slot: 3.3 mm of engagement, do not press a dowel in past flush)."""
    y = H.mcp_yoke(HD.INDEX)
    a = HD.INDEX.abd_offset
    return y.cut(box(-(a + 8.0), -1.0, -3.2, 3.2, -7.2, 7.2))


# ----------------------------------------------------------------------------- spool
def spool() -> cq.Workplane:
    """Tendon spool on the SCS0009 output spline (servo frame: y up from the case top).  One groove of radius
    SPOOL_R at y = SPOOL_STACK; the loop wraps 1.5 turns.  Each of its two ends leaves the groove down through
    a notch in the lower flange on the -z side, enters a Ø1.0 chord hole through the hub there (axis along
    z, x = +-SPOOL_ANCHOR_X, above the spline bore) and comes out on the +z (dorsal) side, where a stopper knot
    (two overhands stacked, set with a drop of thin CA, 1.6-1.9 mm: it cannot pull through the 1 mm hole) holds
    it in a pocket 2.55 mm tall (floor 1.5 mm, roof 1.05 mm from the hole axis) and open to the outside; the knot
    stays inside the flange radius.  Rigging (desk/DESK.md): both ends are threaded on the bench, before the
    servo goes into the palm (the -z ends are not reachable once it is in); then, with the joint and the servo at
    their calibration angles and the dorsal cover off (the palm splits through the spool, both knot ends face
    up), the first end is knotted and the second pulled taut with pliers and knotted against the spot face with
    an awl in the knot (the bead-stringer's way: the knot lands where the awl holds it); tails cut to 1 mm.  The
    line is pre-stretched before it is cut (2 kg for 24 h) to take out most of its creep; a loop that later goes
    slack is re-rigged with new line (both ends sit on one spool, so no servo angle can take up its slack).  No
    screws or crimps in the spool: the hub (Ø11) has 2.3 mm between the bore and the flange, too little for a
    screw clamp with sound walls.  The bore (4.6 mm, under the spline) is pressed onto the servo's spline with the
    spool warmed to 130-140 C in an oven (below PA12's ~178 C melting point; the steel spline forms its own
    teeth), and an M2 x 8 pan screw into the servo shaft holds it on axially (head pocket Ø4.4)."""
    s = SPOOL
    yg = HD.SPOOL_STACK
    y0 = s["bottom"]
    yf0 = yg - s["groove_w"] / 2 - s["flange_t"]
    yf1 = yg + s["groove_w"] / 2 + s["flange_t"]
    sp = cyl_y(s["hub_r"], y0, yf0).union(cyl_y(s["flange_r"], yf0, yf0 + s["flange_t"]))
    sp = sp.union(cyl_y(s["r"] - 0.25, yf0 + s["flange_t"] - 0.01, yg + s["groove_w"] / 2 + 0.01))
    sp = sp.union(cyl_y(s["flange_r"], yg + s["groove_w"] / 2, yf1))
    sp = sp.cut(cyl_y(2.3, y0 - 1, y0 + 3.5))                         # spline bore, pressed on hot (forms the teeth)
    sp = sp.cut(cyl_y(1.15, y0 - 1, yf1 + 1))                         # M2 horn screw
    sp = sp.cut(cyl_y(2.2, yf1 - 1.6, yf1 + 1))                       # screw head (M2 pan, Ø3.8-4.0, + clearance)
    py, px = SPOOL_POCKET
    for sx in (SPOOL_ANCHOR_X, -SPOOL_ANCHOR_X):
        sg = 1.0 if sx > 0 else -1.0
        sp = sp.cut(cyl_z(SPOOL_ANCHOR_R, -10, 10, x=sx, y=SPOOL_ANCHOR_Y))   # chord hole for the line end
        for z0, z1 in ((SPOOL_SPOT_Z, 10.0), (-10.0, -SPOOL_SPOT_Z)):         # spot faces / knot pockets at both
            xa, xb = sorted((sg * px, sg * (s["hub_r"] + 0.5)))               # ends, out through the skin (no
            sp = sp.cut(box(xa, xb, py, yf0, z0, z1))                         # rib) and up to the flange
        # notch through the lower flange over the -z pocket, on the pocket's side of the face only: the line drops
        # from the groove through it and turns into the hole under the flange's full thickness.  Radial sides
        # (they meet the flange rim square: no feathered strip), aimed 0.6 mm past the face, clipped at the face
        ang = math.degrees(math.atan2(-(SPOOL_SPOT_Z + 0.6), sx))
        notch = box(3.9, s["flange_r"] + 1.0, yf0 - 0.05, yf0 + s["flange_t"] + 0.01, -0.6, 0.6)
        notch = notch.rotate((0, 0, 0), (0, 1, 0), -ang).intersect(
            box(-10, 10, yf0 - 0.1, yf0 + s["flange_t"] + 0.1, -10, -SPOOL_SPOT_Z))
        sp = sp.cut(notch)
        # 45 deg break on the hole's upper edge at the -z face, where the line bends into the hole: everything on
        # the face side of a 45 deg plane through the edge, above the hole axis, across the hole's width (down to
        # the axis, so no sliver is left between the round hole and the flat break)
        e, R, Y, zf = SPOOL_EDGE_BREAK, SPOOL_ANCHOR_R, SPOOL_ANCHOR_Y, -SPOOL_SPOT_Z
        yt = Y + R
        tri = (cq.Workplane("YZ", origin=(sx - R, 0, 0))
               .polyline([(Y, zf + e + R), (yt + e + 0.1, zf - 0.1), (Y, zf - 0.1)]).close()
               .extrude(2 * R))
        sp = sp.cut(tri)
    return sp


# ----------------------------------------------------------------------------- palm
# wrist hub: a disc screwed to the J5 horn first (4 x M2 x 8 at PCD 14, heads on its open face, so a driver
# reaches them), then the palm slides over it and is held by 3 radial M2 x 6 through the wrist boss into
# heat-set inserts in the disc's rim - every screw is driven from outside
HUB_R = 14.4                   # disc radius (recess in the boss: + 0.2 mm)
HUB_T = 6.0                    # disc thickness: from the horn face to the palm (x 7 .. 13)
BOSS_R = 19.0                  # wrist boss around the recess (the radial screws' heads seat 2.2 mm into it)
# radial screws at +z (dorsal cover), -z (palmar tray) and 30 deg (dorsal cover, off the split plane): the third
# keeps the palm from rocking about the line through the first two; all three drivers' paths are clear
# (desk.analysis.screw_access)
HUB_SCREW_ANGLES = (90.0, 270.0, 30.0)


def _hub_axis_x() -> float:
    return -HD.PALM_X + HUB_T / 2


def wrist_hub() -> cq.Workplane:
    """The disc between the J5 horn and the palm (palm frame), with the boss that stands on the horn: 4 counterbored
    M3 x 6 into the horn's threads (3.5 mm under the head + the 2.5 mm horn), a centre hole clearing the horn screw,
    and 3 radial M2 x 3 heat-set insert holes in the rim."""
    x0 = -HD.PALM_X
    d = cyl_x(HUB_R, x0, x0 + HUB_T).union(cyl_x(D.BOSS_R, x0 - D.BOSS, x0 + 0.01))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        y, z = 7.0 * math.cos(a), 7.0 * math.sin(a)
        d = d.cut(cyl_x(1.7, x0 - 2, x0 + HUB_T + 1, y=y, z=z))
        d = d.cut(cyl_x(3.1, x0 + 2.5, x0 + HUB_T + 1, y=y, z=z))
    d = d.cut(cyl_x(3.2, x0 - 2, x0 + HUB_T + 1))
    for a in HUB_SCREW_ANGLES:
        d = d.cut(_radial(1.6, HUB_R - 4.0, HUB_R + 1.0, a))
    return d


def _hub_dir(a: float) -> np.ndarray:
    """Radial direction of a hub screw at angle a (deg) about the J5 axis (palm x): 0 = +y, 90 = +z."""
    return np.array([0.0, math.cos(math.radians(a)), math.sin(math.radians(a))])


def _radial(r: float, r0: float, r1: float, a: float) -> cq.Workplane:
    """Cylinder of radius r along the hub screw direction at angle a, from radius r0 to r1 off the J5 axis."""
    c = np.array([_hub_axis_x(), 0.0, 0.0])
    u = _hub_dir(a)
    return rod(c + r0 * u, c + r1 * u, r)


def _hub_holes() -> List[cq.Workplane]:
    """The recess the wrist hub sits in, and the 2 radial M2 clearance holes + head counterbores through the
    wrist boss (from its outer face: reachable with the hand on the arm)."""
    x0 = -HD.PALM_X
    out = [cyl_x(HUB_R + 0.2, x0 - 1, x0 + HUB_T + 0.2)]
    for a in HUB_SCREW_ANGLES:
        out.append(_radial(M2_CLR / 2, HUB_R - 0.5, BOSS_R + 30.0, a))
        out.append(_radial(M2_HEAD / 2, BOSS_R - 2.2, BOSS_R + 30.0, a))
    return out


def cmc_joint_cuts() -> List[cq.Workplane]:
    """What the CMC bridge must not fill (palm frame): the thumb tongue's slot between the fork plates (tongue
    R 10 x 9 + the joint gaps), the joint pin hole through to the outside, and the lock-dowel holes."""
    from ..cad.hand_parts import G, RG
    T0 = HD.thumb_frames()[0]
    R, t = P.THUMB.cmc_R, P.THUMB.cmc_t
    slot = cyl_y(R + RG + 0.3, -(t / 2 + G), t / 2 + G)
    pin = cyl_y(P.PIN_HOLE_PRESS / 2, -BIG, BIG)
    lock = _lock_holes_parent(0.0, BIG, CMC_LOCK_R)
    # the thumb touch board's 5 wires: they leave the metacarpal's wire groove (-y flank, from 13 mm past the
    # joint) and pass outside the -y fork plate into a 2.8 mm channel that enters the bridge beside the plate
    # and runs into the palm cavity, >= 2.4 mm of wall from the tongue slot, the pin and the lock dowels
    a, b, inside = thumb_wire_path()
    ch = rod(a, b, 1.4).union(rod(b, inside, 1.4)).union(cq.Workplane().sphere(1.4).translate(tuple(b)))
    return [place(slot, T0), place(pin, T0), place(lock, T0), ch]


def thumb_wire_path():
    """Mouth (in the air beside the -y CMC fork plate), bend and cavity end of the thumb wire channel (palm frame)."""
    T0 = HD.thumb_frames()[0]
    wy = P.THUMB.segments[0].w0 + 2.0
    W = lambda p: (T0 @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    _, inside = _bridge_ends()
    return W((6.0, -(wy / 2 + 1.0), -5.0)), W((-15.0, -8.0, -6.0)), inside


@lru_cache(maxsize=1)
def palm_body() -> cq.Workplane:
    outer = PL.outer_shape()
    x_face = -HD.PALM_X
    body = outer.union(cyl_x(BOSS_R, x_face, 13.0))                   # wrist boss around the hub on the J5 horn
    body = body.cut(_inner())
    feats = [drive_cradle(d) for d in HD.DRIVES] + [yoke_seat()]
    body = body.union(union_all(feats).intersect(outer))
    body = body.union(cmc_bridge()).union(cmc_fork())
    body = body.union(union_all([cyl_z(3.4, -BIG, BIG, x=x, y=y) for x, y in SCREWS]).intersect(outer))
    cuts = [drive_pocket(d) for d in HD.DRIVES] + yoke_pocket() + _hub_holes() + cmc_joint_cuts()
    cuts.append(cyl_x(3.0, x_face + 4.0, 20.0, y=-20.0, z=-1.0))     # servo + touch-board cables out at the wrist
    for c in cuts:
        body = body.cut(c)
    # strand passages: from each spool straight to the joint (the loops run in the cavity; this clears the knuckle seat)
    for d in HD.DRIVES:
        Ff = HD.finger_frame()
        body = body.cut(place(box(d.x_spool, -4.0, d.groove_y - 1.6, d.groove_y + 1.6, -7.2, 7.2), Ff))
    return PL.keep_largest(body, "desk_palm")


# M2 screws joining the two shells: pillars (r 3.4) at points clear of every pocket (found by a grid search
# over the palm), spread around the palm; desk.analysis.screw_access checks every driver path
SCREWS: Tuple[Tuple[float, float], ...] = ((20.0, 23.0), (23.0, -25.0), (56.0, 33.0), (62.0, -34.0), (86.0, 2.0), (86.0, -28.0))
# the screws under the thumb are driven from the dorsal side (into inserts in the palmar tray), so the shells
# open with the thumb left in place (desk.analysis checks every screw's driver path)
SCREWS_FROM_DORSAL = ((20.0, 23.0), (56.0, 33.0))


def screw_sites() -> Tuple[Tuple[float, float], ...]:
    return SCREWS


def palm_halves() -> Tuple[cq.Workplane, cq.Workplane]:
    b = palm_body()
    up = b.intersect(box(-BIG, BIG, -BIG, BIG, SPLIT_Z, BIG))
    dn = b.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, SPLIT_Z))
    for (x, y) in screw_sites():
        if (x, y) in SCREWS_FROM_DORSAL:
            # M2 x 6 from the dorsal cover into an M2 x 3 heat-set insert in the palmar tray
            dn = dn.cut(cyl_z(1.6, SPLIT_Z - 4.5, SPLIT_Z + 1, x=x, y=y))
            up = up.cut(cyl_z(1.15, SPLIT_Z - 1, SPLIT_Z + 3.5, x=x, y=y)).cut(cyl_z(2.1, SPLIT_Z + 3.0, BIG, x=x, y=y))
            continue
        # M2 x 6 from the palmar tray into M2 x 3 heat-set inserts (3.2 mm holes) in the dorsal cover
        up = up.cut(cyl_z(1.6, SPLIT_Z - 1, SPLIT_Z + 4.5, x=x, y=y))
        dn = dn.cut(cyl_z(1.15, SPLIT_Z - 3.5, SPLIT_Z + 1, x=x, y=y)).cut(cyl_z(2.1, -BIG, SPLIT_Z - 3.0, x=x, y=y))
    return PL.keep_largest(up, "desk_palm_dorsal", FRAGMENTS), PL.keep_largest(dn, "desk_palm_palmar", FRAGMENTS)


FRAGMENTS: list = []


def parts() -> Dict[str, cq.Workplane]:
    """Desk hand parts, each in its own frame (as assembled by desk.build.hand_items)."""
    up, dn = palm_halves()
    di = HD.INDEX.segments[2]
    dt = HD.THUMB.segments[2]
    d = {
        "desk_palm_dorsal": up,
        "desk_palm_palmar": dn,
        "desk_index_yoke": index_yoke(),
        "desk_index_proximal": H.finger_segment(HD.INDEX, 0).solid,
        "desk_index_middle": H.finger_segment(HD.INDEX, 1).solid,
        "desk_index_distal": H.finger_segment(HD.INDEX, 2).solid,
        "desk_index_pad": H.fingertip_pad(di),
        "desk_index_nail": H.nail_plate(di),
        "desk_index_pad_mold": H.fingertip_mold(di, H.finger_segment(HD.INDEX, 2).solid),
        "desk_thumb": thumb_one_piece(),
        "desk_thumb_distal": thumb_distal(),
        "desk_thumb_pad": H.fingertip_pad(dt),
        "desk_thumb_nail": H.nail_plate(dt),
        "desk_thumb_pad_mold": H.fingertip_mold(dt, thumb_distal()),
        "desk_spool": spool(),
        "desk_wrist_hub": wrist_hub(),
    }
    return d
