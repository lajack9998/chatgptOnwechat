"""CadQuery parts of the desk edition.  All dimensions from desk.params; frames as in desk.kin.

Every link is modelled in its own frame: origin on its proximal joint axis, x along the link, y = joint axis,
z = "up" at zero angles.  The servo of the next joint sits in the link's distal end (shaft along y, case
centre SHAFT_OFF behind the axis), dropped in from below and held by a screwed lid; the next link's fork
cheeks straddle that end: one cheek is screwed to the servo horn (4 x M3 on the horn's PCD), the other turns on
an F684 flanged bearing over a shoulder screw (4 mm x 5, M3 thread) into a heat-set insert in the link wall.  Dark round caps
snap over both cheeks (they hide the screws, like the reference pictures).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import cadquery as cq
import numpy as np

from ..cad.lib import box, cyl_x, cyl_y, cyl_z, involute_gear, place, rod, union_all
from ..model import charger as CH
from ..model import params as P
from ..model import sts3215 as SV
from . import params as D
from .kin import rotx, roty, rotz, tr

A = D.ARM
CLR = 0.2                                     # servo pocket clearance per side
M2_TAP, M2_CLR, M2_HEAD = 1.7, 2.3, 4.2
M3_TAP, M3_CLR, M3_HEAD = 2.6, 3.4, 6.2
M3_INSERT = 4.0                               # M3 x 4 heat-set insert (OD ~4.5)
M4_CLR, M4_HEAD, M4_INSERT = 4.5, 8.0, 5.6


def _rbox(x0, x1, y0, y1, z0, z1, r):
    b = box(x0, x1, y0, y1, z0, z1)
    try:
        return b.edges("|X").fillet(r)
    except Exception:                              # noqa: BLE001
        return b


# ----------------------------------------------------------------------------- generic pieces
def _cone_y(r0: float, r1: float, y0: float, y1: float, x: float, z: float) -> cq.Workplane:
    """Cone along y, radius r0 at y0 to r1 at y1 (y1 > y0)."""
    return cq.Workplane(obj=cq.Solid.makeCone(r0, r1, y1 - y0, pnt=cq.Vector(x, y0, z), dir=cq.Vector(0, 1, 0)))


PK0, PK1 = SV.FAR + CLR, SV.NEAR + CLR        # servo pocket from the joint axis: toward the far end, toward the near end
PKW = SV.W / 2 + CLR
BULK = 5.6                                    # solid across the link behind the pocket: the inner lid screws stand in it
LID_X = (-PK0 - 2.4, PK1 + 2.0)               # lid screws, from the joint axis
WIRE_Y = -(D.LINK_IW - 1.6)                   # inner face of the wall over the plugs' wires (-22.4)


def servo_pocket() -> cq.Workplane:
    """Room for the servo in a link's distal end (joint axis = y through the origin, case toward -x), open toward
    -z: the servo goes in from there with its horn off and both cables plugged in."""
    y = lambda depth: D.HORN_Y - depth                                                # noqa: E731
    top, lo = PKW, -D.LINK_HH - 6
    p = box(-PK0, PK1, y(SV.REAR_TABS) - CLR, y(SV.TABS) + 0.15, lo, top)
    p = p.union(box(-SV.PLATE_A[1] - 1.0, 0, y(SV.TABS) - 1, y(SV.PLATE) + CLR, lo, SV.PLATE_HB + 0.4))     # label plate
    p = p.union(box(-SV.REAR_PLATE_A[1] - 1.0, -SV.REAR_PLATE_A[0] + 1.0, y(SV.REAR_PLATE) - CLR, y(SV.REAR_TABS) + 1,
                    lo, SV.REAR_PLATE_HB + 0.5))
    p = p.union(box(-3.3, 3.3, y(SV.POST) - 0.3, 0, lo, 0)).union(cyl_y(3.3, y(SV.POST) - 0.3, 0))           # rear post
    p = p.union(cyl_y(D.HORN_D / 2 + 1.0, 0, D.LINK_HW + 1))                                             # horn opening
    p = p.union(box(-3.4, 3.4, y(SV.TABS) - 1, D.LINK_HW + 1, lo, 0))                     # the bare spline passes here
    # the plugs, and behind them the wires turning toward the arm's base
    return p.union(box(-SV.PLUG_A[1] - 0.6, -SV.PLUG_A[0] + 0.6, WIRE_Y, y(SV.REAR_TABS) + 1, lo, SV.PLUG_HB + 0.5))


def servo_end(L: float, x_start: float) -> Tuple[cq.Workplane, cq.Workplane, cq.Workplane]:
    """Distal servo end of a link (x from x_start to the round end around (L, 0, 0)).

    Returns (shell, lid cutter, servo pocket) so callers can add their own proximal part first."""
    hw, iw, hh = D.LINK_HW, D.LINK_IW, D.LINK_HH
    outer = _rbox(x_start, L, -iw, hw, -hh, hh, 6.0).union(cyl_y(D.ROUND_R, -iw, hw, x=L))
    # the next link's boss slides over the end on its way to the horn: 0.7 mm deep track
    outer = outer.cut(box(L, L + 30, hw - 0.7, hw + 1, -D.BOSS_R - 0.4, D.BOSS_R + 0.4))
    # bearing side: M3 heat-set insert for the shoulder screw, whose shoulder ends on it
    outer = outer.cut(cyl_y(M3_INSERT / 2, -iw - 1, -iw + 5.8, x=L)).cut(cyl_y(2.5, -iw - 1, -iw + 0.4, x=L))
    pocket = servo_pocket().translate((L, 0, 0))
    lid_cut = box(L - PK0 - BULK, L + PK1 + 9.0, -iw - 1, hw + 1, -hh - 5, -PKW)
    return outer, lid_cut, pocket


def lid_holes(body: cq.Workplane, lid: cq.Workplane, L: float) -> Tuple[cq.Workplane, cq.Workplane]:
    """4 x M2 x 8 up into the link (tap holes in the body, clearance + head seat 1.6 mm deep in the lid)."""
    zt = -PKW
    for x, ys in ((L + LID_X[0], (-14.5, 17.0)), (L + LID_X[1], (-17.0, 17.0))):
        for y in ys:
            body = body.cut(cyl_z(M2_TAP / 2, zt - 0.1, zt + 7.5, x=x, y=y))
            lid = lid.cut(cyl_z(M2_CLR / 2, -D.LINK_HH - 6, zt + 0.1, x=x, y=y))
            lid = lid.cut(cyl_z(M2_HEAD / 2, -D.LINK_HH - 6, zt - 1.6, x=x, y=y))
    return body, lid


def case_screws(body: cq.Workplane, L: float) -> cq.Workplane:
    """2 x M2 x 6 self-tapping through the horn-side wall into the case's own front holes (upper pair)."""
    for a, b in SV.FRONT_HOLES:
        body = body.cut(cyl_y(M2_CLR / 2, 0, D.LINK_HW + 1, x=L - a, z=b))
        body = body.cut(cyl_y(M2_HEAD / 2, D.LINK_HW - 1.4, D.LINK_HW + 1, x=L - a, z=b))
    return body


def horn_boss_y(y0: float) -> cq.Workplane:
    """The boss under a cheek: from the horn's face to the cheek's inner face y0."""
    return cyl_y(D.BOSS_R, y0 - D.BOSS, y0 + 0.01)


def fork(x_bridge: float) -> cq.Workplane:
    """Proximal fork around the parent's joint axis at the origin: two cheeks + a bridge into the beam."""
    ci, co, r, hh = D.CHEEK_IN, D.CHEEK_OUT, D.CHEEK_R, D.LINK_HH
    parts = [horn_boss_y(ci)]
    for y0, y1 in ((ci, co), (-D.IDLER_OUT, -D.IDLER_IN)):
        parts.append(cyl_y(r, y0, y1).union(box(0, x_bridge + 8, y0, y1, -hh, hh)))
    parts.append(_rbox(x_bridge, x_bridge + 8, -D.IDLER_OUT, co, -hh, hh, 4.0))
    f = union_all(parts)
    # horn side (+y): 4 x M3 x 8 countersunk on the horn PCD (5 mm of plastic + the 2.5 mm horn), and room for the
    # horn's centre screw
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, z = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        f = f.cut(cyl_y(M3_CLR / 2, ci - 2, co + 1, x=x, z=z)).cut(_cone_y(M3_CLR / 2, M3_HEAD / 2, co - 1.5, co + 0.01, x, z))
    f = f.cut(cyl_y(3.2, ci - 2, co + 1))
    # bearing side (-y): F684 pocket from the inner face (its flange keeps it in), open outside for the screw's head
    bore, od, w, fod, ft = D.BRG
    ci, co = D.IDLER_IN, D.IDLER_OUT
    f = f.cut(cyl_y(od / 2 + 0.05, -co - 1, -ci + 0.1)).cut(cyl_y(fod / 2 + 0.1, -ci - ft, -ci + 0.1))
    # cap recesses on both outer faces (press-fit ring of the cap)
    for y0, y1 in ((D.CHEEK_OUT - 1.2, D.CHEEK_OUT + 1), (-co - 1, -co + 1.2)):
        f = f.cut(cyl_y(15.2, y0, y1).cut(cyl_y(12.8, y0 - 1, y1 + 1)))
    return f


def link(L: float, name: str, xb: float = D.ROUND_R + D.FORK_CLEAR) -> Dict[str, cq.Workplane]:
    """Upper arm / forearm: fork at the proximal axis, servo end at L, lid underneath.

    xb = where the fork's cheeks are bridged.  The forearm's cheeks run out to xb = U_LEN as a U-channel, so the
    upper arm (narrower than the gap between the cheeks) nests between them when the elbow folds deep."""
    outer, lid_cut, pocket = servo_end(L, xb)
    body = outer.union(fork(xb))
    x_bulk = L - PK0 - BULK
    long = x_bulk - xb > 14.0                      # room for a cavity between the bridge and the servo
    if long:
        body = body.cut(_rbox(xb + 6, x_bulk, WIRE_Y, D.LINK_HW - D.WALL, -D.LINK_HH + D.WALL, D.LINK_HH - D.WALL, 3.0))
        body = body.cut(cyl_z(4.5, -D.LINK_HH - 1, 0, x=xb + 14))        # both bus cables out under the bridge
    # wires from the plugs along the -y wall into the cavity (upper arm) or the U-channel (forearm)
    body = body.cut(box(x_bulk - 1 if long else xb - 9, L - SV.PLUG_A[0], WIRE_Y, WIRE_Y + 4.4, -SV.PLUG_HB, SV.PLUG_HB))
    body = body.cut(pocket)
    lid = outer.union(fork(xb)).intersect(lid_cut)
    if long:
        lid = lid.cut(cyl_z(4.5, -D.LINK_HH - 1, 0, x=xb + 14))
    lid = lid.cut(box(-1, xb - 0.01, -60, 60, -60, 60))
    body = case_screws(body.cut(lid_cut.cut(box(-1, xb, -60, 60, -60, 60))), L)
    body, lid = lid_holes(body, lid, L)
    return {name: body, name + "_lid": lid}


def joint_cap() -> cq.Workplane:
    """Dark round joint cap (modelled lying flat, ring down): 44 x 4 mm disc + press-fit ring into the cheek; the
    pocket in the middle clears the shoulder screw's head (7 x 3 mm) on the bearing side."""
    disc = cyl_z(D.CAP_D / 2, 0, D.CAP_T).edges(">Z").fillet(1.2)
    ring = cyl_z(15.0, -1.1, 0).cut(cyl_z(13.0, -2, 1))
    return disc.union(ring).cut(cyl_z(4.2, -2, 3.2))


# ----------------------------------------------------------------------------- base
def base_foot() -> cq.Workplane:
    """Pedestal with the J1 servo standing in it (shaft up on the arm axis), open underneath, 4 x M4 into the base
    plate.  The servo goes in from below, plugs first in its rear sockets; 4 x M2 x 6 self-tapping from the top hold
    it, and the printed pad under it (base_pad) takes the arm's weight.  Plate top = z 0."""
    top = A.foot_top - 0.6                       # 0.6 mm under the turntable
    ped = cyl_z(38.0, 0, top).union(box(-SV.FAR - 5.0, 0, -18.0, 18.0, 0, top).edges("|Z and <X").fillet(6.0))
    ped = ped.edges(">Z").fillet(4.0)
    flange = cyl_z(46.0, 0, 5.0).edges(">Z").fillet(2.0)
    f = ped.union(flange)
    h = A.foot_top - D.BOSS                                    # horn face
    zt = h - SV.TABS + 0.1
    f = f.cut(cyl_z(31.0, -1, h - 15).cut(box(-PK0 - 4, PK1 + 4, -PKW - 4, PKW + 4, -2, 60)))
    f = f.cut(box(-PK0, PK1, -PKW, PKW, -1, zt))
    f = f.cut(box(-SV.PLATE_A[1] - 0.5, 0, -SV.PLATE_HB - 0.4, SV.PLATE_HB + 0.4, zt - 1, h - SV.PLATE + CLR))
    f = f.cut(cyl_z(D.HORN_D / 2 + 1.0, zt - 1, top + 1))
    for a, b in SV.FRONT_HOLES:
        for y in (-b, b):
            f = f.cut(cyl_z(M2_CLR / 2, zt - 1, top + 1, x=-a, y=y)).cut(cyl_z(M2_HEAD / 2, top - 1.4, top + 1, x=-a, y=y))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = 41.0 * math.cos(a), 41.0 * math.sin(a)
        f = f.cut(cyl_z(M4_CLR / 2, -1, 6, x=x, y=y)).cut(cyl_z(M4_HEAD / 2, 3.0, 60, x=x, y=y))
    return f.cut(box(-47, -30, -7, 7, -1, 6.0))  # bus cables out


PAD_X = (-34.8, -19.0)


def base_pad() -> cq.Workplane:
    """Stands on the plate (or the riser) under the J1 servo's rear plateau and presses the case up into the foot;
    the bus cables run through underneath."""
    t = A.foot_top - D.BOSS - SV.REAR_PLATE + 0.1              # 8.7: 0.1 mm more than the room there is
    b = box(PAD_X[0], PAD_X[1], -11.5, 11.5, 0, t).edges("|Z").fillet(1.5)
    return b.cut(box(-40, 0, -7, 7, -1, 5.0))


def shoulder() -> Dict[str, cq.Workplane]:
    """Turntable on the J1 horn + the shoulder tower that holds the J2 servo (axis y at height H2)."""
    z0 = A.foot_top
    zt = z0 + A.turntable_t
    disc = cyl_z(A.turntable_r, z0, zt).edges(">Z").fillet(2.0)
    # tower = a servo end pointing up: build it in a link frame (x' = up, z' = -x world: lid at the back)
    L = A.H2 - zt
    outer, lid_cut, pocket = servo_end(L, 0.0)
    T = tr(0, 0, zt) @ roty(-math.pi / 2)        # link x' -> world +z, link z' -> world -x
    lid_cut = lid_cut.cut(box(-60, 0.2, -60, 60, -60, 60))
    # wires from the plugs down the -y wall and out at the back through a window in the lid
    wires = box(L - PK0 - 0.1, L - SV.PLUG_A[0], WIRE_Y, WIRE_Y + 4.4, -40.0, SV.PLUG_HB) \
        .cut(box(L - 20.0, L + 40, -60, 60, -60, -PKW))
    body, lid = case_screws(outer.cut(wires).cut(pocket).cut(lid_cut), L), outer.cut(wires).intersect(lid_cut)
    body, lid = lid_holes(body, lid, L)
    body = place(body, T).union(disc).union(cyl_z(D.BOSS_R, z0 - D.BOSS, z0 + 0.01))
    # J1 horn screws: 4 x M3 x 8 from inside the pocket floor down into the horn (fit before the J2 servo)
    floor = zt + L - PK0
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        # 5.5 mm under the head + the 2.5 mm horn = 8
        body = body.cut(cyl_z(M3_CLR / 2, z0 - 2, floor + 1, x=x, y=y)).cut(cyl_z(M3_HEAD / 2, z0 - D.BOSS + 5.5, floor + 1, x=x, y=y))
    body = body.cut(cyl_z(3.2, z0 - 2, floor + 1))
    return {"desk_shoulder": body, "desk_shoulder_lid": place(lid, T)}


def wrist() -> Dict[str, cq.Workplane]:
    """Wrist link: fork on J4, holds the J5 roll servo (shaft along x, horn face BOSS short of x = L4)."""
    xb = D.ROUND_R + D.FORK_CLEAR
    h = A.L4 - D.BOSS                             # horn face
    front = A.L4 - 0.5                            # housing front, 0.5 mm behind what turns on the horn
    hw = PKW + 7.0                                # 19.6
    z_lo, z_hi = -PK0 - D.WALL, PK1 + D.WALL
    housing = _rbox(xb, front, -hw, hw, z_lo, z_hi, 6.0)
    body = housing.union(fork(xb))
    lo = z_lo - 5
    x = lambda depth: h - depth                                                       # noqa: E731
    pk = box(x(SV.REAR_TABS) - CLR, x(SV.TABS) + 0.15, -PKW, PKW, lo, PK1)
    pk = pk.union(box(x(SV.TABS) - 1, x(SV.PLATE) + CLR, -SV.PLATE_HB - 0.4, SV.PLATE_HB + 0.4, lo, 0))
    pk = pk.union(box(x(SV.REAR_PLATE) - CLR, x(SV.REAR_TABS) + 1, -SV.REAR_PLATE_HB - 0.4, SV.REAR_PLATE_HB + 0.4, lo, -SV.REAR_PLATE_A[0] + 1))
    pk = pk.union(box(x(SV.POST) - 0.3, 40, -3.3, 3.3, lo, 0)).union(cyl_x(3.3, x(SV.POST) - 0.3, 40))
    pk = pk.union(cyl_x(D.HORN_D / 2 + 1.0, x(SV.TABS) - 1, front + 1)).union(box(x(SV.TABS) - 1, front + 1, -3.4, 3.4, lo, 0))
    # plugs and wires: a shaft behind the case down to the lid; the cables leave through a window in it
    pk = pk.union(box(xb - 0.6, x(SV.REAR_TABS) + 1, -SV.PLUG_HB - 0.6, SV.PLUG_HB + 0.6, lo, -SV.PLUG_A[0] + 0.6))
    whole = body
    body = body.cut(pk)
    lid_cut = box(xb - 0.7, front + 1, -hw - 1, hw + 1, z_lo - 5, -PK0)
    lid = whole.intersect(lid_cut).cut(box(xb - 1, x(SV.REAR_PLATE) + 1.0, -7.0, 7.0, lo, 0))
    body = body.cut(lid_cut)
    zt = -PK0
    for sx in (x(SV.REAR_LOW) + 1.5, x(SV.FRONT_LOW) - 2.5):
        for y in (-(hw - 3.4), hw - 3.4):
            body = body.cut(cyl_z(M2_TAP / 2, zt - 0.1, zt + 7.5, x=sx, y=y))
            lid = lid.cut(cyl_z(M2_CLR / 2, z_lo - 6, zt + 0.1, x=sx, y=y))
            lid = lid.cut(cyl_z(M2_HEAD / 2, z_lo - 6, z_lo + 0.8, x=sx, y=y))   # 1.6 mm left under the head
    for a, b in SV.FRONT_HOLES:                                              # M2 x 6 self-tapping into the case's front
        for y in (-b, b):
            body = body.cut(cyl_x(M2_CLR / 2, x(SV.TABS) - 1, front + 1, y=y, z=-a))
            body = body.cut(cyl_x(M2_HEAD / 2, front - 1.4, front + 1, y=y, z=-a))
    return {"desk_wrist": body, "desk_wrist_lid": lid}


def _hub_holes(wp: cq.Workplane, t: float, deep: float) -> cq.Workplane:
    for k in range(4):
        a = math.radians(45 + 90 * k)
        y, z = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        wp = wp.cut(cyl_x(M3_CLR / 2, -2, deep, y=y, z=z)).cut(cyl_x(M3_HEAD / 2, t, deep, y=y, z=z))
    return wp.cut(cyl_x(3.2, -2, deep))


# ----------------------------------------------------------------------------- holder: phone clamp
def clamp_rail() -> cq.Workplane:
    C = D.CLAMP
    x0, x1 = C.rail_x
    rail = _rbox(x0 - 0.01, x1, -C.rail_hw, C.rail_hw, -C.rail_hh, C.rail_hh, 4.0)
    body = rail.union(cyl_x(16.0, 0, x0 + 0.5)).union(cyl_x(D.BOSS_R, -D.BOSS, 0.01))      # boss on the horn
    Hb = P.PHONE.body[1] / 2 + P.BUMPER_WALL          # 75: bumper bottom edge below the roll axis
    # central foot bar down the phone back, then the two feet hooking the bumper's bottom edge
    body = body.union(_rbox(x0, x1, -C.foot_y[1], C.foot_y[1], C.foot_bar_z, -C.rail_hh + 1, 3.0))
    lip_x0 = D.SCREEN_X + 1.2                         # just in front of the bumper's front rim
    for s in (1, -1):
        y0, y1 = sorted((s * C.foot_y[0], s * C.foot_y[1]))
        body = body.union(box(x0, x1, y0, y1, -Hb - 3.0, C.foot_bar_z + 1))
        body = body.union(box(x0, lip_x0 + 2.5, y0, y1, -Hb - 3.0, -Hb))      # shelf under the bumper
        body = body.union(box(lip_x0, lip_x0 + 2.5, y0, y1, -Hb - 3.0, -Hb + 3.0))   # front lip
    # guide rods (press fit) and spring anchor posts
    for z in (C.rod_z, -C.rod_z):
        body = body.cut(cyl_y(C.rod_d / 2 - 0.05, -C.rail_hw - 1, C.rail_hw + 1, x=(x0 + x1) / 2, z=z))
    for z in (C.rail_hh, -C.rail_hh):
        s = 1 if z > 0 else -1
        body = body.union(cyl_z(1.6, min(z, z + s * 4), max(z, z + s * 4), x=(x0 + x1) / 2, y=0))
    body = body.cut(box(x1 - C.pad_t - 0.6, x1 + 1, -C.rail_hw + 3, C.rail_hw - 3, -C.rail_hh + 3, C.rail_hh - 3))  # pad seat
    return _hub_holes(body, 2.5, x1 + 1)          # 4 x M3 x 6: 3.5 mm under the head, driven from the front


def clamp_jaw() -> cq.Workplane:
    """+y jaw (the -y jaw is the same part turned 180 deg about the roll axis)."""
    C = D.CLAMP
    x0, x1 = C.rail_x
    yin = P.PHONE.body[0] / 2 + P.BUMPER_WALL           # 37: bumper side
    face = yin + C.jaw_pad_t
    yb0 = C.rail_hw + 1.0
    blk = _rbox(x0, x1, yb0, yb0 + C.jaw_len, -C.rail_hh, C.rail_hh, 3.0)
    arm = _rbox(x1 - 0.01, D.SCREEN_X + 4.2, face, yb0 + C.jaw_len, -C.rail_hh, C.rail_hh, 3.0)
    lip = box(D.SCREEN_X + 1.2, D.SCREEN_X + 4.2, yin - C.lip_over, face + 0.5, -C.rail_hh, C.rail_hh)
    j = blk.union(arm).union(lip)
    for z in (C.rod_z, -C.rod_z):
        j = j.cut(cyl_y(C.rod_d / 2 + 0.15, yb0 - 1, yb0 + C.jaw_len + 1, x=(x0 + x1) / 2, z=z))
    for z in (C.rail_hh, -C.rail_hh):
        s = 1 if z > 0 else -1
        j = j.union(cyl_z(1.6, min(z, z + s * 4), max(z, z + s * 4), x=(x0 + x1) / 2, y=yb0 + C.jaw_len / 2))
    j = j.cut(box(x1 + 2, D.SCREEN_X + 1.0, face - 0.6, face + 0.01, -C.rail_hh + 2.5, C.rail_hh - 2.5))  # pad seat
    return j


def clamp_pad() -> cq.Workplane:
    C = D.CLAMP
    return _rbox(0, D.SCREEN_X + 1.0 - (C.rail_x[1] + 2), 0, C.jaw_pad_t + 0.6, -C.rail_hh + 2.6, C.rail_hh - 2.6, 1.0)


# ----------------------------------------------------------------------------- operator: cable sleeve for the pinch
def desk_sleeve() -> cq.Workplane:
    """Grip flag for the round magnetic head, for the hand's thumb-index pinch (TPU 95A, printed flat on the flag face).
    Head frame: z = head axis toward the magnet face, origin on the face.  A split tube clamps the head body
    (M2 pinch screw), a flat flag D.SLEEVE.t thick stands out sideways (-y) in the head's y-z plane; the index
    and thumb pads close on it along x.  The cable leaves the head's back through the tube."""
    S = D.SLEEVE
    tube = cyl_z(CH.HEAD_D / 2 + 2.2, -CH.HEAD_L, -2.0)
    flag = box(-S.t / 2, S.t / 2, S.flag_y[0], S.flag_y[1], S.flag_z[0], S.flag_z[1]).edges("|X").fillet(3.0)
    body = tube.union(flag)
    body = body.cut(cyl_z(CH.HEAD_D / 2 + 0.15, -CH.HEAD_L - 1.0, 1.0))
    body = body.cut(box(-0.6, 0.6, 0.0, 10.0, -CH.HEAD_L - 1, -1.0))             # clamp split
    body = body.cut(cyl_x(1.1, -20, 20, y=CH.HEAD_D / 2 + 1.2, z=-CH.HEAD_L / 2))  # M2 pinch screw
    return body


CABLE_HOLE = (D.DESK.dock_seat[0] + 45.0, D.DESK.dock_seat[1] + 10.0)    # the cable goes down through the plate here


def dock_seat_T() -> np.ndarray:
    """Seat frame in the dock's frame (origin = dock foot centre on the plate): z = the head axis into the
    seat (leaning D.DESK.dock_tilt from vertical toward -x), origin on the magnet face."""
    t = math.radians(D.DESK.dock_tilt)
    sx, sy, sz = D.DESK.dock_seat
    R = np.eye(4)
    z = np.array([-math.sin(t), 0.0, math.cos(t)])
    x = np.array([math.cos(t), 0.0, math.sin(t)])
    R[:3, 0], R[:3, 1], R[:3, 2] = x, np.cross(z, x), z
    R[:3, 3] = (0.0, D.DESK.dock_post_off, sz)
    return R


def dock() -> cq.Workplane:
    """Magnetic seat for the cable head (PETG): a foot with 4 x M4 on the plate, a 16 mm post, an arm and a seat
    whose magnet face looks down along the head axis, the way the phone's port is held; a 10 x 1 mm steel disc
    glued in the bottom of a 1.5 mm deep cup with a lead-in.  The magnet holds the head (15 g + cable) hanging
    from the disc; the hand takes it off with the same peel as at the port.  Origin = foot centre on the plate."""
    S = dock_seat_T()
    top = D.DESK.dock_seat[2]
    foot = box(-24, 24, -24, 24, 0, 6.0).edges("|Z").fillet(6.0)
    post = cyl_z(8.0, 5.0, top + 16.0)
    seat = place(cyl_z(9.5, -1.5, 13.0).edges("<Z").chamfer(1.0), S)
    c = (S @ np.array([0, 0, 8.0, 1]))[:3]
    arm = rod(np.array([0.0, 0.0, top + 10.0]), c, 6.5)
    d = foot.union(post).union(arm).union(seat)
    d = d.cut(place(cyl_z(CH.HEAD_D / 2 + 0.4, -3.0, 0.0), S))                 # cup: the head enters 1.5 mm
    d = d.cut(place(cyl_z(CH.HEAD_D / 2 + 1.6, -3.0, -1.0), S))                 # lead-in
    d = d.cut(place(cyl_z(5.1, -0.01, 1.0), S))                                 # steel disc 10 x 1 (glued)
    for x in (-16.0, 16.0):
        for y in (-16.0, 16.0):
            d = d.cut(cyl_z(M4_CLR / 2, -1, 7, x=x, y=y)).cut(cyl_z(M4_HEAD / 2, 3.5, 7, x=x, y=y))
    return d


def mast_base() -> cq.Workplane:
    b = box(-35, 35, -35, 35, 0, 8.0).edges("|Z").fillet(8.0)
    b = b.union(cyl_z(16.0, 0, 40.0).edges(">Z").fillet(2.0))
    b = b.cut(cyl_z(10.2, 8.0, 41)).cut(cyl_x(1.7, 0, 20, z=30.0))        # 20 mm tube, M4 clamp screw (tap)
    for x in (-25.0, 25.0):
        for y in (-25.0, 25.0):
            b = b.cut(cyl_z(M4_CLR / 2, -1, 9, x=x, y=y)).cut(cyl_z(M4_HEAD / 2, 5.0, 9, x=x, y=y))
    return b


def mast_head() -> cq.Workplane:
    """Sleeve on the tube top + a fork that carries the eye housing on two M4 tilt screws."""
    s = cyl_z(16.0, -32.0, 0).cut(cyl_z(10.2, -33, -2)).cut(cyl_x(1.7, 0, 20, z=-16.0))
    arm = box(-8, 8, -70, 70, -6, 6).edges("|Z").fillet(4.0)
    for y in (-66.0, 66.0):
        arm = arm.union(box(-8, 8, y - 4, y + 4, -6, 30).edges("|Y").fillet(3.0))
        arm = arm.cut(cyl_y(M4_CLR / 2, y - 6, y + 6, z=22.0))
    return s.union(arm)


def riser() -> cq.Workplane:
    """Riser under the operator arm's foot: screwed to the plate through 4 x M4 at r 30 (under the foot's
    flange), the foot screws into 4 x M4 heat-set inserts at r 41.  Hollow for the bus cable."""
    h = D.DESK.operator_riser
    r = cyl_z(46.0, 0, h).edges(">Z").fillet(1.0).cut(cyl_z(22.0, -1, h + 1))
    r = r.cut(box(20, 47, -6, 6, -1, 8.0))     # cable out at the back (+x: the operator faces -x) to the plate hole
    for k in range(4):
        a = math.radians(45 + 90 * k)
        r = r.cut(cyl_z(M4_INSERT / 2, h - 8, h + 1, x=41 * math.cos(a), y=41 * math.sin(a)))
        a = math.radians(90 * k)
        r = r.cut(cyl_z(M4_CLR / 2, -1, h + 1, x=30 * math.cos(a), y=30 * math.sin(a)))
        r = r.cut(cyl_z(M4_HEAD / 2, h - 6, h + 1, x=30 * math.cos(a), y=30 * math.sin(a)))
    return r


def base_plate_sketch() -> cq.Workplane:
    """2-D outline + holes of the 6 mm laser-cut base plate (desk frame)."""
    W, H, _ = D.DESK.plate
    holes = []
    for bx, by in (D.DESK.holder_base, D.DESK.operator_base):
        riser = (bx, by) == tuple(D.DESK.operator_base) and D.DESK.operator_riser > 0
        for k in range(4):
            a = math.radians(90 * k if riser else 45 + 90 * k)
            rr = 30.0 if riser else 41.0
            holes.append((bx + rr * math.cos(a), by + rr * math.sin(a), M4_CLR))
        holes.append((bx - 38 if bx < 0 else bx + 58, by, 12.0))   # bus cable down through the plate
    dx, dy = D.DESK.dock
    holes += [(dx + x, dy + y, M4_CLR) for x in (-16, 16) for y in (-16, 16)] + [CABLE_HOLE + (10.0,)]
    mx, my = D.DESK.mast
    holes += [(mx + x, my + y, M4_CLR) for x in (-25, 25) for y in (-25, 25)]
    holes += [(sx * (W / 2 - 12), sy * (H / 2 - 12), 5.5) for sx in (-1, 1) for sy in (-1, 1)]   # rubber feet
    wp = cq.Workplane("XY").rect(W, H)
    for x, y, d in holes:
        wp = wp.moveTo(x, y).circle(d / 2)
    return wp, holes


def base_plate() -> cq.Workplane:
    W, H, T = D.DESK.plate
    _, holes = base_plate_sketch()
    p = box(-W / 2, W / 2, -H / 2, H / 2, -T, 0).edges("|Z").fillet(10.0)
    for x, y, d in holes:
        p = p.cut(cyl_z(d / 2, -T - 1, 1, x=x, y=y))
    return p


# ----------------------------------------------------------------------------- part table
def parts() -> Dict[str, cq.Workplane]:
    out: Dict[str, cq.Workplane] = {}
    out["desk_base_foot"] = base_foot()
    out["desk_base_pad"] = base_pad()
    out.update(shoulder())
    out.update(link(A.L2, "desk_upper_arm"))
    out.update(link(A.L3, "desk_forearm", xb=D.U_LEN))
    out.update(wrist())
    out["desk_joint_cap"] = joint_cap()
    out["desk_clamp_rail"] = clamp_rail()
    out["desk_clamp_jaw"] = clamp_jaw()
    out["desk_clamp_pad"] = clamp_pad()
    from .hand_cad import parts as hand_parts                # the operator's human hand (desk/hand.py)
    out.update(hand_parts())
    out["desk_riser"] = riser()
    out["desk_dock"] = dock()
    out["desk_sleeve"] = desk_sleeve()
    out["desk_mast_base"] = mast_base()
    out["desk_mast_head"] = mast_head()
    return out
