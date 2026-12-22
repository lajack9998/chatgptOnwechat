"""CadQuery parts of the desk edition.  All dimensions from desk.params; frames as in desk.kin.

Every link is modelled in its own frame: origin on its proximal joint axis, x along the link, y = joint axis,
z = "up" at zero angles.  The servo of the next joint sits in the link's distal end (shaft along y, case
centre SHAFT_OFF behind the axis), dropped in from below and held by a screwed lid; the next link's fork
cheeks straddle that end: one cheek is screwed to the servo horn (4 x M2 on the horn's PCD), the other turns on
an F684 flanged bearing over an M4 shoulder screw into a heat-set insert in the link wall.  Dark round caps
snap over both cheeks (they hide the screws, like the reference pictures).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import cadquery as cq
import numpy as np

from ..cad.lib import box, cyl_x, cyl_y, cyl_z, involute_gear, place, union_all
from ..model import charger as CH
from ..model import params as P
from . import params as D
from .kin import rotx, roty, rotz, tr

A = D.ARM
CLR = 0.2                                     # servo pocket clearance per side
M2_TAP, M2_CLR, M2_HEAD = 1.7, 2.3, 4.2
M3_TAP, M3_CLR, M3_HEAD = 2.6, 3.4, 6.0
M4_CLR, M4_HEAD, M4_INSERT = 4.5, 8.0, 5.6


def _rbox(x0, x1, y0, y1, z0, z1, r):
    b = box(x0, x1, y0, y1, z0, z1)
    try:
        return b.edges("|X").fillet(r)
    except Exception:                              # noqa: BLE001
        return b


# ----------------------------------------------------------------------------- generic pieces
def servo_end(L: float, x_start: float) -> Tuple[cq.Workplane, cq.Workplane, cq.Workplane]:
    """Distal servo end of a link (x from x_start to the round end around (L, 0, 0)).

    Returns (shell, lid cutter, servo pocket) so callers can add their own proximal part first."""
    hw, hh = D.LINK_HW, D.LINK_HH
    outer = _rbox(x_start, L, -hw, hw, -hh, hh, 6.0).union(cyl_y(D.ROUND_R, -hw, hw, x=L))
    cx = L - D.SHAFT_OFF                           # servo case centre
    pocket = box(cx - D.SL / 2 - CLR, cx + D.SL / 2 + CLR, -D.SH / 2 - CLR, D.SH / 2 + CLR,
                 -D.SW / 2 - CLR, D.SW / 2 + CLR)
    # horn opening (+y wall) and the idler insert (-y wall)
    pocket = pocket.union(cyl_y(D.HORN_D / 2 + 1.0, 0, hw + 1, x=L))
    pocket = pocket.union(cyl_y(M4_INSERT / 2, -hw - 1, 0, x=L))
    # the output spline stands 2 mm proud of the case: a slot down from the horn opening lets it pass when the
    # servo is pushed up into the pocket from the lid side
    pocket = pocket.union(box(L - 4.0, L + 4.0, D.SH / 2 - 0.5, hw + 1, -D.SW / 2 - CLR - 0.5, 0))
    lid_cut = box(cx - D.SL / 2 - CLR, cx + D.SL / 2 + CLR + 8.0, -hw - 1, hw + 1, -hh - 5, -D.SW / 2 - CLR)
    return outer, lid_cut, pocket


def fork(x_bridge: float) -> cq.Workplane:
    """Proximal fork around the parent's joint axis at the origin: two cheeks + a bridge into the beam."""
    ci, co, r, hh = D.CHEEK_IN, D.CHEEK_OUT, D.CHEEK_R, D.LINK_HH
    parts = []
    for s in (1, -1):
        y0, y1 = sorted((s * ci, s * co))
        cheek = cyl_y(r, y0, y1).union(box(0, x_bridge + 8, y0, y1, -hh, hh))
        parts.append(cheek)
    parts.append(_rbox(x_bridge, x_bridge + 8, -co, co, -hh, hh, 4.0))
    f = union_all(parts)
    # horn side (+y): 4 x M2 on the horn PCD + the horn's centre screw access, and the cap recess
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, z = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        f = f.cut(cyl_y(M2_CLR / 2, ci - 1, co + 1, x=x, z=z)).cut(cyl_y(M2_HEAD / 2, co - 1.4, co + 1, x=x, z=z))
    f = f.cut(cyl_y(3.2, ci - 1, co + 1))
    # idler side (-y): F684 bearing pocket on the inner face, M4 shoulder screw head on the outer face
    bore, od, w, fod, ft = D.BRG
    f = f.cut(cyl_y(od / 2 + 0.05, -ci - w, -ci + 0.1)).cut(cyl_y(fod / 2 + 0.1, -ci - ft, -ci + 0.1))
    f = f.cut(cyl_y(M4_CLR / 2 + 0.5, -co - 1, -ci)).cut(cyl_y(M4_HEAD / 2, -co - 1, -co + 2.0))
    # cap recesses on both outer faces (press-fit ring of the cap)
    for s in (1, -1):
        y0, y1 = sorted((s * (co - 1.2), s * (co + 1)))
        f = f.cut(cyl_y(15.2, y0, y1).cut(cyl_y(12.8, y0 - 1, y1 + 1)))
    return f


def link(L: float, name: str, xb: float = D.ROUND_R + D.FORK_CLEAR) -> Dict[str, cq.Workplane]:
    """Upper arm / forearm: fork at the proximal axis, servo end at L, lid underneath.

    xb = where the fork's cheeks are bridged.  The forearm's cheeks run out to xb = U_LEN as a U-channel, so the
    upper arm (narrower than the gap between the cheeks) nests between them when the elbow folds deep."""
    outer, lid_cut, pocket = servo_end(L, xb)
    body = outer.union(fork(xb))
    # cable cavity from the bridge to the pocket, exits under the bridge (bus cable to the previous servo)
    cav = _rbox(xb + 6, L - D.SHAFT_OFF - D.SL / 2, -D.LINK_HW + D.WALL, D.LINK_HW - D.WALL,
                -D.LINK_HH + D.WALL, D.LINK_HH - D.WALL, 3.0)
    body = body.cut(cav).cut(pocket).cut(cyl_z(4.5, -D.LINK_HH - 1, 0, x=xb + 14))
    lid = body.intersect(lid_cut)
    body = body.cut(lid_cut)
    # lid screws: 4 x M2 up into the side walls (tap holes in the body, clearance + head in the lid)
    cx = L - D.SHAFT_OFF
    zt = -D.SW / 2 - CLR
    for x in (cx - D.SL / 2 + 5, cx + D.SL / 2 + 3):
        for y in (-(D.LINK_HW - 2.5), D.LINK_HW - 2.5):
            body = body.cut(cyl_z(M2_TAP / 2, zt - 0.1, zt + 9, x=x, y=y))
            lid = lid.cut(cyl_z(M2_CLR / 2, -D.LINK_HH - 6, zt + 0.1, x=x, y=y))
            lid = lid.cut(cyl_z(M2_HEAD / 2, -D.LINK_HH - 6, -D.LINK_HH + 1.6, x=x, y=y))
    # servo case screws: 2 x M2 through the horn-side wall into the case far end
    for z in (-D.SW / 2 + 4, D.SW / 2 - 4):
        body = body.cut(cyl_y(M2_CLR / 2, D.SH / 2, D.LINK_HW + 1, x=cx - D.SL / 2 + 4, z=z))
    return {name: body, name + "_lid": lid}


def joint_cap() -> cq.Workplane:
    """Dark round joint cap (modelled lying flat, ring down): 44 x 3 mm disc + press-fit ring into the cheek."""
    disc = cyl_z(D.CAP_D / 2, 0, D.CAP_T).edges(">Z").fillet(1.2)
    ring = cyl_z(15.0, -1.1, 0).cut(cyl_z(13.0, -2, 1))
    return disc.union(ring)


# ----------------------------------------------------------------------------- base
def base_foot() -> cq.Workplane:
    """Round pedestal with the J1 servo standing in it (shaft up on the arm axis), open underneath, 4 x M4
    into the base plate.  Plate top = z 0."""
    top = A.foot_top - 2.0                       # 2 mm under the turntable
    ped = cyl_z(38.0, 0, top).edges(">Z").fillet(6.0)
    flange = cyl_z(46.0, 0, 5.0).edges(">Z").fillet(2.0)
    f = ped.union(flange)
    z_case_top = A.foot_top - D.HORN_FACE
    cx = -D.SHAFT_OFF
    f = f.cut(box(cx - D.SL / 2 - CLR, cx + D.SL / 2 + CLR, -D.SW / 2 - CLR, D.SW / 2 + CLR, -1, z_case_top))
    f = f.cut(cyl_z(D.HORN_D / 2 + 1.5, z_case_top - 1, top + 1))
    f = f.cut(cyl_z(31.0, -1, z_case_top - 10).cut(box(cx - D.SL / 2 - 6, cx + D.SL / 2 + 6, -D.SW / 2 - 6, D.SW / 2 + 6, -2, 60)))
    for x in (cx - D.SL / 2 + 4, cx + D.SL / 2 - 4):
        for y in (-D.SW / 2 + 4, D.SW / 2 - 4):
            if math.hypot(x, y) > D.HORN_D / 2 + 3:
                f = f.cut(cyl_z(M2_CLR / 2, z_case_top - 1, top + 1, x=x, y=y)).cut(cyl_z(M2_HEAD / 2, top - 1.6, top + 1, x=x, y=y))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = 41.0 * math.cos(a), 41.0 * math.sin(a)
        f = f.cut(cyl_z(M4_CLR / 2, -1, 6, x=x, y=y)).cut(cyl_z(M4_HEAD / 2, 3.0, 40, x=x, y=y))
    f = f.cut(box(-46, -30, -5, 5, -1, 4.0))     # bus cable exit
    return f


def shoulder() -> Dict[str, cq.Workplane]:
    """Turntable on the J1 horn + the shoulder tower that holds the J2 servo (axis y at height H2)."""
    z0 = A.foot_top
    zt = z0 + A.turntable_t
    disc = cyl_z(A.turntable_r, z0, zt).edges(">Z").fillet(2.0)
    # tower = a servo end pointing up: build it in a link frame (x' = up, z' = -x world: lid at the back)
    L = A.H2 - zt
    outer, lid_cut, pocket = servo_end(L, 0.0)
    T = tr(0, 0, zt) @ roty(-math.pi / 2)        # link x' -> world +z, link z' -> world -x
    tower = place(outer, T)
    body = disc.union(tower)
    body = body.cut(place(pocket, T))
    lid = body.intersect(place(lid_cut, T))
    body = body.cut(place(lid_cut, T))
    # J1 horn screws: 4 x M2 from inside the pocket floor down into the horn (fit before the J2 servo)
    floor = zt + L - D.SHAFT_OFF - D.SL / 2 - CLR
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        body = body.cut(cyl_z(M2_CLR / 2, z0 - 1, floor + 1, x=x, y=y)).cut(cyl_z(M2_HEAD / 2, floor - 2.0, floor + 1, x=x, y=y))
    body = body.cut(cyl_z(3.2, z0 - 1, floor + 1))
    body = body.cut(cyl_z(D.HORN_D / 2 + 0.6, z0 - 1, z0 + 1.0))          # horn locating recess
    # lid screws (lid at the back of the tower)
    for zz in (floor + 5, zt + L + 3):
        for y in (-(D.LINK_HW - 2.5), D.LINK_HW - 2.5):
            xs = -(D.SW / 2 + CLR)
            body = body.cut(cyl_x(M2_TAP / 2, xs, xs + 9, y=y, z=zz))
            lid = lid.cut(cyl_x(M2_CLR / 2, -D.LINK_HH - 6, xs + 0.1, y=y, z=zz))
            lid = lid.cut(cyl_x(M2_HEAD / 2, -D.LINK_HH - 6, -D.LINK_HH + 1.6, y=y, z=zz))
    body = body.cut(cyl_x(4.0, -D.LINK_HH - 1, 0, z=zt + 6))               # bus cable from J2 down to J1
    return {"desk_shoulder": body, "desk_shoulder_lid": lid}


def wrist() -> Dict[str, cq.Workplane]:
    """Wrist link: fork on J4, holds the J5 roll servo (shaft along x, horn face at x = L4)."""
    xb = D.ROUND_R + D.FORK_CLEAR
    face = A.L4 - D.HORN_FACE                     # servo case front face
    x0 = face - D.SH
    zc = -D.SHAFT_OFF                             # case centre below the roll axis
    hw = D.SW / 2 + D.WALL + 4.8                  # 19.55: room for the bus cable beside the case
    z_lo, z_hi = zc - D.SL / 2 - CLR - D.WALL, zc + D.SL / 2 + CLR + D.WALL
    housing = _rbox(xb, face + D.WALL, -hw, hw, z_lo, z_hi, 6.0)
    body = housing.union(fork(xb))
    pocket = box(x0 - CLR, face + CLR, -D.SW / 2 - CLR, D.SW / 2 + CLR, zc - D.SL / 2 - CLR, zc + D.SL / 2 + CLR)
    pocket = pocket.union(cyl_x(D.HORN_D / 2 + 1.0, face - 1, face + D.WALL + 1))
    body = body.cut(pocket)
    body = body.cut(cyl_z(4.0, z_lo - 1, zc, x=xb + 12, y=hw - 8))         # bus cable to the J4 servo
    lid_cut = box(x0 - CLR - 6, face + CLR + 0.1, -hw - 1, hw + 1, z_lo - 5, zc - D.SL / 2 - CLR)
    lid = body.intersect(lid_cut)
    body = body.cut(lid_cut)
    zt = zc - D.SL / 2 - CLR
    for x in (x0 + 2, face - 2):
        for y in (-(hw - 2.6), hw - 2.6):
            body = body.cut(cyl_z(M2_TAP / 2, zt - 0.1, zt + 9, x=x, y=y))
            lid = lid.cut(cyl_z(M2_CLR / 2, z_lo - 6, zt + 0.1, x=x, y=y))
            lid = lid.cut(cyl_z(M2_HEAD / 2, z_lo - 6, z_lo + 1.0, x=x, y=y))   # 1.4 mm left under the head
    for y in (-D.SW / 2 + 4, D.SW / 2 - 4):                             # case screws through the front wall
        body = body.cut(cyl_x(M2_CLR / 2, face - 1, face + D.WALL + 1, y=y, z=zc - D.SL / 2 + 4))
    return {"desk_wrist": body, "desk_wrist_lid": lid}


def _hub(t: float) -> cq.Workplane:
    """Disc screwed on the J5 horn (flange frame: x = roll axis, origin on the horn face)."""
    h = cyl_x(16.0, 0, t)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        y, z = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        h = h.cut(cyl_x(M2_CLR / 2, -1, t + 1, y=y, z=z))
    return h


def _hub_holes(wp: cq.Workplane, t: float, deep: float) -> cq.Workplane:
    for k in range(4):
        a = math.radians(45 + 90 * k)
        y, z = D.HORN_PCD / 2 * math.cos(a), D.HORN_PCD / 2 * math.sin(a)
        wp = wp.cut(cyl_x(M2_CLR / 2, -1, deep, y=y, z=z)).cut(cyl_x(M2_HEAD / 2, t, deep, y=y, z=z))
    return wp.cut(cyl_x(3.2, -1, deep))


# ----------------------------------------------------------------------------- holder: phone clamp
def clamp_rail() -> cq.Workplane:
    C = D.CLAMP
    x0, x1 = C.rail_x
    rail = _rbox(x0 - 0.01, x1, -C.rail_hw, C.rail_hw, -C.rail_hh, C.rail_hh, 4.0)
    body = rail.union(cyl_x(16.0, 0, x0 + 0.5))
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
    return _hub_holes(body, 2.0, x0 + 3)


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


# ----------------------------------------------------------------------------- operator: finger + mini gripper
def tool_body() -> cq.Workplane:
    T = D.TOOL
    x0, x1 = T.body_x
    body = _rbox(x0 - 0.01, x1, -T.body_hw, T.body_hw, T.body_z[0], T.body_z[1], 5.0).union(cyl_x(16.0, 0, x0 + 0.5))
    # finger socket on the roll axis
    body = body.union(cyl_x(T.finger_d / 2 + 2.0, x1 - 6, x1 + 2))
    body = body.cut(cyl_x(T.finger_d / 2 + 0.1, x1 - 4, x1 + 3))
    body = body.cut(cyl_x(2.5, x0 + 2, x1))                              # FSR + nib wires to the bus board
    # SCS0009 for the gripper: shaft along +x at the pinch line, case front face at x1 - 2
    gw, gl, gh = D.GRIP_SERVO.body[1], D.GRIP_SERVO.body[0], D.GRIP_SERVO.body[2]
    zc = T.pinch[2] + 5.9
    xf = x1 - 2                                                          # case top (shaft) face
    zb = T.body_z[0]
    # pocket: 0.4 mm behind the case, open underneath (the servo goes in from below, the lid closes it)
    body = body.cut(box(xf - gh - 0.4, xf, -gw / 2 - CLR, gw / 2 + CLR, zb - 1, zc + gl / 2 + CLR))
    # ear slot: the ears are caught front and back, so the servo cannot move along its shaft
    et = xf - D.GRIP_EAR_BELOW_TOP
    body = body.cut(box(et - D.GRIP_EAR_T - 0.2, et + 0.2, -gw / 2 - CLR, gw / 2 + CLR, zb - 1, zc + D.GRIP_EAR_SPAN / 2 + 0.4))
    # spline slot from the bottom up to the pinch line: the shaft and spline pass when the servo goes in
    body = body.cut(box(xf - 0.5, x1 + 4.6, -4.2, 4.2, zb - 8, T.pinch[2]))
    body = body.cut(cyl_x(4.2, xf - 0.5, x1 + 4.6, z=T.pinch[2]))
    # 2 x M2 tap holes for the lid, beside the pocket
    for y in (-(T.body_hw - 3.5), T.body_hw - 3.5):
        body = body.cut(cyl_z(M2_TAP / 2, zb - 1, zb + 7, x=xf - gh / 2, y=y))
    # rack guide block in front: two slots along y (racks) around the pinion
    rp = T.pinion_m * T.pinion_z / 2
    gb = _rbox(x1 - 0.01, x1 + 7, -T.body_hw, T.body_hw, T.pinch[2] - rp - 6.5, T.pinch[2] + rp + 6.5, 2.0)
    for s in (1, -1):
        zr = T.pinch[2] + s * rack_centre_off()
        gb = gb.cut(box(x1 + 1.0, x1 + 7.5, -T.body_hw - 1, T.body_hw + 1, zr - 2.1, zr + 2.1))
    gb = gb.cut(cyl_x(rp + T.pinion_m * 1.6, x1 + 0.6, x1 + 8, z=T.pinch[2]))
    gb = gb.cut(box(xf - 0.5, x1 + 4.6, -4.2, 4.2, zb - 8, T.pinch[2]))
    body = body.union(gb)
    return _hub_holes(body, 2.0, x0 + 3)


def rack_centre_off() -> float:
    """Rack centre line from the pinion axis: the tooth tips (rack bottom face) reach 1 module inside the pitch
    circle, the gaps 1.25 module beyond it (standard 0.8 module rack, 1.8 mm whole depth)."""
    T = D.TOOL
    return T.pinion_m * T.pinion_z / 2 - T.pinion_m + 1.9


def tool_lid() -> cq.Workplane:
    """Closes the gripper servo pocket from below and pushes the case up against the pocket top (2 x M2 x 8);
    a slot lets the servo cable out.  Tool-body frame."""
    T = D.TOOL
    gw, gl, gh = D.GRIP_SERVO.body[1], D.GRIP_SERVO.body[0], D.GRIP_SERVO.body[2]
    xf, zb = T.body_x[1] - 2, T.body_z[0]
    zc = T.pinch[2] + 5.9
    plate = _rbox(xf - gh - 3.0, xf + 1.0, -T.body_hw, T.body_hw, zb - 2.0, zb, 1.5)
    boss = box(xf - gh + 1.0, xf - 1.0, -gw / 2 + 1.0, gw / 2 - 1.0, zb - 0.1, zc - gl / 2 - 0.1)
    lid = plate.union(boss)
    et = xf - D.GRIP_EAR_BELOW_TOP                                      # the ears hang down to the lid: relief
    lid = lid.cut(box(et - D.GRIP_EAR_T - 0.4, et + 0.4, -gw / 2 - 0.5, gw / 2 + 0.5, zb - 1.0, zc))
    for y in (-(T.body_hw - 3.5), T.body_hw - 3.5):
        lid = lid.cut(cyl_z(M2_CLR / 2, zb - 3, zb + 1, x=xf - gh / 2, y=y)).cut(cyl_z(M2_HEAD / 2, zb - 3, zb - 1.2, x=xf - gh / 2, y=y))
    lid = lid.cut(box(xf - gh - 2.0, xf - gh + 0.5, -3.0, 3.0, zb - 3, zb + 1))        # servo cable
    return lid


def finger() -> cq.Workplane:
    """Finger tube: push fit in the tool socket; holds the nib carrier (slides 1 mm onto an FSR 400)."""
    T = D.TOOL
    L = T.finger_x[1] - T.finger_x[0] + 4
    f = cyl_x(T.finger_d / 2, 0, L).faces(">X").edges().chamfer(1.5)
    f = f.cut(cyl_x(T.nib_d / 2 + 0.25, 4.0, L + 1)).cut(cyl_x(2.0, -1, 5))
    f = f.cut(box(L - 12, L - 9, -T.finger_d, T.finger_d, -0.6, 0.6))       # retaining clip slot
    return f


def grip_jaw() -> cq.Workplane:
    """Rack + jaw finger (both jaws are this part, the lower one turned 180 deg about the pinch line)."""
    T = D.TOOL
    rp = T.pinion_m * T.pinion_z / 2
    x1 = T.body_x[1]
    zr = T.pinch[2] + rack_centre_off()                 # rack centre (upper jaw)
    # the rack ends 18 mm out: the bumper's ArUco ears start 21.8 mm off the phone's centre line, and the racks
    # pass beside them when the head is put on the port (desk.analysis checks the plug poses)
    rack = box(x1 + 1.3, x1 + 7.2, -T.body_hw + 2, T.rack_end, zr - 1.9, zr + 1.9)
    pitch = math.pi * T.pinion_m
    y = -T.body_hw + 3
    while y < T.rack_end - 1:                             # gaps 0.3 mm wider than half a pitch: backlash
        rack = rack.cut(box(x1 + 1.0, x1 + 7.5, y - 0.15, y + pitch / 2 + 0.15, zr - 2.0, zr - 1.9 + 1.8))
        y += pitch
    gap = T.jaw_open / 2
    fy0 = gap
    # the finger reaches GRIP_H below and above the pinch line, so the two jaws (one turned 180 deg about the
    # pinch line) face each other over the same 2 x GRIP_H band
    jawf = box(x1 + 7.2 - 0.01, T.pinch[0] + 8, fy0, fy0 + 4.0, T.pinch[2] - GRIP_H, zr + 1.9)
    jawf = jawf.union(box(x1 + 3, x1 + 7.3, fy0, T.rack_end, zr - 1.9, zr + 1.9))
    # 0.8 mm pocket for a TPU pad on the inner face, symmetric about the pinch line
    return rack.union(jawf).cut(box(T.pinch[0] - 6, T.pinch[0] + 6, fy0 - 1, fy0 + 0.8, T.pinch[2] - GRIP_H + 1.5, T.pinch[2] + GRIP_H - 1.5))


GRIP_H = 8.0                                             # jaw finger half height about the pinch line


def grip_pinion() -> cq.Workplane:
    T = D.TOOL
    g = involute_gear(T.pinion_m, T.pinion_z, 4.0, bore=0.0)
    g = g.cut(cyl_z(1.2, -1, 6))                         # SCS0009 horn screw; spline bore drilled to fit
    return g


# ----------------------------------------------------------------------------- desk furniture
def desk_sleeve() -> cq.Workplane:
    """Grip flag for the round magnetic head, for the desk gripper (TPU 95A, printed flat on the flag face).
    Head frame: z = head axis toward the magnet face, origin on the face.  A split tube clamps the head body
    (M2 pinch screw), a flat flag D.SLEEVE.t thick stands out sideways (-y) in the head's y-z plane; the jaws
    close on it along x.  The cable leaves the head's back through the tube."""
    S = D.SLEEVE
    tube = cyl_z(CH.HEAD_D / 2 + 2.2, -CH.HEAD_L, -2.0)
    flag = box(-S.t / 2, S.t / 2, S.flag_y[0], S.flag_y[1], S.flag_z[0], S.flag_z[1]).edges("|X").fillet(3.0)
    body = tube.union(flag)
    body = body.cut(cyl_z(CH.HEAD_D / 2 + 0.15, -CH.HEAD_L - 1.0, 1.0))
    body = body.cut(box(-0.6, 0.6, 0.0, 10.0, -CH.HEAD_L - 1, -1.0))             # clamp split
    body = body.cut(cyl_x(1.1, -20, 20, y=CH.HEAD_D / 2 + 1.2, z=-CH.HEAD_L / 2))  # M2 pinch screw
    return body


def dock() -> cq.Workplane:
    """Shallow magnetic seat for the head (face down onto a 10 x 1 mm steel disc, 2 mm deep with a lead-in):
    the sleeve's flag stands out above it for the gripper.  Origin = dock base centre on the plate."""
    top = D.DESK.dock_cup_top
    base = box(-30, 30, -30, 30, 0, 6.0).edges("|Z").fillet(6.0)
    post = cyl_z(8.0, 5.0, top - 8)
    cup = cyl_z(9.0, top - 10, top).edges(">Z").fillet(1.0)
    d = base.union(post).union(cup)
    d = d.cut(cyl_z(CH.HEAD_D / 2 + 0.4, top - 2.0, top + 1)).cut(cyl_z(CH.HEAD_D / 2 + 1.6, top - 0.8, top + 1))
    d = d.cut(cyl_z(5.1, top - 3.2, top - 1.9))                                     # steel disc under the face
    for x in (-21.0, 21.0):
        for y in (-21.0, 21.0):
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
    holes += [(dx + x, dy + y, M4_CLR) for x in (-21, 21) for y in (-21, 21)] + [(dx, dy + 30, 10.0)]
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
    out.update(shoulder())
    out.update(link(A.L2, "desk_upper_arm"))
    out.update(link(A.L3, "desk_forearm", xb=D.U_LEN))
    out.update(wrist())
    out["desk_joint_cap"] = joint_cap()
    out["desk_clamp_rail"] = clamp_rail()
    out["desk_clamp_jaw"] = clamp_jaw()
    out["desk_clamp_pad"] = clamp_pad()
    out["desk_tool_body"] = tool_body()
    out["desk_finger"] = finger()
    out["desk_grip_jaw"] = grip_jaw()
    out["desk_grip_pinion"] = grip_pinion()
    out["desk_riser"] = riser()
    out["desk_tool_lid"] = tool_lid()
    out["desk_dock"] = dock()
    out["desk_sleeve"] = desk_sleeve()
    out["desk_mast_base"] = mast_base()
    out["desk_mast_head"] = mast_head()
    return out
