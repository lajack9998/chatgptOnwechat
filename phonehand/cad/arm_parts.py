"""Wrist cardan, forearm servo bank (14 x STS3215), capstans, tensioners, elbow stand, eye head.

Forearm frame F: origin = wrist centre, +x towards the hand, +z dorsal, +y radial (right arm).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cadquery as cq
import numpy as np

from ..model import params as P
from .lib import BIG, box, cyl_x, cyl_y, cyl_z, involute_gear, place, rod, rrect_loft, sector_y, union_all

FA = P.FOREARM
W = P.WRIST
SL, SW, SH = P.STS3215.body
S9 = P.SCS0009.body


from ..cad_geometry import CAPSTAN_Z0, DEV_EAR, SERVO_TOP, shaft_xy, slot_center  # noqa: E402
FRONT_X = -26.0
REAR_X = -FA.length


# ----------------------------------------------------------------------------- wrist
# wrist drive geometry (forearm / ring frame at dev = 0, origin on the wrist centre)
FA_LUG = (W.ring_od / 2 + W.fa_gap, W.ring_od / 2 + W.fa_gap + W.lug_t)       # forearm lugs |z|
PALM_LUG = (W.ring_od / 2 + W.palm_gap, W.ring_od / 2 + W.palm_gap + W.lug_t)  # palm lugs |y|
FLEX_DISC_T = 4.5
FLEX_LOOP_Y = -(PALM_LUG[1] + FLEX_DISC_T / 2)   # flexion pulley groove plane (palm fork, -y side)
FLEX_STOP_X = (-16.0, -11.0)         # flexion-loop Bowden stops on the ring legs
FLEX_STOP_Z = W.r_pulley + 0.25      # strand height (= groove radius)


def wrist_ring() -> cq.Workplane:
    """Cardan ring: deviation pins (z) run in the forearm fork, flexion pins (y) in the palm fork.

    Carries (a) the Bowden stops of the flexion tendon loop on the -y side, so the loop does not
    change length when the wrist deviates, and (b) the ball-stud ear of the deviation pushrod (+y).
    The legs and the ear stay behind the ring (x < -4) and below the forearm lugs (|z| < FA_LUG[0]).
    """
    R = W.ring_od / 2
    r = cyl_x(R, -5.0, 5.0).cut(cyl_x(W.ring_id / 2, -6, 6))
    r = r.edges().fillet(1.0)
    x0, x1 = FLEX_STOP_X
    zt = FA_LUG[0] - 0.4
    for s in (1, -1):
        za, zb = sorted((s * 7.5, s * zt))
        arm = box(x0, -3.5, -PALM_LUG[0] + 0.5, -7.0, za, zb)          # behind the ring, inside the palm lug
        # keep the arm in the rear sector (or close to the axis) so its flexion sweep stays out of the palm
        arm = arm.intersect(sector_y(0.0, 120.0, 240.0, R=60.0).union(cyl_y(11.5, -BIG, BIG)))
        zc, zd = sorted((s * 12.4, s * zt))
        leg = box(x0, x1, FLEX_LOOP_Y - 3.6, -PALM_LUG[0] + 0.5, zc, zd)  # out past the palm lug, at the rear
        r = r.union(arm.union(leg).edges("|Z").fillet(1.0))
    ex, ey, ez = DEV_EAR
    ear = box(ex - 3.5, -3.5, ey - 3.0, ey + 2.8, 2.0, ez).edges("|Z").fillet(1.0)
    ear = ear.union(box(-8.0, -3.5, W.ring_id / 2 - 1.0, ey + 2.8, 2.0, ez))      # web onto the ring
    r = r.union(ear)
    r = r.cut(cyl_x(W.ring_id / 2, -20, 6))                       # keep the sheath bore clear
    for s in (1, -1):
        z = s * FLEX_STOP_Z
        r = r.cut(cyl_x(P.SHEATH_OD / 2 + 0.03, x0 - 1, x0 + 4.0, y=FLEX_LOOP_Y, z=z))   # sheath pocket
        r = r.cut(cyl_x(P.TENDON_HOLE / 2, x0 - 1, x1 + 1, y=FLEX_LOOP_Y, z=z))          # strand exit
    r = r.cut(cyl_z(1.25, 2.5, ez + 1, x=ex, y=ey))               # M3 ball stud, tapped 2.5
    r = r.cut(cyl_y((W.pin_d - 0.1) / 2, -BIG, BIG))       # flexion pins (press in ring)
    r = r.cut(cyl_z((W.pin_d - 0.1) / 2, -BIG, BIG))       # deviation pins (press in ring)
    return r


def forearm_wrist_fork() -> cq.Workplane:
    lug_in, lug_out = FA_LUG
    lr = W.lug_r
    flange = box(FRONT_X - 6.0, FRONT_X, -40.0, 40.0, -30.0, 30.0).edges("|X").fillet(8.0)
    out = flange
    for s in (1, -1):
        z0, z1 = sorted((s * lug_in, s * lug_out))
        # behind the boss the lug narrows to |y| <= 5 so the deviated lug clears the palm at full extension
        lug = box(FRONT_X - 1.0, -16.0, -lr, lr, z0, z1).union(box(-16.5, 0.0, -5.0, 5.0, z0, z1)) \
            .union(cyl_z(lr, z0, z1))
        # flare into the flange (gusset) for stiffness
        g0, g1 = sorted((s * lug_in, s * 30.0))
        lug = lug.union(box(FRONT_X - 1.0, FRONT_X + 6.0, -lr - 4, lr + 4, g0, g1))
        out = out.union(lug)
    out = out.cut(cyl_x(W.ring_id / 2 + 0.5, FRONT_X - 8, FRONT_X + 1))      # sheath bundle
    out = out.cut(cyl_z((W.pin_d + 0.25) / 2, -BIG, BIG))                      # running fit on dev pins
    for w in wrist_windows(FRONT_X - 8, FRONT_X + 7):                         # pushrod / flex-stop windows
        out = out.cut(w)
    for y in (-32.0, 32.0):
        for z in (-22.0, 22.0):
            out = out.cut(cyl_x(1.7, FRONT_X - 7, FRONT_X + 1, y=y, z=z))       # M3 into front tray inserts
            out = out.cut(cyl_x(3.0, FRONT_X - 7, FRONT_X - 3.5, y=y, z=z))
    return out


def wrist_windows(x0: float, x1: float) -> List[cq.Workplane]:
    """Openings in the wrist fork flange / tray front: +y deviation pushrod, -y flexion stops + sheaths
    (the ring bracket swings into the flange plane at full deviation)."""
    return [box(x0, x1, 12.0, 37.0, -8.0, 24.0).edges("|X").fillet(3.0),
            box(x0, x1, -38.0, -12.0, -18.6, 18.6).edges("|X").fillet(3.0)]


# ----------------------------------------------------------------------------- forearm trays
def _section(x: float, w: float = None, h: float = None):
    return (x, w or FA.width, h or FA.height, 0.0)


def forearm_outer() -> cq.Workplane:
    st = [(FRONT_X, 80.0, 60.0, 0.0), (-90.0, 88.0, 64.0, 0.0), (-170.0, 90.0, 66.0, 0.0),
          (REAR_X, 84.0, 62.0, 0.0)]
    return rrect_loft(st, n=4.0)


TRAY_SPLIT_Z = SERVO_TOP - 2.0      # tray / cover parting plane


def forearm_cavity() -> List[cq.Workplane]:
    wall = FA.wall
    cuts = []
    # inner volume above the floor (servos + capstans + sheaths)
    inner = rrect_loft([(FRONT_X + wall, 80.0 - 2 * wall, 60.0 - 2 * wall, 0.0),
                        (-90.0, 88.0 - 2 * wall, 64.0 - 2 * wall, 0.0),
                        (-170.0, 90.0 - 2 * wall, 66.0 - 2 * wall, 0.0),
                        (REAR_X + wall, 84.0 - 2 * wall, 62.0 - 2 * wall, 0.0)], n=4.0)
    floor = box(-BIG, BIG, -BIG, BIG, -BIG, FA.floor_z + 2.4)
    cuts.append(inner.cut(floor))
    cuts.append(cyl_x(12.5, FRONT_X - 1, FRONT_X + wall + 1))                  # bundle exit
    cuts += wrist_windows(FRONT_X - 1, FRONT_X + wall + 1)
    cuts.append(cyl_x(4.0, REAR_X - 1, REAR_X + wall + 1, y=0.0, z=-8.0))     # power / bus cable gland
    return cuts


def servo_cradles() -> List[cq.Workplane]:
    """Ribs between servos (pockets 0.4 mm over the STS3215 body), with M3 clamp-strap bosses."""
    adds = []
    z0 = FA.floor_z + 2.4
    for row in range(FA.rows):
        x, _ = slot_center(row, 1)
        for k in (-1, 1):                                   # transverse ribs fore & aft of each row
            xr = x + k * (SL / 2 + 1.2)
            adds.append(box(xr - 1.0, xr + 1.0, -40.0, 40.0, z0, z0 + 12.0))
        for yb in (-FA.col_pitch * 1.5 - 1.6, -FA.col_pitch / 2, FA.col_pitch / 2, FA.col_pitch * 1.5 + 1.6):
            adds.append(box(x - SL / 2 - 1.0, x + SL / 2 + 1.0, yb - 0.9, yb + 0.9, z0, z0 + 12.0))
    return adds


def strap_boss_holes() -> List[cq.Workplane]:
    out = []
    z0 = FA.floor_z
    for row in range(FA.rows):
        x, _ = slot_center(row, 1)
        for y in (-FA.col_pitch * 1.5 - 4.2, FA.col_pitch * 1.5 + 4.2):
            out.append((x - SL / 2 + 5.0, y))
    return out


def forearm_body() -> cq.Workplane:
    body = forearm_outer()
    for c in forearm_cavity():
        body = body.cut(c)
    for a in servo_cradles():
        body = body.union(a.intersect(forearm_outer()))
    # strap bosses (columns from the floor up to the servo top) on both side walls
    for (x, y) in strap_boss_holes():
        boss = cyl_z(4.0, FA.floor_z + 1, SERVO_TOP - 0.5, x=x, y=y).intersect(forearm_outer())
        body = body.union(boss).cut(cyl_z(2.0, SERVO_TOP - 7.0, SERVO_TOP + 1, x=x, y=y))  # M3 insert
    # inserts for the wrist fork flange
    for y in (-32.0, 32.0):
        for z in (-22.0, 22.0):
            body = body.cut(cyl_x(2.1, FRONT_X - 1, FRONT_X + 6.0, y=y, z=z))
    # elbow-stand interface: 4 x M4 heat-set (OD 5.6) under the rear tray
    for x in (-205.0, -245.0):
        for y in (-22.0, 22.0):
            body = body.union(cyl_z(5.5, FA.floor_z + 1, FA.floor_z + 9, x=x, y=y).intersect(forearm_outer()))
            body = body.cut(cyl_z(2.8, -BIG, FA.floor_z + 8.0, x=x, y=y))
    # left-shoulder interface on the dorsal cover (the holding arm is semi-supinated): 4 x M4 heat-set
    # (OD 5.6, 5.7 long) in short bosses hanging from the cover roof, same pattern as the tray
    for x in (-205.0, -245.0):
        for y in (-22.0, 22.0):
            body = body.union(cyl_z(5.0, 24.0, BIG, x=x, y=y).intersect(forearm_outer()))
            body = body.cut(cyl_z(2.8, 25.0, BIG, x=x, y=y))
    # tray <-> cover screw columns (M3) in the four corners of each tray half
    for x in (FRONT_X - 12.0, FA.split_x + 12.0, FA.split_x - 12.0, REAR_X + 12.0):
        for y in (-38.0, 38.0):
            col = cyl_z(4.0, FA.floor_z + 1, TRAY_SPLIT_Z + 12.0, x=x, y=y).intersect(forearm_outer())
            body = body.union(col)
            body = body.cut(cyl_z(1.25, TRAY_SPLIT_Z - 10.0, BIG, x=x, y=y))
    # tray halves joint: 2 x M3 through a lap plate at the split
    return body


def forearm_parts() -> Dict[str, cq.Workplane]:
    body = forearm_body()
    lower = body.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, TRAY_SPLIT_Z))
    upper = body.intersect(box(-BIG, BIG, -BIG, BIG, TRAY_SPLIT_Z, BIG))
    # cover screw counterbores
    for x in (FRONT_X - 12.0, FA.split_x + 12.0, FA.split_x - 12.0, REAR_X + 12.0):
        for y in (-38.0, 38.0):
            upper = upper.cut(cyl_z(1.7, TRAY_SPLIT_Z - 1, BIG, x=x, y=y)).cut(cyl_z(3.1, TRAY_SPLIT_Z + 10.0, BIG, x=x, y=y))
            lower = lower.cut(cyl_z(2.0, TRAY_SPLIT_Z - 6.0, TRAY_SPLIT_Z + 1, x=x, y=y))
    out = {}
    for nm, part in (("tray", lower), ("cover", upper)):
        front = part.intersect(box(FA.split_x, BIG, -BIG, BIG, -BIG, BIG))
        rear = part.intersect(box(-BIG, FA.split_x, -BIG, BIG, -BIG, BIG))
        out[f"forearm_{nm}_front"] = front
        out[f"forearm_{nm}_rear"] = rear
    # joint plates across the split (screwed to both tray halves with 4 x M3)
    return out


def tray_joint_plate() -> cq.Workplane:
    z0 = FA.floor_z + 2.4
    p = box(FA.split_x - 14.0, FA.split_x + 14.0, -20.0, 20.0, z0, z0 + 3.0)
    for x in (FA.split_x - 8.0, FA.split_x + 8.0):
        for y in (-12.0, 12.0):
            p = p.cut(cyl_z(1.7, z0 - 1, z0 + 4, x=x, y=y))
    return p


def servo_strap() -> cq.Workplane:
    """Clamp strap over a row of three servos (screws into the side-wall bosses)."""
    span = FA.col_pitch * 3 + 8.4
    s = box(-5.0, 5.0, -span / 2, span / 2, 0, 3.0).edges("|Z").fillet(1.5)
    for y in (-span / 2 + 4.2 - 0.0, span / 2 - 4.2):
        s = s.cut(cyl_z(1.7, -1, 4, y=y))
    return s


# ----------------------------------------------------------------------------- capstan & tensioner
def capstan() -> cq.Workplane:
    r = FA.capstan_r
    c = cyl_z(r + 2.2, 0.0, 1.2).union(cyl_z(r, 1.2, 5.6)).union(cyl_z(r + 2.2, 5.6, 6.8)) \
        .union(cyl_z(r, 6.8, 11.2)).union(cyl_z(r + 2.2, 11.2, 12.4))
    c = c.cut(cyl_z(FA.horn_d / 2 + 0.2, -1, 0.0))                       # sits on the horn face
    c = c.cut(cyl_z(1.7, -1, 20))                                       # horn screw access
    c = c.cut(cyl_z(3.2, 9.0, 20))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = FA.horn_pcd / 2 * math.cos(a), FA.horn_pcd / 2 * math.sin(a)
        c = c.cut(cyl_z(1.1, -1, 20, x=x, y=y)).cut(cyl_z(2.1, 9.5, 20, x=x, y=y))
    # cable anchors: radial hole at each groove mid-height + vertical M3 grub-screw clamp
    for z, ang in ((3.4, 0.0), (9.0, 180.0)):
        a = math.radians(ang)
        c = c.cut(rod((0.0, 0.0, z), ((r + 3) * math.cos(a), (r + 3) * math.sin(a), z), 0.65))
        xg, yg = 6.2 * math.cos(a), 6.2 * math.sin(a)
        c = c.cut(cyl_z(1.25, z - 1.0, 20, x=xg, y=yg))
    return c


def tensioner_block() -> cq.Workplane:
    """Sheath stop for one capstan: two M5 brass inserts take hollow barrel adjusters."""
    r = FA.capstan_r
    b = box(0.0, 12.0, -(r + 8.0), r + 8.0, 0.0, 16.0).edges("|X").fillet(2.0)
    for y, z in ((r, 3.4 + 4.6), (-r, 9.0 + 4.6)):
        b = b.cut(cyl_x(3.2, -1, 13, y=y, z=z))                         # M5 insert OD 6.4
    for y in (-(r + 4.0), r + 4.0):
        b = b.cut(cyl_z(1.7, -1, 17, x=6.0, y=y))
    return b


def pushrod_horn() -> cq.Workplane:
    h = cyl_z(FA.horn_d / 2 + 2, 0, 4.0).union(
        box(0, FA.pushrod_horn_r + 4, -5, 5, 0, 4.0))
    h = h.cut(cyl_z(FA.horn_d / 2 + 0.2, -1, 1.2))
    h = h.cut(cyl_z(1.7, -1, 5))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        h = h.cut(cyl_z(1.1, -1, 5, x=FA.horn_pcd / 2 * math.cos(a), y=FA.horn_pcd / 2 * math.sin(a)))
    h = h.cut(cyl_z(1.25, -1, 5, x=FA.pushrod_horn_r))                  # M3 ball stud (tapped)
    return h


# ----------------------------------------------------------------------------- elbow stand
STAND_H = 150.0


def stand_base() -> cq.Workplane:
    b = box(-80, 80, -80, 80, 0, 10).edges("|Z").fillet(12)
    b = b.union(cyl_z(34.0, 10, 40))
    b = b.cut(cyl_z(25.4, 12, 41))                                       # column socket (roll)
    b = b.cut(cyl_y(2.6, 0, 80, z=30))                                   # M5 roll clamp screw
    for x in (-62, 62):
        for y in (-62, 62):
            b = b.cut(cyl_z(2.75, -1, 11, x=x, y=y)).cut(cyl_z(5.0, 6, 11, x=x, y=y))   # M5 to the board
    return b


TILT_R = 14.0                      # radius of the tilt index holes around the hinge axis


BALL_Z_ABOVE_COLUMN = 22.0          # ball centre above the column top (left, manual stand)


def stand_column(height: float = STAND_H) -> cq.Workplane:
    """Tube column; spigot fits the base socket.  Left stand: ball-head cup on top."""
    c = cyl_z(25.0, 0, height).cut(cyl_z(19.0, 3.0, height + 1))
    return c


# ----------------------------------------------------------------------------- right powered shoulder
GEAR_M = 1.5
PINION_T = 12
GEAR_T = 36
CENTRE_D = GEAR_M * (PINION_T + GEAR_T) / 2        # 36 mm, 3:1 reduction
SH_HOUSING_H = 45.0
TURRET_AXIS_H = 52.0                                # pitch axis above the housing top


def shoulder_yaw_housing() -> cq.Workplane:
    """Fixed on the column: 6807 bearing seat on the yaw axis + yaw STS3215 driving a 12T pinion."""
    h = box(-34, 34 + CENTRE_D + 14, -34, 34, 0, SH_HOUSING_H).edges("|Z").fillet(8)
    h = h.cut(box(-31.6, 31.6 + CENTRE_D + 14, -31.6, 31.6, 2.4, SH_HOUSING_H - 4.0).edges("|Z").fillet(6))
    h = h.union(cyl_z(18.9, -15.0, 0.0))                                 # spigot into the column
    h = h.union(cyl_z(28.0, SH_HOUSING_H - 10.0, SH_HOUSING_H))          # bearing boss
    h = h.cut(cyl_z(47.05 / 2, SH_HOUSING_H - 7.0, SH_HOUSING_H + 1))   # 6807-2RS (35x47x7)
    h = h.cut(cyl_z(19.0, SH_HOUSING_H - 12.0, SH_HOUSING_H))
    # yaw servo hangs from the lid, shaft up at x = CENTRE_D
    xs = CENTRE_D
    h = h.cut(cyl_z(12.0, SH_HOUSING_H - 5, SH_HOUSING_H + 1, x=xs))     # horn opening
    for dx in (-SL / 2 + 3.5 - FA.servo_shaft_offset, SL / 2 - 3.5 - FA.servo_shaft_offset):
        for dy in (-8.0, 8.0):
            h = h.cut(cyl_z(1.6, SH_HOUSING_H - 5, SH_HOUSING_H + 1, x=xs + dx, y=dy))
    h = h.cut(cyl_y(4.0, -BIG, -30, x=40.0, z=12.0))                    # bus cable
    return h


def shoulder_turret() -> cq.Workplane:
    """Rotates on the 6807: 35 mm journal, 36T yaw gear, platform, pitch clevis with 2 x 608 bearings."""
    t = cyl_z(17.45, -9.0, 0.0)                                          # journal in the bearing bore
    t = t.union(cyl_z(30.0, 0.0, 6.0))
    gear = involute_gear(GEAR_M, GEAR_T, 8.0).translate((0, 0, 6.0))
    t = t.union(gear)
    plat = box(-36, 36, -40, 40, 14.0, 20.0).edges("|Z").fillet(6)
    t = t.union(plat)
    for s in (1, -1):                                                    # clevis cheeks
        y0, y1 = sorted((s * 17.0, s * 27.0))
        cheek = box(-26, 26, y0, y1, 20.0, TURRET_AXIS_H).union(cyl_y(26.0, y0, y1, z=TURRET_AXIS_H))
        t = t.union(cheek)
    t = t.cut(cyl_y(11.0, -BIG, BIG, z=TURRET_AXIS_H))                  # 608ZZ (8x22x7) seats
    t = t.cut(cyl_z(4.0, -10, 21))                                       # cable pass
    # pitch servo plate on the +y cheek, shaft along y, pinion meshing the saddle sector
    t = t.union(box(-30.0 - SL, -10.0, 27.0, 31.0, 20.0, TURRET_AXIS_H + 20.0))
    t = t.cut(cyl_y(12.0, 16.0, 32.0, x=-CENTRE_D, z=TURRET_AXIS_H))       # pinion window through the cheek
    # gravity-compensation spring anchor: clevis + 3 mm pin at spring_A
    ax, az = P.SHOULDER.spring_A
    for s in (1, -1):
        y0, y1 = sorted((s * 5.5, s * 8.5))
        t = t.union(box(ax - 6, ax + 6, y0, y1, 19.0, TURRET_AXIS_H + az + 5.0).edges("|Y").fillet(2.0))
    t = t.cut(cyl_y(1.55, -9.5, 9.5, x=ax, z=TURRET_AXIS_H + az))
    return t


def bearing_insert_608() -> cq.Workplane:
    """Printed bushing that keeps the 22 mm 608 seats concentric (one per cheek)."""
    return cyl_y(11.0, 0, 7.0).cut(cyl_y(4.05, -1, 8))


def shoulder_saddle() -> cq.Workplane:
    """Right forearm saddle with a fixed roll wedge, pitch lug on an 8 mm shaft and 36T sector gear.

    Modelled in the shoulder pitch frame: pitch axis = y through the origin, forearm attaches above.
    """
    lug = box(-14, 25, -9.0, 9.0, 0, 30).union(cyl_y(14.0, -9.0, 9.0))
    # gravity-compensation spring arm: clevis plates reaching back to spring_B (pin 3 mm)
    bx, bz = P.SHOULDER.spring_B
    for sgn in (1, -1):
        y0, y1 = sorted((sgn * 5.5, sgn * 9.0))
        arm = (cq.Workplane("XZ").polyline([(-12.0, 0.0), (-12.0, 24.0), (bx - 5.0, bz + 6.0), (bx - 5.0, bz - 6.0),
                                             (-14.0, -8.0)]).close().extrude(y1 - y0).translate((0, y1, 0)))
        lug = lug.union(arm)
    lug = lug.cut(cyl_y(1.55, -10, 10, x=bx, z=bz))
    sector = involute_gear(GEAR_M, GEAR_T, 7.0).translate((0, 0, -0.2))
    sector = place(sector, _rx90()).translate((0, 9.0, 0))
    sector = sector.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, 18.0))
    lug = lug.union(sector)
    lug = lug.cut(cyl_y(4.05, -BIG, BIG))
    plate = box(-40, 40, -30, 30, 30, 36).edges("|Z").fillet(6)
    s = lug.union(plate)
    for x in (-32.0, -20.0, 20.0, 32.0):         # +-20: right wedge through-bolts, +-32: left wedge bolts
        for y in (-22.0, 22.0):
            s = s.cut(cyl_z(2.2, 25, 37, x=x, y=y))
    return s


def _rx90():
    import numpy as _np
    from ..model.kinematics import rx
    return rx(-90.0)


def pinion() -> cq.Workplane:
    p = involute_gear(GEAR_M, PINION_T, 8.0).union(cyl_z(FA.horn_d / 2 + 2.0, -3.0, 0.0))
    p = p.cut(cyl_z(FA.horn_d / 2 + 0.2, -4, -1.8))
    p = p.cut(cyl_z(1.7, -4, 9))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        p = p.cut(cyl_z(1.1, -4, 9, x=FA.horn_pcd / 2 * math.cos(a), y=FA.horn_pcd / 2 * math.sin(a)))
    return p


def roll_wedge(roll_deg: float) -> cq.Workplane:
    """Fixed roll adapter between the right forearm (ventral face) and the shoulder saddle plate."""
    from ..model.kinematics import rx
    base = box(-40, 40, -30, 30, 0, 4.0)
    top = place(box(-40, 40, -30, 30, 0, 4.0), rx(roll_deg)).translate((0, 0, 4.0 + abs(math.tan(math.radians(roll_deg))) * 30))
    w = base.union(top)
    hull = box(-40, 40, -30, 30, 0, 4.0 + abs(math.tan(math.radians(roll_deg))) * 30 * 2)
    w = w.union(hull.intersect(box(-40, 40, -30, 30, 0, 4.0 + abs(math.tan(math.radians(roll_deg))) * 30)))
    for x in (-20.0, 20.0):
        for y in (-22.0, 22.0):
            w = w.cut(cyl_z(2.2, -1, 60, x=x, y=y))
    return w


def roll_wedge_left(roll_deg: float, face_z: float) -> cq.Workplane:
    """Left (holding) arm roll wedge: saddle plate below, conformal seat for the dorsal cover above.

    Built in the saddle frame (z = 0 on the saddle plate top).  The forearm sits on the plane
    z = mid + y tan(roll) (plate frame tr(0,0,mid) rx(roll)); the cover's curved roof is subtracted so
    it seats over its whole footprint.  Assembly: 4 x M4 along the seat normal (x = +-20) from below up
    into the cover inserts (heads in counterbores that open on the wedge's bottom / +y side), then the
    wedge + forearm onto the saddle with 4 x M4 from under the saddle plate into heat-set inserts in the
    wedge bottom (x = +-32).
    """
    from ..model.kinematics import rx, tr as _tr
    from ..model.scene import FLIP_X, wedge_mid
    mid = wedge_mid(roll_deg)
    Pl = _tr(0, 0, mid) @ rx(roll_deg)
    w = place(box(-40, 40, -40, 40, -80, 3.0), Pl).intersect(box(-40, 40, -30, 30, 0, BIG))
    w = w.edges("|Z").fillet(4.0)
    w = w.cut(place(forearm_outer(), Pl @ _tr(225.0, 0, face_z) @ FLIP_X))
    for x in (-32.0, 32.0):
        for y in (-22.0, 22.0):
            w = w.cut(cyl_z(2.8, -1, 8.0, x=x, y=y))            # M4 heat-set insert, 8 deep
    for x in (-20.0, 20.0):
        for y in (-22.0, 22.0):
            # seat-normal screw: clearance hole through, head counterbore from the bottom up to 8 mm under the seat
            w = w.cut(place(cyl_z(2.2, -80, 5.0, x=x, y=y), Pl))
            w = w.cut(place(cyl_z(4.2, -80, -8.0, x=x, y=y), Pl))
    return w


# ----------------------------------------------------------------------------- eyes / head
E = P.EYES


def eye_housing() -> Dict[str, cq.Workplane]:
    """Stereo 'eyes': two 38 mm UVC boards at 63 mm IPD, M12 lenses through brow-shaped front."""
    Wd, Hd, D = E.ipd + 50.0, 48.0, 40.0
    shell = rrect_loft([(0.0, Wd, Hd, 0.0), (D, Wd - 6, Hd - 6, 0.0)], n=4.0)   # x = looking direction
    shell = shell.cut(rrect_loft([(2.4, Wd - 4.8, Hd - 4.8, 0.0), (D + 1, Wd - 10.8, Hd - 10.8, 0.0)], n=4.0))
    for s in (1, -1):
        y = s * E.ipd / 2
        shell = shell.cut(cyl_x(8.0, -1, 3, y=y))                       # lens aperture (M12 barrel 14 mm)
        for dy in (-E.cam_hole_pitch / 2, E.cam_hole_pitch / 2):
            for dz in (-E.cam_hole_pitch / 2, E.cam_hole_pitch / 2):
                shell = shell.union(cyl_x(2.6, 2.0, 8.0, y=y + dy, z=dz))
                shell = shell.cut(cyl_x(1.0, 1.0, 9.0, y=y + dy, z=dz))   # M2 self-tapping
    shell = shell.cut(cyl_x(1.6, -1, 3, y=0, z=16))                     # status LED
    front = shell.intersect(box(-BIG, D - 8.0, -BIG, BIG, -BIG, BIG))
    back = rrect_loft([(D - 8.0, Wd - 4.4, Hd - 4.4, 0.0), (D, Wd - 6, Hd - 6, 0.0)], n=4.0)
    back = back.cut(rrect_loft([(D - 8.0 - 1, Wd - 9.2, Hd - 9.2, 0.0), (D - 2.4, Wd - 10.6, Hd - 10.6, 0.0)], n=4.0))
    back = back.cut(cyl_x(5.0, D - 4, D + 1, y=0, z=-10))               # USB cables
    # tilt axis bosses on both sides (y), axis through the optical centre
    for s in (1, -1):
        front = front.union(cyl_y(6.0, s * (Wd / 2 - 3.0), s * (Wd / 2 + 2.0)) if s > 0 else
                            cyl_y(6.0, -(Wd / 2 + 2.0), -(Wd / 2 - 3.0)))
    front = front.translate((0, 0, 0))
    front = front.cut(cyl_y(1.5, -BIG, BIG, x=20.0))
    return {"eye_housing_front": front, "eye_housing_back": back}


def neck_yoke() -> cq.Workplane:
    """Tilt yoke (U) carrying the eye housing; bottom bolts to the pan servo horn."""
    Wd = E.ipd + 50.0
    y = box(10.0, 30.0, -(Wd / 2 + 8.0), Wd / 2 + 8.0, -38.0, -32.0)
    for s in (1, -1):
        y0, y1 = sorted((s * (Wd / 2 + 2.5), s * (Wd / 2 + 8.0)))
        y = y.union(box(10.0, 30.0, y0, y1, -38.0, 0.0)).union(
            cq.Workplane().add(cq.Solid.makeCylinder(10.0, y1 - y0, pnt=cq.Vector(20.0, y0, 0.0), dir=cq.Vector(0, 1, 0))))
    y = y.cut(cyl_y(1.6, -BIG, BIG, x=20.0))
    # SCS0009 tilt servo pocket on the +y arm
    y = y.cut(cyl_z(1.1, -40, -30, x=20.0, y=0.0))
    for dx in (-7.0, 7.0):
        y = y.cut(cyl_z(1.1, -40, -30, x=20.0 + dx, y=0.0))
    return y


def neck_base() -> cq.Workplane:
    """Pan servo housing clamped on a 20 mm aluminium mast tube."""
    L9, W9, H9 = S9
    b = box(-18.0, 18.0, -14.0, 14.0, -40.0, 0.0).edges("|Z").fillet(4)
    b = b.cut(box(-L9 / 2 - 0.3, L9 / 2 + 0.3, -W9 / 2 - 0.3, W9 / 2 + 0.3, -H9 + 0.0, 1))
    b = b.union(cyl_z(15.0, -75.0, -40.0)).cut(cyl_z(10.15, -76, -42.0))
    b = b.cut(box(-1.0, 1.0, -BIG, 0, -76, -45))                       # clamp slit
    b = b.cut(cyl_x(1.7, -BIG, BIG, y=-12.0, z=-60.0))                  # M3 clamp screw
    return b


def mast_base() -> cq.Workplane:
    b = box(-60, 60, -60, 60, 0, 8).edges("|Z").fillet(10)
    b = b.union(cyl_z(18.0, 8, 45)).cut(cyl_z(10.15, 9, 46))
    b = b.cut(cyl_x(1.7, -BIG, BIG, z=30))
    for x in (-45, 45):
        for y in (-45, 45):
            b = b.cut(cyl_z(2.75, -1, 9, x=x, y=y))
    return b


def phone_bumper() -> cq.Workplane:
    """TPU bumper with four ArUco 'ears' beyond the phone ends (fingers keep the long sides)."""
    Wp, Hp, Tp = P.PHONE.body
    r = P.PHONE.corner_r
    bw = P.BUMPER_WALL
    outer = cq.Workplane("XY").rect(Wp + 2 * bw, Hp + 2 * bw).extrude(Tp + 2.0).edges("|Z").fillet(r + bw).translate((0, 0, -Tp - 1.0))
    inner = cq.Workplane("XY").rect(Wp, Hp).extrude(Tp).edges("|Z").fillet(r).translate((0, 0, -Tp))
    lip = cq.Workplane("XY").rect(Wp - 3.0, Hp - 3.0).extrude(5).edges("|Z").fillet(r - 1.5).translate((0, 0, -1))
    b = outer.cut(inner).cut(lip)
    b = b.cut(cq.Workplane("XY").rect(Wp - 8.0, Hp - 30.0).extrude(5).translate((0, 0, -Tp - 2)))   # open back
    tag = 12.0                        # 10 mm ArUco DICT_4X4_50 tags on 12 mm ears
    for sx in (-1, 1):
        for sy in (-1, 1):
            x0, x1 = sorted((sx * (Wp / 2 - 2.0), sx * (Wp / 2 - 2.0 - tag)))
            y0, y1 = sorted((sy * (Hp / 2 + 0.6), sy * (Hp / 2 + 0.6 + tag)))
            b = b.union(box(x0, x1, y0, y1, -2.2, 0.6))
    # USB-C port window at the bottom edge centre: the magnetic charging head (9 mm round) seats on the
    # magnetic tip through it (window 13 x 7.4 mm, centred on mid-thickness)
    b = b.cut(box(-6.5, 6.5, -Hp / 2 - 5.0, -Hp / 2 + 1.0, -Tp / 2 - 3.7, -Tp / 2 + 3.7))
    return b


# ----------------------------------------------------------------------------- charging cable
def charger_sleeve() -> cq.Workplane:
    """Grip flag for the round magnetic USB-C head (TPU 95A, printed flat on the flag face).

    Modelled in the head frame (z = head axis toward the magnet face, origin at the face): a tube that
    clamps the head body (split, M2 pinch screw), and a flag PINCH_GAP thick whose mid-plane holds the
    thumb-index pinch point (model.charger.grip_point_in_head).  The cable leaves the head's back through
    a hole in the flag, clear of the pad contact zone.
    """
    from ..model import charger as CH
    import numpy as _np
    g = CH.grip_point_in_head()                    # pinch point, head frame
    H0 = CH.head_in_palm(0.0)
    a_h = H0[:3, :3].T @ CH._PINCH[1]              # pinch axis (flag normal) in the head frame
    w_h = (_np.array([0, 0, 1.0]) - _np.sin(_np.radians(CH.SLEEVE_TILT)) * a_h) / _np.cos(_np.radians(CH.SLEEVE_TILT))
    w_h /= _np.linalg.norm(w_h)
    v_h = _np.cross(a_h, w_h)
    # flag: plate in the (w, v) plane through g, from 9 mm behind the pinch point to the tube
    F = _np.eye(4)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = w_h, v_h, a_h, g
    t = CH.PINCH_GAP / 2
    flag = place(box(-9.0, CH.FLAG_REACH, -7.0, 7.0, -t, t).edges("|Z").fillet(3.0), F)
    tube_len = 18.0
    tube = cyl_z(CH.HEAD_D / 2 + 2.2, -CH.HEAD_FWD - tube_len / 2 - 2.0, -2.0)
    body = flag.union(tube)
    body = body.cut(cyl_z(CH.HEAD_D / 2 + 0.15, -CH.HEAD_L - 1.0, 1.0))          # head body, snug fit
    body = body.cut(cyl_z(2.6, -60.0, -CH.HEAD_L + 2.0))                           # cable + strain relief
    body = body.cut(box(-0.6, 0.6, 0.0, 10.0, -CH.HEAD_FWD - tube_len, -1.0))      # clamp split
    body = body.cut(cyl_x(1.1, -20, 20, y=CH.HEAD_D / 2 + 1.2, z=-CH.HEAD_FWD - 4.0))   # M2 pinch screw
    return body


def charger_dock() -> cq.Workplane:
    """Cable dock: base plate (4 x M4 into the board), post and an angled cup with a steel disc at the
    bottom (holds the head by its magnet).  Modelled in the workcell frame, origin moved to the base
    centre under the cup."""
    from ..model import charger as CH
    H = CH.DOCK_HEAD
    bx, by = float(H[0, 3]), float(H[1, 3])
    L = np.eye(4)
    L[:3, 3] = (-bx, -by, 0.0)
    Hl = L @ H                                     # head pose relative to the base centre
    cup = place(cyl_z(CH.HEAD_D / 2 + 3.0, -4.0, 9.0), Hl)                    # around the face end
    cup = cup.cut(place(cyl_z(CH.HEAD_D / 2 + 0.6, -20.0, 0.0), Hl))         # head pocket (face at 0)
    cup = cup.cut(place(cyl_z(5.1, 0.0, 1.2), Hl))                            # 10 x 1 mm steel disc
    cup = cup.cut(place(cyl_z(CH.HEAD_D / 2 + 2.0, -12.0, -3.0), Hl).cut(place(cyl_z(CH.HEAD_D / 2 + 0.6, -12.0, -3.0), Hl)))
    zc = float(Hl[2, 3])
    post = cyl_z(7.0, 4.0, zc - 2.0)
    base = box(-30, 30, -30, 30, 0, 6.0).edges("|Z").fillet(6.0)
    for x in (-21.0, 21.0):
        for y in (-21.0, 21.0):
            base = base.cut(cyl_z(2.2, -1, 7, x=x, y=y)).cut(cyl_z(4.0, 3.5, 7, x=x, y=y))
    d = base.union(post).union(cup)
    # keep the pocket open where the post meets the cup
    d = d.cut(place(cyl_z(CH.HEAD_D / 2 + 0.6, -20.0, 0.0), Hl))
    return d
