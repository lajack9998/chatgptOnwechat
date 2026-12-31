"""Wrist cardan, forearm servo bank (14 x STS3215), capstans, tensioners, elbow stand, eye head.

Forearm frame F: origin = wrist centre, +x towards the hand, +z dorsal, +y radial (right arm).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cadquery as cq
import numpy as np

from ..model import params as P
from ..model import sts3215 as SV
from .lib import BIG, box, cyl_x, cyl_y, cyl_z, involute_gear, place, rod, rrect_loft, sector_y, union_all

FA = P.FOREARM
W = P.WRIST
SL, SW, SH = P.STS3215.body
M3_CLR_R, M3_CSK_R = 1.6, 3.0           # horn screws: M3 countersunk, ISO 7046 / 10642
BOSS_R = 9.7                           # what stands on a servo's horn (disc 19.95)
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
    """Wrist fork: lugs on the deviation pins and a flange (x -32..-26) bolted to the tray front wall with
    4 x M3 (heads on the front, heat-set inserts in bosses behind the wall, clear of the first servo row)."""
    lug_in, lug_out = FA_LUG
    lr = W.lug_r
    flange = box(TRAY_FRONT_X, FRONT_X, -FLANGE_HALF_Y, FLANGE_HALF_Y, -30.0, 30.0).edges("|X").fillet(8.0)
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
    out = out.cut(bundle_opening(TRAY_FRONT_X - 2, FRONT_X + 1))
    out = out.cut(cyl_z((W.pin_d + 0.25) / 2, -BIG, BIG))                      # running fit on dev pins
    for w in wrist_windows(TRAY_FRONT_X - 2, FRONT_X + 7):                    # pushrod / flex-stop windows
        out = out.cut(w)
    for y, z in FORK_SCREWS:
        out = out.cut(cyl_x(1.7, TRAY_FRONT_X - 1, FRONT_X + 1, y=y, z=z))     # M3 clearance
        out = out.cut(cyl_x(3.0, FRONT_X - 3.0, FRONT_X + 1, y=y, z=z))        # head counterbore 3 deep
    return out


def bundle_opening(x0: float, x1: float) -> cq.Workplane:
    """Tendon sheath bundle passage to the cardan ring bore: a slot below the fork lugs (|z| < 17)."""
    return box(x0, x1, -11.0, 11.0, -11.0, FA_LUG[0] - 1.5).edges("|X").fillet(4.0)


def wrist_windows(x0: float, x1: float) -> List[cq.Workplane]:
    """Openings in the wrist fork flange / tray front: +y deviation pushrod, -y flexion stops + sheaths
    (the ring bracket swings into the flange plane at full deviation).  Up to z 27 the windows also pass the
    sheaths of the rear servo rows, which run over the capstans of the front rows."""
    return [box(x0, x1, 12.0, 37.0, -8.0, 27.0).edges("|X").fillet(3.0),
            box(x0, x1, -38.0, -12.0, -18.6, 27.0).edges("|X").fillet(3.0)]


# ----------------------------------------------------------------------------- forearm trays
# Layout (forearm frame, mm):  fork flange x -32..-26 | tray front wall -34.4..-32 | fork screw bosses to -38.4 |
# row-0 sheath stops -42.6..-35.6 | 5 servo rows at row0_x - 47 k (body 45.4 long, 1.6 mm between rows for a
# 1.2 mm rib) | rear wall.  The servos stand 7.7 mm above the floor (servo_cradles): their bus plugs and the
# wires are on the underside.  Below the parting plane the bay is a flat-floored box (inner +-44.8): the outer
# servo columns (|y| <= 38.85) clear the side walls by 6 mm, which hold the screw columns (|y| 42.5).  Above,
# the cover is a squarer super-ellipse (n = 6) that clears the outer capstans' flanges.  A 2.5 mm deck across
# the servo tops clamps every servo, carries the sheath stops of all capstans and ties both tray halves.
TRAY_FRONT_X = FRONT_X - 6.0          # the fork flange sits in front of the trays
FLANGE_HALF_Y = 46.0
BAY_IN = 44.8                         # lower bay inner half-width
BAY_OUT = BAY_IN + FA.wall
BAY_TOP = 12.0                        # the lower bay's box section ends here (cover skirt above the parting plane)
COL_Y = 42.5                          # screw columns in the bay side walls (servo faces at |y| 38.9)
COL_R = 3.2
FORK_SCREWS = [(y, z) for y in (-41.5, 41.5) for z in (-22.0, 2.0)]
DECK_T = 3.0                          # deck plate on the servo tops (z SERVO_TOP .. +3; capstans 0.5 above)
BAR_T = 7.0                           # sheath-stop bar thickness along x
BAR_DX = 25.9                         # bar rear face at row_x + BAR_DX: 1.2 mm in front of the capstan flange
                                      # (row_x + 24.7); the row-0 bar ends 1.2 mm behind the front wall
GROOVE_Z = (CAPSTAN_Z0 + 4.3, CAPSTAN_Z0 + 9.9)     # capstan groove mid-planes (low: +r strand, high: -r strand)
BAR_TOP = GROOVE_Z[1] + 3.2 + 1.5
SPLICE_Y = (-30.0, 30.0)              # floor splice lugs at the tray split (bolt axis y, z)
SPLICE_Z = FA.floor_z - 3.5
SPLICE_HALF = 9.0                     # lug length each side of the split (M3 x 20 bolt + nyloc)
STAND_PADS = [(x, y) for x in (-205.0, -245.0) for y in (-22.0, 22.0)]   # elbow-stand interface (both arms)
PAD_H = 4.0                           # right arm: pads under the floor, seated in pockets of the roll wedge


def row_x(row: int) -> float:
    return slot_center(row, 1)[0]


def deck_columns() -> List[Tuple[float, float]]:
    return [(row_x(r) + 14.0, s * COL_Y) for r in range(FA.rows) for s in (-1, 1)]


# The cover is split 41 mm in front of the tray split, so the rear cover bridges the tray joint as a bolted
# splice (its columns at split_x + 8 / - 5.5 sit in the front and the rear tray): the two tray halves are held
# by the rear cover and the deck together, not by the 3 mm deck alone.  Every piece still fits a 256 mm bed.
COVER_SPLIT_X = FA.split_x + 41.0


def cover_columns() -> List[Tuple[float, float]]:
    """Tray <-> cover M3 columns: two per side in each cover piece and each tray half, clear of the deck
    columns and sheath bars."""
    xs = (TRAY_FRONT_X - 15.3, COVER_SPLIT_X + 8.0, FA.split_x + 8.0, FA.split_x - 5.5, REAR_X + 16.0)
    return [(x, s * COL_Y) for x in xs for s in (-1, 1)]


def strands(row: int) -> List[Tuple[float, float]]:
    """(y, z) of the tendon strands leaving the capstans of a row toward the wrist (sheath stop positions)."""
    out = []
    for name, (r, c) in P.CAPSTANS.items():
        if r != row or name == "wrist_b":
            continue
        _, sy = shaft_xy(r, c)
        out += [(sy + FA.capstan_r, GROOVE_Z[0]), (sy - FA.capstan_r, GROOVE_Z[1])]
    return out


def forearm_outer() -> cq.Workplane:
    st = [(TRAY_FRONT_X, 90.0, 60.0, 0.0), (-90.0, 92.0, 64.0, 0.0), (-170.0, 92.0, 66.0, 0.0),
          (REAR_X, 88.0, 62.0, 0.0)]
    bay = box(REAR_X, TRAY_FRONT_X, -BAY_OUT, BAY_OUT, FA.floor_z, BAY_TOP).edges("|X").fillet(4.0)
    # flat underside at the floor plane (only the stand pads and the splice lugs go below)
    return rrect_loft(st, n=6.0).union(bay).cut(box(-BIG, BIG, -BIG, BIG, -BIG, FA.floor_z))


def forearm_inner() -> cq.Workplane:
    wall = FA.wall
    # the front wall (x TRAY_FRONT_X - wall .. TRAY_FRONT_X) stays: the sheath bundle and the wrist windows are
    # cut through it (forearm_cavity), the fork flange bolts on its front face
    inner = rrect_loft([(TRAY_FRONT_X - wall, 90.0 - 2 * wall, 60.0 - 2 * wall, 0.0),
                        (-90.0, 92.0 - 2 * wall, 64.0 - 2 * wall, 0.0),
                        (-170.0, 92.0 - 2 * wall, 66.0 - 2 * wall, 0.0),
                        (REAR_X + wall, 88.0 - 2 * wall, 62.0 - 2 * wall, 0.0)], n=6.0)
    bay = box(REAR_X + wall, TRAY_FRONT_X - wall, -BAY_IN, BAY_IN, FA.floor_z + 2.4, BAY_TOP - wall)
    return inner.union(bay).cut(box(-BIG, BIG, -BIG, BIG, -BIG, FA.floor_z + 2.4))


TRAY_SPLIT_Z = SERVO_TOP - 2.0      # tray / cover parting plane


def forearm_cavity() -> List[cq.Workplane]:
    wall = FA.wall
    cuts = [forearm_inner()]
    cuts.append(bundle_opening(TRAY_FRONT_X - wall - 1, TRAY_FRONT_X + 1))
    cuts += wrist_windows(TRAY_FRONT_X - wall - 1, TRAY_FRONT_X + 1)
    cuts.append(cyl_x(4.0, REAR_X - 1, REAR_X + wall + 1, y=0.0, z=-8.0))     # power / bus cable gland
    return cuts


def servo_cradles() -> List[cq.Workplane]:
    """What the servos stand in: locating ribs between the rows (1.2 thick in the 1.6 mm gap), between the columns
    and outside the outer columns (0.25-0.3 mm per side), and under every servo two rails (its rear plateau) and
    ledges on the ribs beside its plugs (its rear face), 7.7 mm above the floor.  The bus plugs sit between the
    ledges, the wires run between and beside the rails and through windows in the ribs."""
    z0 = FA.floor_z + 2.4
    z_plate, z_tabs = CAPSTAN_Z0 - SV.REAR_PLATE, CAPSTAN_Z0 - SV.REAR_TABS
    top = z_tabs + 9.0
    ribs, wins = [], []
    ys = [k * FA.col_pitch for k in (-1, 0, 1)]
    for row in range(FA.rows):
        xr = row_x(row) + 23.5
        ribs.append(box(xr - 0.6, xr + 0.6, -BAY_IN, BAY_IN, z0, top))
        wins += [box(xr - 2, xr + 2, y - 5.0, y + 5.0, z0, z_plate - 0.7) for y in ys]
    yo = FA.col_pitch + SW / 2 + 0.9
    lines = (-yo, -FA.col_pitch / 2, FA.col_pitch / 2, yo)
    for yb in lines:
        ribs.append(box(REAR_X, TRAY_FRONT_X, yb - 0.6, yb + 0.6, z0, top))
    for row in range(FA.rows):
        xs = row_x(row) + FA.servo_shaft_offset               # the shafts of this row
        wins += [box(xs - 5.0, xs + 6.0, yb - 2, yb + 2, z0, z_plate - 0.7) for yb in lines[1:3]]
    out = [union_all(ribs)]
    for w in wins:
        out[0] = out[0].cut(w)
    for row in range(FA.rows):
        xs = row_x(row) + FA.servo_shaft_offset
        for y in ys:
            if (row, int(round(y / FA.col_pitch)) + 1) == (4, 1):
                continue                                      # the electronics board's slot
            for s in (1, -1):
                out.append(box(xs - 29.5, xs - 19.5, y + s * 7.0 - 2.0, y + s * 7.0 + 2.0, z0, z_plate))
                y0, y1 = sorted((y + s * 10.4, y + s * (SW / 2 + 0.6)))
                out.append(box(xs - 18.0, xs - 8.0, y0, y1, z0, z_tabs))
    return out


def forearm_body() -> cq.Workplane:
    body = forearm_outer()
    for c in forearm_cavity():
        body = body.cut(c)
    outer = forearm_outer()
    for a in servo_cradles():
        body = body.union(a.intersect(outer))
    # deck columns (M3 heat-set at the top, the deck screws down onto the servo tops)
    for (x, y) in deck_columns():
        body = body.union(cyl_z(COL_R, FA.floor_z + 1, SERVO_TOP, x=x, y=y).intersect(outer))
        body = body.cut(cyl_z(2.0, SERVO_TOP - 6.0, SERVO_TOP + 1, x=x, y=y))
    # tray <-> cover columns (cut at the parting plane in forearm_parts)
    for (x, y) in cover_columns():
        body = body.union(cyl_z(COL_R, FA.floor_z + 1, TRAY_SPLIT_Z + 12.0, x=x, y=y).intersect(outer))
        body = body.cut(cyl_z(1.25, TRAY_SPLIT_Z - 10.0, BIG, x=x, y=y))
    # floor splice across the tray split: two lugs under the floor, cut in half by the split, each pair joined
    # by an M3 x 20 bolt along x (head on one lug, nyloc on the other).  With the deck and the rear cover's
    # screws at the top this ties the tray halves top and bottom, for bending either way (the left forearm
    # hangs from its cover, so there the floor side is the tension side).
    for y in SPLICE_Y:
        lug = box(FA.split_x - SPLICE_HALF, FA.split_x + SPLICE_HALF, y - 4.5, y + 4.5, FA.floor_z - 7.0, FA.floor_z + 2.0)
        body = body.union(lug.edges("|X").fillet(1.5))
        body = body.cut(cyl_x(1.7, FA.split_x - SPLICE_HALF - 1, FA.split_x + SPLICE_HALF + 1, y=y, z=SPLICE_Z))
    # wrist fork screws: bosses behind the front wall (x -34.4 .. -38.4) with M3 heat-set inserts (4 long)
    for (y, z) in FORK_SCREWS:
        body = body.union(cyl_x(3.6, TRAY_FRONT_X - 6.4, TRAY_FRONT_X, y=y, z=z).intersect(outer))
        body = body.cut(cyl_x(2.0, TRAY_FRONT_X - 6.0, TRAY_FRONT_X + 1, y=y, z=z))
    # elbow-stand interface (right arm): 4 pads under the floor, M4 x 4 heat-set insert (5.6 mm hole) from below
    for (x, y) in STAND_PADS:
        body = body.union(cyl_z(6.0, FA.floor_z - PAD_H, FA.floor_z + 0.5, x=x, y=y))
        body = body.cut(cyl_z(2.8, FA.floor_z - PAD_H - 1, FA.floor_z - PAD_H + 4.2, x=x, y=y))
    # left-shoulder interface on the dorsal cover (the holding arm is semi-supinated): 4 x M4 heat-set
    # (5.6 mm holes, 5.7 deep) in short bosses hanging from the cover roof, same pattern as the tray
    for (x, y) in STAND_PADS:
        body = body.union(cyl_z(5.0, 24.0, BIG, x=x, y=y).intersect(outer))
        body = body.cut(cyl_z(2.8, 25.0, BIG, x=x, y=y))
    return body


def forearm_parts() -> Dict[str, cq.Workplane]:
    body = forearm_body()
    lower = body.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, TRAY_SPLIT_Z))
    upper = body.intersect(box(-BIG, BIG, -BIG, BIG, TRAY_SPLIT_Z, BIG))
    # cover screws: clearance + counterbore in the cover column, heat-set insert in the tray column top
    for (x, y) in cover_columns():
        upper = upper.cut(cyl_z(1.7, TRAY_SPLIT_Z - 1, BIG, x=x, y=y)).cut(cyl_z(3.1, TRAY_SPLIT_Z + 10.0, BIG, x=x, y=y))
        lower = lower.cut(cyl_z(2.0, TRAY_SPLIT_Z - 6.0, TRAY_SPLIT_Z + 1, x=x, y=y))
    out = {}
    for nm, part, xs in (("tray", lower, FA.split_x), ("cover", upper, COVER_SPLIT_X)):
        out[f"forearm_{nm}_front"] = part.intersect(box(xs, BIG, -BIG, BIG, -BIG, BIG))
        out[f"forearm_{nm}_rear"] = part.intersect(box(-BIG, xs, -BIG, BIG, -BIG, BIG))
    return out


def forearm_deck() -> cq.Workplane:
    """One plate across all servo tops (z SERVO_TOP .. +3): presses every servo's front face onto its rails and
    ledges (pockets clear the label plates, which stand 1.1 mm higher), screws into the ten deck columns, ties the
    two tray halves and carries the sheath-stop bars.  Each bar stands in front of a capstan row (1.2 mm clear of
    the capstan flange) and holds an M5 heat-set insert per strand at the strand's groove height, for a hollow
    barrel adjuster that takes the Bowden sheath (tension adjust).  The row-0 bar stops short of the
    wrist-deviation pushrod.  Printed bars up."""
    z0, z1 = SERVO_TOP, SERVO_TOP + DECK_T
    x_front = TRAY_FRONT_X - FA.wall - 0.5
    x_rear = REAR_X + FA.wall + 0.5
    d = box(x_rear, x_front, -(BAY_IN - 0.4), BAY_IN - 0.4, z0, z1)
    inner = forearm_inner()
    for row in range(FA.rows):
        st = strands(row)
        if not st:
            continue
        ys = [y for y, _ in st]
        y_lo, y_hi = min(ys) - 5.0, max(ys) + 5.0
        if row == 0:
            y_hi = min(y_hi, 13.6)                      # the deviation pushrod passes at y 15-24
        xb = row_x(row) + BAR_DX
        bar = box(xb, xb + BAR_T, y_lo, y_hi, z1 - 0.1, BAR_TOP).edges("|X").fillet(2.0)
        d = d.union(bar.intersect(inner))
        for y, z in st:
            d = d.cut(cyl_x(3.2, xb - 1, xb + BAR_T + 1, y=y, z=z))          # M5 x 6 insert, 6.4 mm hole
            d = d.cut(cyl_x(P.TENDON_HOLE / 2 + 0.3, xb - 5, xb + 1, y=y, z=z))
    for name, (r, c) in P.CAPSTANS.items():
        sx, sy = shaft_xy(r, c)
        d = d.cut(cyl_z(FA.horn_d / 2 + 0.6, z0 - 1, z1 + 1, x=sx, y=sy))  # horn passes through
        d = d.cut(box(sx - SV.PLATE_A[1] - 1.0, sx, sy - SV.PLATE_HB - 0.5, sy + SV.PLATE_HB + 0.5,
                      z0 - 1, CAPSTAN_Z0 - SV.PLATE + 0.3))                # label plate
    for (x, y) in deck_columns():
        d = d.cut(cyl_z(1.7, z0 - 1, BIG, x=x, y=y))                       # M3 x 8 into the column insert
    for (x, y) in cover_columns():
        d = d.cut(cyl_z(COL_R + 0.6, z0 - 1, z1 + 1, x=x, y=y))           # notch: cover column passes
    ex, ey = slot_center(4, 1)
    d = d.cut(box(ex - 15.0, ex + 15.0, -8.0, 8.0, z0 - 1, z1 + 1).edges("|Z").fillet(2.0))   # board cable access
    return d


# ----------------------------------------------------------------------------- capstan
def horn_screws(wp: cq.Workplane, z_top: float, deg0: float = 45.0) -> cq.Workplane:
    """4 x M3 countersunk from z_top down into the horn's threads (PCD 14), and the bore that passes the horn's
    own centre screw (its head, 5.6 mm wide, stands 2 mm above the horn).  Horn face = z 0."""
    wp = wp.cut(cyl_z(3.1, -1, z_top + 40))
    for k in range(4):
        a = math.radians(deg0 + 90 * k)
        x, y = FA.horn_pcd / 2 * math.cos(a), FA.horn_pcd / 2 * math.sin(a)
        h = M3_CSK_R - M3_CLR_R
        tool = cq.Workplane("XZ").polyline([(0, -1), (M3_CLR_R, -1), (M3_CLR_R, z_top - h), (M3_CSK_R, z_top),
                                            (M3_CSK_R, z_top + 40), (0, z_top + 40)]).close().revolve(360, (0, 0, 0), (0, 1, 0))
        wp = wp.cut(tool.translate((x, y, 0)))
    return wp


CAPSTAN_FLANGES = ((0.7, 2.1), (6.5, 7.7), (12.1, 13.3))      # z above the horn face


def capstan() -> cq.Workplane:
    """Two-groove capstan standing on the servo's metal horn (z 0 = horn face) on a 0.7 mm boss: 4 x M3 x 16
    countersunk through it into the horn (13.3 mm of plastic + the 2.5 mm horn), with the horn's own centre screw
    in place under the bore."""
    r = FA.capstan_r
    c = union_all([cyl_z(BOSS_R, 0, 1.0), cyl_z(r, 1.0, 13.3)] + [cyl_z(r + 2.2, a, b) for a, b in CAPSTAN_FLANGES])
    c = horn_screws(c, CAPSTAN_FLANGES[-1][1])
    # cable anchors: radial hole at each groove mid-height + vertical M3 grub-screw clamp
    for z, ang in ((GROOVE_Z[0] - CAPSTAN_Z0, 0.0), (GROOVE_Z[1] - CAPSTAN_Z0, 180.0)):
        a = math.radians(ang)
        c = c.cut(rod((0.0, 0.0, z), ((r + 3) * math.cos(a), (r + 3) * math.sin(a), z), 0.65))
        xg, yg = 6.2 * math.cos(a), 6.2 * math.sin(a)
        c = c.cut(cyl_z(1.25, z - 1.0, 20, x=xg, y=yg))
    return c


PUSHROD_HORN_T = 3.1               # horn face to the ball stud's seat: the ball centre at z 17 (motion/tendon.py)


def pushrod_horn() -> cq.Workplane:
    """Lever of the wrist deviation on the wrist_b horn: 4 x M3 x 6 countersunk (3.1 mm of plastic + the horn)."""
    t = PUSHROD_HORN_T
    h = cyl_z(BOSS_R, 0, 1.0).union(cyl_z(11.5, 0.7, t)).union(box(0, FA.pushrod_horn_r + 4, -5, 5, 0.7, t))
    h = horn_screws(h, t)
    return h.cut(cyl_z(1.25, -1, 5, x=FA.pushrod_horn_r))               # M3 ball stud (tapped; not past the underside)


# ----------------------------------------------------------------------------- elbow stand
STAND_H = 150.0


def stand_base() -> cq.Workplane:
    b = box(-80, 80, -80, 80, 0, 10).edges("|Z").fillet(12)
    b = b.union(cyl_z(34.0, 10, 40))
    b = b.cut(cyl_z(25.4, 12, 41))                                       # column socket (roll)
    b = b.cut(cyl_y(3.2, 0, 80, z=30))                                   # roll clamp: M5 x 6 heat-set insert (6.4 mm hole) in the 8.6 mm wall
    for x in (-62, 62):
        for y in (-62, 62):
            b = b.cut(cyl_z(2.75, -1, 11, x=x, y=y)).cut(cyl_z(5.0, 6, 11, x=x, y=y))   # M5 to the board
    return b


TILT_R = 14.0                      # radius of the tilt index holes around the hinge axis

# head tilt servo (SCS0009, ID 31) in the +y yoke arm; vendor drawing values, check against the servo in hand
TILT_GAP = 6.0                     # housing side wall to the yoke's +y inner face (room for horn + hub)
TILT_SHAFT_END = 5.9               # output shaft centre from the near end of the 23.2 mm body
TILT_TAB_Y = 4.5                   # mounting tabs: from the top (shaft) face down to the tab underside
TILT_TAB_L = 32.3                  # tab-to-tab length
TILT_TAB_PITCH = 27.6              # tab screw pitch
TILT_HORN_R = 6.0                  # stock round horn, trimmed to 12 mm
TILT_HORN_SCREW = 4.0              # horn screw holes at +-4 mm


# column <-> shoulder housing cross bolt: printed as a 3.6 mm pilot through both, match-drilled 4.0 mm with
# the housing seated, for a fitted M4 bolt shank (a 4.4 clearance hole would let the housing turn ~0.6 deg)
CROSS_PILOT_R = 1.8
BALL_Z_ABOVE_COLUMN = 22.0          # ball centre above the column top (left, manual stand)


def stand_column(height: float = STAND_H) -> cq.Workplane:
    """Tube column; spigot fits the base socket; the shoulder housing's spigot is cross-bolted at the top
    (M4 x 55 through both walls, nyloc nut)."""
    c = cyl_z(25.0, 0, height).cut(cyl_z(19.0, 3.0, height + 1))
    c = c.cut(cyl_x(CROSS_PILOT_R, -BIG, BIG, z=height - 7.5))      # pilot: match-drilled 4.0 with the housing in
    return c


# ----------------------------------------------------------------------------- powered shoulder (both arms)
GEAR_M = P.SHOULDER.gear_module                     # module 2: the 48 mm centre distance puts the yaw servo
PINION_T = P.SHOULDER.pinion_teeth                  # body clear of the bearing boss
GEAR_T = PINION_T * int(round(P.SHOULDER.ratio))
CENTRE_D = GEAR_M * (PINION_T + GEAR_T) / 2        # 48 mm, 3:1 reduction
SH_HOUSING_H = 49.0
TURRET_AXIS_H = 62.0                                # pitch axis above the housing top
SH_PIN_Z = -7.5                                     # M4 cross bolt through the column and the housing spigot
BEARING_6807 = (35.0, 47.0, 7.0)
RACE_IN_LAND_R = 19.6                               # turret land / retainer: on the inner race only (OD ~38.5)
RACE_OUT_LEDGE_R = 21.6                             # housing ledge under the outer race only (ID ~43.5)
SERVO_PLATE_T = 4.0                                 # both shoulder servos screw onto a 4 mm plate from behind it
PINION_HUB_R = 11.5
YAW_GEAR_Z = (2.6, 11.5)                           # turret-frame z of the 36T yaw gear face
YAW_HORN_Z = SH_HOUSING_H - SERVO_PLATE_T + SV.TABS  # horn face: the case's front face is under the lid
YAW_PINION_Z = SH_HOUSING_H + 2.3                   # the yaw pinion's teeth start here
SECTOR_Y = (9.2, 16.2)                              # saddle sector's face (spring arm plates end at y 9)
PITCH_GEAR_Y = (9.3, 17.3)                          # pitch pinion's teeth (engaged over the sector's 7 mm)
PITCH_PLATE_Y = (27.0, 27.0 + SERVO_PLATE_T)        # pitch servo plate: the case's front face on its +y face
PITCH_HORN_Y = PITCH_PLATE_Y[1] - SV.TABS           # 28.2: horn face, inside the plate's opening


def _yaw_servo_xc() -> float:
    """Yaw servo body centre (x, housing frame): shaft at CENTRE_D, body reaching away from the yaw axis."""
    return CENTRE_D + FA.servo_shaft_offset


def servo_plate_cut() -> cq.Workplane:
    """What an STS3215 needs in a plate SERVO_PLATE_T thick that its front face is screwed to.  Servo frame (z along
    the shaft, 0 = horn face, far end toward -x); the plate spans z -TABS .. -TABS + T.  Label plate pocket, opening
    for the pinion's hub, 4 x M2 x 6 self-tapping into the case (heads sunk 1.4)."""
    z0 = -SV.TABS
    c = box(-SV.PLATE_A[1] - 0.6, 0, -SV.PLATE_HB - 0.4, SV.PLATE_HB + 0.4, z0 - 1, -SV.PLATE + 0.3)
    c = c.union(cyl_z(PINION_HUB_R + 0.8, z0 - 1, z0 + SERVO_PLATE_T + 1))
    for a, b in SV.FRONT_HOLES:
        for y in (-b, b):
            c = c.union(cyl_z(1.1, z0 - 1, z0 + SERVO_PLATE_T + 1, x=-a, y=y))
            c = c.union(cyl_z(2.1, z0 + SERVO_PLATE_T - 1.4, z0 + SERVO_PLATE_T + 1, x=-a, y=y))
    return c


def yaw_servo_T():
    """STS3215 frame (cad/sts.py) -> yaw housing frame: shaft up at x = CENTRE_D, case away from the yaw axis."""
    from ..model.kinematics import rz, tr
    return tr(CENTRE_D, 0, YAW_HORN_Z) @ rz(180.0)


def pitch_servo_T():
    """STS3215 frame -> turret frame: shaft along -y on the pitch axis' height, at x = -CENTRE_D, case toward -x."""
    from ..model.kinematics import rx, tr
    return tr(-CENTRE_D, PITCH_HORN_Y, TURRET_AXIS_H) @ rx(90.0)


def shoulder_yaw_housing() -> cq.Workplane:
    """Fixed on the column: 6807 bearing seat on the yaw axis + yaw STS3215 driving a 12T pinion.

    The yaw servo hangs from the lid with its shaft up at x = CENTRE_D (48 mm) and its body reaching away from
    the yaw axis (nearest case face 38 mm from the axis, the bearing boss ends at 28 mm); 5 mm stay free under its
    plugs for the wires.  The 6807's outer race
    sits on a ledge (r >= 21.6, clear of the inner race); below it a pocket leaves room for the turret's
    retainer disc.  The spigot is cross-bolted (M4) to the column so the servo's reaction cannot spin it."""
    xc = _yaw_servo_xc()
    x1 = xc + SL / 2 + 1.5 + 2.4
    h = box(-34, x1, -34, 34, 0, SH_HOUSING_H).edges("|Z").fillet(8)
    h = h.cut(box(-31.6, x1 - 2.4, -31.6, 31.6, 2.4, SH_HOUSING_H - 4.0).edges("|Z").fillet(6))
    h = h.union(cyl_z(18.9, -15.0, 0.0))                                 # spigot into the column
    h = h.cut(cyl_x(CROSS_PILOT_R, -BIG, BIG, z=SH_PIN_Z))               # M4 cross bolt (pilot, match-drilled 4.0)
    h = h.cut(cyl_z(4.5, -16.0, 3.0))                                    # cable up the column
    h = h.union(cyl_z(28.0, SH_HOUSING_H - 12.0, SH_HOUSING_H))          # bearing boss
    h = h.cut(cyl_z(BEARING_6807[1] / 2 + 0.025, SH_HOUSING_H - BEARING_6807[2], SH_HOUSING_H + 1))
    h = h.cut(cyl_z(RACE_OUT_LEDGE_R, SH_HOUSING_H - 12.0, SH_HOUSING_H))   # retainer pocket under the ledge
    h = h.cut(place(servo_plate_cut(), yaw_servo_T()))
    h = h.cut(cyl_y(4.0, -BIG, -30, x=xc, z=12.0))                       # bus cable
    return h


def yaw_retainer() -> cq.Workplane:
    """Clamps the 6807's inner race against the turret land from below: 3 x M3 x 8 into heat-set inserts in
    the turret journal's end (the journal is 0.3 mm shorter than the race, so the race is clamped)."""
    r = cyl_z(RACE_IN_LAND_R, 0.0, 3.0).cut(cyl_z(4.5, -1, 4))
    for k in range(3):
        a = math.radians(90 + 120 * k)
        r = r.cut(cyl_z(1.7, -1, 4, x=11.0 * math.cos(a), y=11.0 * math.sin(a)))
        r = r.cut(cyl_z(3.0, -1, 1.2, x=11.0 * math.cos(a), y=11.0 * math.sin(a)))   # head counterbore
    return r


def _pitch_servo_xc() -> float:
    return -CENTRE_D - FA.servo_shaft_offset


def shoulder_turret() -> cq.Workplane:
    """Rotates on the 6807: 35 mm journal, 36T m2 yaw gear, platform, pitch clevis with 2 x 608 bearings.

    The turret bears on the inner race only (land r 19.6), 1.5 mm above the housing; the yaw gear's face
    (z 2.6..11.5) covers the yaw pinion's teeth (z 2.3..10.3) but for 0.3 mm, clear of the pinion's hub.  The pitch servo hangs outside the +y cheek on a plate
    over an outrigger of the platform, shaft along -y at x = -48 on the pitch axis; its pinion reaches in on a
    stand-off hub to the saddle sector at y 9..16.  Each 608 sits in a counterbore with a ledge (r 8) on the
    inside, so the spacers on the shaft can bear on the inner races."""
    jl = BEARING_6807[2] - 0.3
    t = cyl_z(BEARING_6807[0] / 2 - 0.05, -jl, 0.0)                    # journal in the bearing bore
    t = t.union(cyl_z(RACE_IN_LAND_R, 0.0, 1.5))                       # land on the inner race
    # the gear face starts above the yaw pinion's hub (r 11.5 around the pinion axis, up to z 2.3): its
    # tooth tips pass 10 mm from the pinion axis; a disc inside the pinion's reach (r 30 < 34) joins it to the land
    gear = involute_gear(GEAR_M, GEAR_T, YAW_GEAR_Z[1] - YAW_GEAR_Z[0]).translate((0, 0, YAW_GEAR_Z[0]))
    t = t.union(gear).union(cyl_z(30.0, 1.5, YAW_GEAR_Z[0] + 0.01))
    plat = box(-36, 36, -40, 40, 14.0, 20.0).edges("|Z").fillet(6)
    t = t.union(plat)
    t = t.union(cyl_z(30.0, 11.0, 14.0))                               # gear-to-platform web (inside the root)
    xc = _pitch_servo_xc()
    px0, px1 = xc - SL / 2 - 4.0, -30.0
    t = t.union(box(px0, px1, 12.0, 40.0, 14.0, 20.0).edges("|Z").fillet(4))    # outrigger under the servo plate
    for s in (1, -1):                                                    # clevis cheeks
        y0, y1 = sorted((s * 17.0, s * 27.0))
        cheek = box(-26, 26, y0, y1, 20.0, TURRET_AXIS_H).union(cyl_y(26.0, y0, y1, z=TURRET_AXIS_H))
        t = t.union(cheek)
    # 608ZZ (8x22x7) seats from the outside, ledge r 8 on the inside (inner race free for the spacer)
    t = t.cut(cyl_y(11.0, 20.0, BIG, z=TURRET_AXIS_H)).cut(cyl_y(11.0, -BIG, -20.0, z=TURRET_AXIS_H))
    t = t.cut(cyl_y(8.0, -BIG, BIG, z=TURRET_AXIS_H))
    t = t.cut(cyl_z(4.0, -10, 21))                                       # cable pass
    for k in range(3):                                                   # M3 heat-set inserts for the retainer
        a = math.radians(90 + 120 * k)
        t = t.cut(cyl_z(2.0, -jl - 1, -jl + 5.0, x=11.0 * math.cos(a), y=11.0 * math.sin(a)))
    # pitch servo plate: case top on its +y face, horn in a window, tab screws through
    y0, y1 = PITCH_PLATE_Y
    t = t.union(box(px0, px1, y0, y1, 14.0, TURRET_AXIS_H + SW / 2 + 4.0))
    t = t.union(box(px0, px1, y1, y1 + 3.0, 14.0, 20.0))                # foot along the outrigger
    t = t.cut(place(servo_plate_cut(), pitch_servo_T()))
    # gravity-compensation spring anchor: clevis + 3 mm pin at spring_A
    ax, az = P.SHOULDER.spring_A
    for s in (1, -1):
        y0, y1 = sorted((s * 5.5, s * 8.5))
        t = t.union(box(ax - 6, ax + 6, y0, y1, 19.0, TURRET_AXIS_H + az + 5.0).edges("|Y").fillet(2.0))
    t = t.cut(cyl_y(1.55, -9.5, 9.5, x=ax, z=TURRET_AXIS_H + az))
    return t


PITCH_SPACERS = {"pitch_spacer_sector": 20.0 - SECTOR_Y[1],     # sector face to the +y 608's inner race
                 "pitch_spacer_plain": 20.0 - 9.0}       # lug face (y -9) to the -y 608's inner race


def pitch_spacer(length: float) -> cq.Workplane:
    """Tube on the 8 mm pitch shaft between the saddle and a 608's inner race (locates the saddle axially)."""
    return cyl_z(5.9, 0.0, length - 0.2).cut(cyl_z(4.15, -1, length + 1))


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
    sector = involute_gear(GEAR_M, GEAR_T, SECTOR_Y[1] - SECTOR_Y[0])
    sector = place(sector, _rx90()).translate((0, SECTOR_Y[0], 0))
    sector = sector.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, 18.0))
    # the sector's face starts 0.2 mm past the lug (y 9.0): a hub bridges the gap, or the sector would be a loose
    # disc on the shaft (a separate solid)
    lug = lug.union(sector).union(cyl_y(12.0, 8.5, SECTOR_Y[0] + 0.5))
    lug = lug.cut(cyl_y(4.05, -BIG, BIG))
    plate = box(-40, 40, -30, 30, 30, 36).edges("|Z").fillet(6)
    s = lug.union(plate)
    for x in (-32.0, 32.0):                       # wedge bolts from below: y +-22 left wedge, y +-12 right wedge
        for y in (-22.0, -12.0, 12.0, 22.0):
            s = s.cut(cyl_z(2.2, 25, 37, x=x, y=y))
    return s


def _rx90():
    import numpy as _np
    from ..model.kinematics import rx
    return rx(-90.0)


def pinion(stand: float = 0.0, sink: float = 0.0) -> cq.Workplane:
    """12T m2 pinion standing on the STS3215's metal horn: 4 x M3 countersunk from the gear's face into the horn's
    threads, under four of the teeth (the gear is thickest there); `sink`: their heads this far below the face.
    `stand`: hub length between the horn and the teeth.  Frame: z along the shaft away from the servo, 0 = horn face."""
    p = involute_gear(GEAR_M, PINION_T, 8.0).translate((0, 0, stand)).union(cyl_z(PINION_HUB_R, 0.0, stand + 0.01))
    return horn_screws(p, stand + 8.0 - sink, deg0=0.0)


def yaw_pinion() -> cq.Workplane:
    return pinion(YAW_PINION_Z - YAW_HORN_Z)                      # 3.5 + 8 + the 2.5 mm horn: M3 x 14


def pitch_pinion() -> cq.Workplane:
    stand = PITCH_HORN_Y - PITCH_GEAR_Y[1]                        # pinion z points to -y
    return pinion(stand, sink=stand + 8.0 - 17.5)                 # 17.5 + the 2.5 mm horn: M3 x 20


def roll_wedge(roll_deg: float) -> cq.Workplane:
    """Fixed roll adapter between the right forearm's ventral face and the shoulder saddle plate (solid).

    Built in the saddle frame (z = 0 on the saddle plate top); the forearm floor rests on the plane
    z = mid + y tan(roll) (plate frame tr(0,0,mid) rx(roll), forearm at plate @ tr(225, 0, 32)).  The four
    pads under the forearm floor sit in 4.3 mm pockets (location + shear); 4 x M4 x 8 along the seat normal
    from below into the pads' short (4 mm) heat-set inserts (heads in counterbores 7.8 mm under the seat, at least 3 mm
    of material under the head on the thin side); then wedge + forearm onto the saddle with 4 x M4 x 12 from
    under the saddle plate into heat-set inserts in the wedge bottom (x = +-32, y = +-12: 8 deep, >= 5 mm of
    material above them where the wedge is thinnest).
    """
    from ..model.kinematics import rx, tr as _tr
    from ..model.scene import wedge_mid
    mid = wedge_mid(roll_deg)
    Pl = _tr(0, 0, mid) @ rx(roll_deg)
    w = place(box(-40, 40, -40, 40, -80, 0.0), Pl).intersect(box(-40, 40, -30, 30, 0, BIG))
    w = w.edges("|Z").fillet(4.0)
    for x, y in ((225.0 + px, py) for px, py in STAND_PADS):
        w = w.cut(place(cyl_z(6.3, -PAD_H - 0.3, 5.0, x=x, y=y), Pl))          # pad pocket
        w = w.cut(place(cyl_z(2.2, -80, 0.0, x=x, y=y), Pl))                    # M4 clearance
        w = w.cut(place(cyl_z(4.2, -80, -7.8, x=x, y=y), Pl))                   # head counterbore
    for x in (-32.0, 32.0):
        for y in (-12.0, 12.0):
            w = w.cut(cyl_z(2.8, -1, 8.0, x=x, y=y))            # M4 heat-set insert, 8 deep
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
    # -y: plain pivot boss on a 3 mm pin; +y: drive boss carrying the tilt servo's round horn
    front = front.union(cyl_y(6.0, -(Wd / 2 + 2.0), -(Wd / 2 - 3.0), x=20.0))
    front = front.cut(cyl_y(1.5, -(Wd / 2 + 3.0), -(Wd / 2 - 2.4), x=20.0))     # pivot pin, -y side only
    yb = Wd / 2 + TILT_GAP - 0.5                                                  # drive boss end face
    front = front.union(cyl_y(8.0, Wd / 2 - 3.0, yb, x=20.0))
    front = front.cut(cyl_y(TILT_HORN_R + 0.2, Wd / 2 + 0.0, yb + 1, x=20.0))    # horn recess (plate + hub)
    for dx in (-TILT_HORN_SCREW, TILT_HORN_SCREW):
        front = front.cut(cyl_y(0.8, Wd / 2 - 2.5, Wd / 2 + 0.5, x=20.0 + dx))  # M2 self-tapping, horn to boss
    return {"eye_housing_front": front, "eye_housing_back": back}


def neck_yoke() -> cq.Workplane:
    """Tilt yoke (U) carrying the eye housing; bottom bolts to the pan servo horn.

    -y arm: 3 mm pivot pin.  +y arm: a bracket holding the SCS0009 tilt servo (ID 31) with its output
    shaft on the tilt axis, pointing -y into the eye housing's drive boss, which carries the servo's round
    horn (2 x M2).  The servo slides in from the outside (+y), shaft first; its mounting tabs stop on a
    step and take 2 x M2 self-tapping screws.  A slot at the bottom lets the servo lead out."""
    Wd = E.ipd + 50.0
    L9, W9, H9 = S9
    y0 = Wd / 2 + TILT_GAP                        # +y arm inner face = servo top face (shaft side)
    y1 = y0 + H9 + 2.0                            # bracket outer face
    zc = -(L9 / 2 - TILT_SHAFT_END)               # servo body centre (shaft at z = 0, body hangs down)
    y = box(10.0, 30.0, -(Wd / 2 + 8.0), y1, -38.0, -32.0)
    # -y arm with the pivot pin
    ya, yb = -(Wd / 2 + 8.0), -(Wd / 2 + 2.5)
    y = y.union(box(10.0, 30.0, ya, yb, -38.0, 0.0)).union(cyl_y(10.0, ya, yb, x=20.0))
    y = y.cut(cyl_y(1.6, ya - 1, yb + 1, x=20.0))
    # +y bracket
    y = y.union(box(10.0, 30.0, y0, y1, -38.0, 10.5)).union(cyl_y(10.0, y0, y1, x=20.0))
    hw = W9 / 2 + 0.3
    y = y.cut(box(20.0 - hw, 20.0 + hw, y0 - 1, y1 + 1, zc - L9 / 2 - 0.3, zc + L9 / 2 + 0.3))          # body
    y = y.cut(box(20.0 - hw, 20.0 + hw, y0 + TILT_TAB_Y, y1 + 1,
                  zc - TILT_TAB_L / 2 - 0.3, zc + TILT_TAB_L / 2 + 0.3))                              # tabs
    for dz in (-TILT_TAB_PITCH / 2, TILT_TAB_PITCH / 2):
        y = y.cut(cyl_y(0.8, y0 + TILT_TAB_Y - 6.0, y0 + TILT_TAB_Y + 0.1, x=20.0, z=zc + dz))       # M2 into step
    y = y.cut(box(17.0, 23.0, y0 + 8.0, y1 + 1, -36.0, zc - L9 / 2))                                   # lead slot
    # pan horn screws in the bottom bar
    y = y.cut(cyl_z(1.1, -40, -30, x=20.0, y=0.0))
    for dx in (-7.0, 7.0):
        y = y.cut(cyl_z(1.1, -40, -30, x=20.0 + dx, y=0.0))
    return y


def neck_base() -> cq.Workplane:
    """Pan servo housing clamped on a 20 mm aluminium mast tube.

    The SCS0009's output shaft is TILT_SHAFT_END from the near end of its body, not at its centre: the pocket
    is offset so that the shaft sits on the mast (pan) axis.  The mounting tabs rest on the top face, 2 x M2
    self-tapping screws at the tab pitch (vendor drawing values, check against the servo in hand)."""
    L9, W9, H9 = S9
    xc = L9 / 2 - TILT_SHAFT_END                   # body centre from the shaft (5.7 mm)
    x0, x1 = min(-18.0, xc - TILT_TAB_L / 2 - 3.0), max(18.0, xc + TILT_TAB_L / 2 + 3.0)
    b = box(x0, x1, -14.0, 14.0, -40.0, 0.0).edges("|Z").fillet(4)
    b = b.cut(box(xc - L9 / 2 - 0.3, xc + L9 / 2 + 0.3, -W9 / 2 - 0.3, W9 / 2 + 0.3, -H9 + 0.0, 1))
    for dx in (-TILT_TAB_PITCH / 2, TILT_TAB_PITCH / 2):
        b = b.cut(cyl_z(0.8, -8.0, 1.0, x=xc + dx))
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
