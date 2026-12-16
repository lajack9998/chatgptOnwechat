"""Palm: solid-with-pockets body (printed with gyroid infill) split into dorsal & palmar halves.

Pockets are derived from the kinematic model so every moving part has clearance by
construction: yoke sweep envelopes (abduction range), proximal phalanx / thumb metacarpal sweep
sectors (flexion range), Bowden sheath fan, tendon tunnels, abduction servo bays, wrist mount.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cadquery as cq
import numpy as np

from ..model import params as P
from ..model.kinematics import FingerKin, ThumbKin, rz, tr
from .hand_parts import cmc_joint_spec
from .lib import BIG, box, cyl_x, cyl_z, ellipse_loft, place, rod, rrect_loft, sector_y, union_all

SPLIT_Z = -4.5          # top of the sheath fan: palmar tray + dorsal body
PALM_X0 = 12.0          # back face (wrist fork flange bolts here)

# SCS0009 envelope (L x W x H) with the output shaft along +x when lying in the palm
SERVO_POCKET = (25.8, 23.8, 12.7)
# centre of the servo body in the palm frame (right hand), yaw about z (deg), and the side (+/-1, local y)
# of the output shaft.  The shaft points along local +x; the 8 mm horn arm hangs down (-z) so its ball
# moves along local y, and a 1.5 mm pushrod runs (mostly along y) up to the 12 mm lever on the yoke.
ABD_SERVOS = {
    "index": (42.0, 21.0, 6.6, 0.0, -1.0),
    "little": (38.0, -8.5, 6.6, -30.0, 1.0),
}
HORN_ARM = 8.0
LEVER_ARM = 12.0


def outer_shape() -> cq.Workplane:
    st = [(PALM_X0, 56.0, 34.0, 0.0), (35.0, 72.0, 33.0, -0.5), (60.0, 82.0, 32.0, -1.0),
          (80.0, 86.0, 31.0, -1.5), (93.0, 80.0, 26.0, -1.5)]
    body = rrect_loft(st, n=4.0)
    # hypothenar (ulnar-palmar) eminence; the thenar is the TPU cover on the thumb metacarpal
    hy = ellipse_loft([(20.0, 10.0, 8.0), (36.0, 20.0, 13.0), (56.0, 19.0, 12.0), (72.0, 10.0, 7.0)])
    body = body.union(place(hy, tr(0, -28.0, -8.0)))
    return body


YOKE_HZ = 21.0


def flex_sweep(R: float, h0: float, w: float, lo: float, hi: float, L: float = 70.0) -> cq.Workplane:
    """Volume swept by a child segment rotating about the local y axis over [lo, hi]."""
    from ..model.kinematics import ry
    seg = box(-(R + 1.0), L, -(w / 2 + 1.0), w / 2 + 1.0, -(h0 / 2 + 1.0), h0 / 2 + 1.0)
    angs = np.arange(lo - 3.0, hi + 3.01, 12.0)
    parts = [place(seg, ry(float(t))) for t in angs]
    parts.append(cq.Workplane().add(cq.Solid.makeCylinder(R + 1.2, w + 2.0, pnt=cq.Vector(0, -(w / 2 + 1.0), 0),
                                                           dir=cq.Vector(0, 1, 0))))
    return union_all(parts)


def finger_pockets(name: str) -> List[cq.Workplane]:
    fk = FingerKin(P.FINGERS[name])
    s = fk.s
    jm = s.joints[0]
    a = s.abd_offset
    wy = s.yoke_w + 1.0
    env = box(-(a + 7.0), jm.R + 3.0, -(wy / 2 + 0.8), wy / 2 + 0.8, -(YOKE_HZ / 2 + 0.7), YOKE_HZ / 2 + 0.7)
    if s.abd_actuated:
        # pushrod lever on the dorsal top of the yoke (see hand_parts.mcp_yoke), + pushrod end clearance
        side = 1.0 if name == "index" else -1.0
        yl = side * (s.yoke_w / 2 - 5.0)
        env = env.union(box(-(a + 16.0), -(a + 3.0), yl - 3.4, yl + 3.4, 6.0, YOKE_HZ / 2 + 0.7))
    sweep = flex_sweep(jm.R, s.segments[0].h0, s.segments[0].w0 + 1.0, jm.lo, jm.hi)
    out = []
    samples = np.linspace(s.abd_lo, s.abd_hi, 6) if s.abd_actuated else [0.0]
    for ab in samples:
        T = fk.base() @ rz(ab) @ tr(a)
        out.append(place(env, T))
        out.append(place(sweep, T))
    # hinge pins (top & bottom) along the hinge axis, press fit in the palm
    B = fk.base()
    c, ax = B[:3, 3], B[:3, 2]
    out.append(rod(c - ax * 40, c + ax * 40, P.PIN_HOLE_PRESS / 2))
    if not s.abd_actuated:
        lock = (B @ tr(a) @ np.array([-(a + 4.0), s.yoke_w / 2 - 3.0, 0, 1]))[:3]
        out.append(rod(lock - ax * 40, lock + ax * 40, 1.05))
    # tendon tunnel from the sheath bar to the yoke slot (behind the hinge)
    slot_rear = (B @ np.array([-8.0, 0, 0, 1]))[:3]
    out.append(rod((47.0, float(np.clip(slot_rear[1], -30, 30)), -8.0), slot_rear, 4.0, ext=1.0))
    return out


def thumb_pockets(yoke_only: bool = False) -> List[cq.Workplane]:
    tk = ThumbKin()
    T_ = P.THUMB
    j = cmc_joint_spec()
    a = T_.abd_offset
    wy = T_.segments[0].w0 + 2.0
    from .hand_parts import CMC_BOSS_R, CMC_STEP_X, CMC_TOP_REAR
    c_ = 0.8
    env = box(-a - c_, j.R + 3.0, -(wy / 2 + c_), wy / 2 + c_, -13.8, 13.8)
    env = env.cut(box(-a - 12, -a + CMC_STEP_X - c_, -wy, wy, CMC_TOP_REAR + c_, 20))
    env = env.union(cyl_z(CMC_BOSS_R + c_, -13.8, CMC_TOP_REAR + c_, x=-a))
    # abduction pulley sector under the yoke (r = abd_r_pulley + 0.9, z -13..-9.8): turns about this axis
    env = env.union(cyl_z(T_.abd_r_pulley + 0.9 + c_, -13.8, -13.0 + 3.2 + c_, x=-a))
    sweep = flex_sweep(j.R, T_.segments[0].h0, wy, T_.cmc_flex[0], T_.cmc_flex[1])
    out = []
    for ab in np.linspace(T_.cmc_abd[0], T_.cmc_abd[1], 11):
        T = tk.base() @ rz(ab) @ tr(a)
        out.append(place(env, T))
        if not yoke_only:
            out.append(place(sweep, T))
    if yoke_only:
        return out
    B = tk.base()
    c, ax = B[:3, 3], B[:3, 2]
    out.append(rod(c - ax * 45, c + ax * 45, P.PIN_HOLE_PRESS / 2))
    # sheath / tendon tunnel from the fan to the CMC (abd sector + flex loop + MCP/IP sheaths)
    out.append(rod((40.0, 18.0, -8.0), (c + np.array([0, 0, 0])), 4.5, ext=2.0))
    return out


def sheath_fan() -> List[cq.Workplane]:
    fan = (cq.Workplane("XY").polyline([(PALM_X0 - 1, -10.0), (PALM_X0 - 1, 10.0), (44.0, 30.0), (52.0, 30.0),
                                         (52.0, -30.0), (44.0, -30.0)]).close()
           .extrude(7.0).translate((0, 0, -11.5)))
    bar_slot = box(44.0, 51.0, -32.0, 32.0, -13.5, -3.0)        # sheath-stop bar seat
    wrist_hole = cyl_x(11.0, PALM_X0 - 2, PALM_X0 + 10, z=-4.0)
    return [fan, bar_slot, wrist_hole]


def _servo_T(name: str) -> np.ndarray:
    from ..model.kinematics import rz as _rz
    x, y, z, yaw, _ = ABD_SERVOS[name]
    return tr(x, y, z) @ _rz(yaw)


def horn_ball(name: str) -> np.ndarray:
    L, W, H = SERVO_POCKET
    side = ABD_SERVOS[name][4]
    return (_servo_T(name) @ np.array([L / 2 + 3.0, side * 6.0, -HORN_ARM, 1.0]))[:3]


def lever_ball(name: str, abd: float = 0.0) -> np.ndarray:
    fk = FingerKin(P.FINGERS[name])
    s = fk.s
    a = s.abd_offset
    side = 1.0 if name == "index" else -1.0
    T = fk.base() @ rz(abd) @ tr(a)
    return (T @ np.array([-(a + LEVER_ARM), side * (s.yoke_w / 2 - 5.0), 8.65, 1.0]))[:3]


def servo_bays() -> List[cq.Workplane]:
    out = []
    L, W, H = SERVO_POCKET
    for name, (x, y, z, yaw, side) in ABD_SERVOS.items():
        T = _servo_T(name)
        loc = [box(-L / 2, L / 2, -W / 2, W / 2, -H / 2, H / 2),
               cyl_x(5.5, L / 2 - 0.5, L / 2 + 5.5, y=side * 6.0),                                   # horn hub
               box(L / 2 - 0.5, L / 2 + 5.5, side * 6.0 - 7.0, side * 6.0 + 7.0, -(HORN_ARM + 3.5), 0.0),  # arm swing
               cyl_x(2.3, -L / 2 - 6, -L / 2 + 0.5, z=-2.0)]                                         # cable exit
        out += [place(c, T) for c in loc]
        lb = [lever_ball(name, ab) for ab in (P.FINGERS[name].abd_lo, P.FINGERS[name].abd_hi)]
        for p in lb:
            out.append(rod(horn_ball(name), p, 3.0, ext=1.0))                                         # pushrod channel
    return out


def find_screw_sites(body: cq.Workplane, n: int = 6, r: float = 2.4) -> List[Tuple[float, float]]:
    """Pick n well-spread (x, y) sites where a screw boss column fits fully in solid material."""
    import trimesh
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    cq.exporters.export(body, path, tolerance=0.05, angularTolerance=0.2)
    m = trimesh.load(path)
    os.remove(path)
    cands = []
    for x in np.arange(PALM_X0 + 5, 90, 2.0):
        for y in np.arange(-40, 41, 2.0):
            pts = [(x, y, z) for z in np.arange(SPLIT_Z - 3.0, SPLIT_Z + 4.6, 0.75)]
            for k in range(8):
                a = 2 * math.pi * k / 8
                pts += [(x + r * math.cos(a), y + r * math.sin(a), z) for z in (SPLIT_Z - 3.0, SPLIT_Z - 1.5, SPLIT_Z + 0.5, SPLIT_Z + 2.5, SPLIT_Z + 4.5)]
            if m.contains(np.array(pts)).all():
                cands.append((float(x), float(y)))
    if not cands:
        return []
    c = np.array(cands)
    chosen = [int(np.argmin(c[:, 0]))]
    while len(chosen) < min(n, len(c)):
        d = np.min(np.linalg.norm(c[:, None, :] - c[chosen][None, :, :], axis=2), axis=1)
        chosen.append(int(np.argmax(d)))
    return [tuple(c[i]) for i in chosen]


SCREWS: List[Tuple[float, float]] = []


def keep_largest(wp: cq.Workplane, name: str = "", log: list = None) -> cq.Workplane:
    sols = sorted(wp.solids().vals(), key=lambda v: -v.Volume())
    dropped = sum(v.Volume() for v in sols[1:])
    if log is not None and len(sols) > 1:
        log.append((name, len(sols) - 1, round(dropped, 2)))
    return cq.Workplane().add(sols[0])


FRAGMENT_LOG: list = []


def palm_body() -> cq.Workplane:
    body = outer_shape()
    cuts: List[cq.Workplane] = []
    for n in P.FINGERS:
        cuts += finger_pockets(n)
    cuts += thumb_pockets()
    cuts += sheath_fan()
    cuts += servo_bays()
    cuts += wrist_keepout()
    cuts += lug_pockets()
    for c in cuts:
        body = body.cut(c)
    return keep_largest(body, "palm_body", FRAGMENT_LOG)


def split(body: cq.Workplane) -> Tuple[cq.Workplane, cq.Workplane]:
    global SCREWS
    SCREWS = find_screw_sites(body)
    up = body.intersect(box(-BIG, BIG, -BIG, BIG, SPLIT_Z, BIG))
    dn = body.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, SPLIT_Z))
    for (x, y) in SCREWS:
        # M2x8 from the palm (palmar side) into M2 x 3 heat-set inserts (3.2 mm holes) in the dorsal body
        up = up.cut(cyl_z(1.6, SPLIT_Z - 1, SPLIT_Z + 4.5, x=x, y=y))
        dn = dn.cut(cyl_z(1.1, SPLIT_Z - 3.5, SPLIT_Z + 1, x=x, y=y)).cut(cyl_z(2.1, -BIG, SPLIT_Z - 3.0, x=x, y=y))
    for h in lug_screw_holes("dorsal"):
        up = up.cut(h)
    for h in lug_screw_holes("palmar"):
        dn = dn.cut(h)
    for y in BAR_SCREWS_Y:
        # sheath-stop bar: M2x16 from the palm side, through the bar, self-tapping into the dorsal body
        up = up.cut(cyl_z(0.8, -4.0, 3.0, x=BAR_SCREW_X, y=y))
        dn = dn.cut(cyl_z(1.1, -BIG, SPLIT_Z + 1, x=BAR_SCREW_X, y=y)).cut(cyl_z(2.1, -BIG, -15.0, x=BAR_SCREW_X, y=y))
    return keep_largest(up, "palm_dorsal", FRAGMENT_LOG), keep_largest(dn, "palm_palmar", FRAGMENT_LOG)


BAR_SCREW_X = 47.5
BAR_SCREWS_Y = (-29.6, 29.6)


def sheath_stop_bar(n_holes: Dict[str, int] = None) -> cq.Workplane:
    """Removable bar with Bowden sheath stops: 2.05 mm pockets 6 mm deep + 1.2 mm tendon holes."""
    bar = box(44.3, 50.7, -31.6, 31.6, -13.2, -3.3).edges("|X").fillet(1.5)
    ys = np.linspace(-26.0, 26.0, 12)
    for i, y in enumerate(ys):
        for z in (-10.6, -6.0):
            bar = bar.cut(cyl_x(P.SHEATH_OD / 2 + 0.03, 44.0, 44.3 + 6.0, y=float(y), z=z))
            bar = bar.cut(cyl_x(P.TENDON_HOLE / 2, 44.0, 51.5, y=float(y), z=z))
    for y in BAR_SCREWS_Y:
        bar = bar.cut(cyl_z(1.1, -14, -2, x=BAR_SCREW_X, y=y))
    return bar


def abd_servo_strap() -> cq.Workplane:
    L, W, H = SERVO_POCKET
    s = box(0, 8.0, -W / 2 - 4, W / 2 + 4, 0, 2.0)
    for y in (-W / 2 - 2, W / 2 + 2):
        s = s.cut(cyl_z(1.1, -1, 3, x=4.0, y=y))
    return s


# ----------------------------------------------------------------------------- wrist (palm side)
# Palm-side "carpal" concavity: the forearm lugs and the cardan ring sweep this volume relative to the
# palm over the full wrist ROM (flex -70..75 x dev -20..30).  Radii = swept maximum + 1 mm; the sweep is
# recomputed and checked against the printed parts by analysis/interference.wrist_check.
KEEP_R = 27.2            # |y| <= KEEP_Y: forearm lug bosses at full flexion / extension
KEEP_Y = 17.5
KEEP2_R = 23.5           # ulnar side, outside the palm lug: flexion-stop legs of the ring (dorsal/palmar only)
KEEP2_Y = (-25.5, -17.5)
LUG_ARM_X1 = 27.0        # palm lug arm length (x) — clamped between the palm halves
LUG_SCREW_X = (16.5, 23.5)


def wrist_keepout() -> List[cq.Workplane]:
    from .lib import cyl_y
    k = [cyl_y(KEEP_R, -KEEP_Y, KEEP_Y)]
    yc, yh = 0.5 * (KEEP2_Y[0] + KEEP2_Y[1]), 0.5 * (KEEP2_Y[1] - KEEP2_Y[0])
    for p0, p1 in ((35.0, 90.0), (-90.0, -35.0)):
        k.append(sector_y(0.0, p0, p1, R=KEEP2_R, y_half=yh).translate((0, yc, 0)))
    return k


def lug_span(side: int) -> Tuple[float, float]:
    from .arm_parts import PALM_LUG
    return tuple(sorted((side * PALM_LUG[0], side * PALM_LUG[1])))


def lug_pockets() -> List[cq.Workplane]:
    """Seats for the two palm lugs (+0.2 mm) and the flexion pulley (cable clearance)."""
    from .arm_parts import FLEX_DISC_T, PALM_LUG
    from .lib import cyl_y
    W = P.WRIST
    lr = W.lug_r
    out = []
    for side in (1, -1):
        ya, yb = lug_span(side)
        out.append(box(-lr, LUG_ARM_X1 + 0.2, ya - 0.2, yb + 0.2, -lr - 0.2, lr + 0.2))
        out.append(cyl_y(lr + 0.4, ya - 0.2, yb + 0.2))
    out.append(cyl_y(W.r_pulley + 3.0, -PALM_LUG[1] - FLEX_DISC_T - 0.6, -PALM_LUG[1] + 0.2))
    return out


def lug_screw_holes(part: str) -> List[cq.Workplane]:
    """2 x M2.5x25 per lug, from the palmar face through the lug into the dorsal half (self-tapping)."""
    out = []
    for side in (1, -1):
        ya, yb = lug_span(side)
        y = 0.5 * (ya + yb)
        for x in LUG_SCREW_X:
            if part == "lug":
                out.append(cyl_z(1.4, -BIG, BIG, x=x, y=y))
            elif part == "dorsal":
                out.append(cyl_z(1.05, -BIG, 13.0, x=x, y=y))
            else:
                out.append(cyl_z(1.4, -BIG, BIG, x=x, y=y))
                out.append(cyl_z(2.6, -BIG, -12.0, x=x, y=y))
    return out


def wrist_palm_lug(side: int) -> cq.Workplane:
    """Palm half of the wrist cardan (one per side): boss on the flexion pin + arm clamped in the palm.

    The ulnar (-y) lug also carries the flexion pulley (groove radius W.r_pulley) of the wrist tendon loop.
    """
    from .arm_parts import FLEX_DISC_T, FLEX_LOOP_Y, PALM_LUG
    from .lib import cyl_y
    W = P.WRIST
    lr = W.lug_r
    ya, yb = lug_span(side)
    lug = cyl_y(lr, ya, yb).union(box(0.0, LUG_ARM_X1, ya, yb, -lr, lr))
    if side < 0:
        y0 = -PALM_LUG[1] - FLEX_DISC_T
        disc = cyl_y(W.r_pulley + 1.25, y0, -PALM_LUG[1] + 0.01)
        gw = 1.6
        disc = disc.cut(cyl_y(W.r_pulley + 3.0, FLEX_LOOP_Y - gw / 2, FLEX_LOOP_Y + gw / 2).cut(
            cyl_y(W.r_pulley - 0.6, FLEX_LOOP_Y - gw, FLEX_LOOP_Y + gw)))
        # anchor: the loop is one cable wrapped over the front; a crimp sits in a radial pocket at +x
        disc = disc.cut(cyl_x(1.25, W.r_pulley - 4.0, W.r_pulley + 3.0, y=FLEX_LOOP_Y, z=0.0))
        lug = lug.union(disc)
    lug = lug.cut(cyl_y_local((W.pin_d + 0.25) / 2, -BIG, BIG))                 # running fit on the flex pin
    for h in lug_screw_holes("lug"):
        lug = lug.cut(h)
    for env in thumb_pockets(yoke_only=True):                                     # CMC yoke swing clearance
        lug = lug.cut(env)
    return keep_largest(lug)


def cyl_y_local(r, y0, y1, x=0.0, z=0.0):
    return cq.Workplane().add(cq.Solid.makeCylinder(r, y1 - y0, pnt=cq.Vector(x, y0, z), dir=cq.Vector(0, 1, 0)))
