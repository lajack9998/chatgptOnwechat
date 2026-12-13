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
ABD_SERVOS = {           # centre of the servo body in the palm frame (right hand)
    "index": (42.0, 21.0, 6.6),
    "little": (30.0, -21.5, 6.6),
}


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
    wy = s.segments[0].w0
    rear = a + (16.5 if s.abd_actuated else 7.0)
    env = box(-rear, jm.R + 3.0, -(wy / 2 + 0.8), wy / 2 + 0.8, -(YOKE_HZ / 2 + 0.7), YOKE_HZ / 2 + 0.7)
    sweep = flex_sweep(jm.R, s.segments[0].h0, wy, jm.lo, jm.hi)
    out = []
    samples = np.linspace(s.abd_lo, s.abd_hi, 3) if s.abd_actuated else [0.0]
    for ab in samples:
        T = fk.base() @ rz(ab) @ tr(a)
        out.append(place(env, T))
        out.append(place(sweep, T))
    # hinge pins (top & bottom) along the hinge axis, press fit in the palm
    B = fk.base()
    c, ax = B[:3, 3], B[:3, 2]
    out.append(rod(c - ax * 40, c + ax * 40, P.PIN_HOLE_PRESS / 2))
    if not s.abd_actuated:
        lock = (B @ np.array([-4.0 + 0.0, wy / 2 - 3.0, 0, 1]))[:3]
        lock = (B @ tr(a) @ np.array([-(a + 4.0), wy / 2 - 3.0, 0, 1]))[:3]
        out.append(rod(lock - ax * 40, lock + ax * 40, 1.05))
    # tendon tunnel from the sheath bar to the yoke slot (behind the hinge)
    slot_rear = (B @ np.array([-8.0, 0, 0, 1]))[:3]
    out.append(rod((47.0, float(np.clip(slot_rear[1], -30, 30)), -8.0), slot_rear, 4.0, ext=1.0))
    return out


def thumb_pockets() -> List[cq.Workplane]:
    tk = ThumbKin()
    T_ = P.THUMB
    j = cmc_joint_spec()
    a = T_.abd_offset
    wy = T_.segments[0].w0 + 2.0
    env = box(-(a + 7.0), j.R + 3.0, -(wy / 2 + 0.8), wy / 2 + 0.8, -13.8, 13.8)
    sweep = flex_sweep(j.R, T_.segments[0].h0, wy, T_.cmc_flex[0], T_.cmc_flex[1])
    out = []
    for ab in np.linspace(T_.cmc_abd[0], T_.cmc_abd[1], 6):
        T = tk.base() @ rz(ab) @ tr(a)
        out.append(place(env, T))
        out.append(place(sweep, T))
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
    bar_slot = box(44.0, 51.0, -31.0, 31.0, -13.5, -3.0)        # sheath-stop bar seat
    wrist_hole = cyl_x(11.0, PALM_X0 - 2, PALM_X0 + 10, z=-4.0)
    return [fan, bar_slot, wrist_hole]


def servo_bays() -> List[cq.Workplane]:
    out = []
    L, W, H = SERVO_POCKET
    for name, (x, y, z) in ABD_SERVOS.items():
        out.append(box(x - L / 2, x + L / 2, y - W / 2, y + W / 2, z - H / 2, z + H / 2))
        out.append(cyl_x(11.5, x + L / 2 - 0.5, x + L / 2 + 5.0, y=y + 6.0, z=z))    # horn sweep (shaft offset)
        out.append(cyl_x(2.3, x - L / 2 - 6, x - L / 2 + 0.5, y=y, z=z - 2))          # cable exit
    return out


def wrist_mount_holes() -> List[cq.Workplane]:
    out = []
    for y in (-17.0, 17.0):
        for z in (-9.0, 9.0):
            out.append(cyl_x(1.8, PALM_X0 - 1, PALM_X0 + 6.0, y=y, z=z))   # M2.5 heat-set insert, OD 3.6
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
    cuts += wrist_mount_holes()
    for c in cuts:
        body = body.cut(c)
    return keep_largest(body, "palm_body", FRAGMENT_LOG)


def split(body: cq.Workplane) -> Tuple[cq.Workplane, cq.Workplane]:
    global SCREWS
    SCREWS = find_screw_sites(body)
    up = body.intersect(box(-BIG, BIG, -BIG, BIG, SPLIT_Z, BIG))
    dn = body.intersect(box(-BIG, BIG, -BIG, BIG, -BIG, SPLIT_Z))
    for (x, y) in SCREWS:
        # M2x8 from the palm (palmar side) into M2 heat-set inserts (OD 3.2, L 3) in the dorsal body
        up = up.cut(cyl_z(1.6, SPLIT_Z - 1, SPLIT_Z + 4.5, x=x, y=y))
        dn = dn.cut(cyl_z(1.1, SPLIT_Z - 3.5, SPLIT_Z + 1, x=x, y=y)).cut(cyl_z(2.1, -BIG, SPLIT_Z - 3.0, x=x, y=y))
    return keep_largest(up, "palm_dorsal", FRAGMENT_LOG), keep_largest(dn, "palm_palmar", FRAGMENT_LOG)


def sheath_stop_bar(n_holes: Dict[str, int] = None) -> cq.Workplane:
    """Removable bar with Bowden sheath stops: 2.05 mm pockets 6 mm deep + 1.2 mm tendon holes."""
    bar = box(44.3, 50.7, -30.6, 30.6, -13.2, -3.3).edges("|X").fillet(1.5)
    ys = np.linspace(-27.5, 27.5, 12)
    for i, y in enumerate(ys):
        for z in (-10.6, -6.0):
            bar = bar.cut(cyl_x(P.SHEATH_OD / 2 + 0.03, 44.0, 44.3 + 6.0, y=float(y), z=z))
            bar = bar.cut(cyl_x(P.TENDON_HOLE / 2, 44.0, 51.5, y=float(y), z=z))
    for y in (-29.3, 29.3):
        bar = bar.cut(cyl_z(0.9, -14, -2, x=47.5, y=y))
    return bar


def abd_servo_strap() -> cq.Workplane:
    L, W, H = SERVO_POCKET
    s = box(0, 8.0, -W / 2 - 4, W / 2 + 4, 0, 2.0)
    for y in (-W / 2 - 2, W / 2 + 2):
        s = s.cut(cyl_z(1.1, -1, 3, x=4.0, y=y))
    return s


def wrist_palm_fork() -> cq.Workplane:
    """Palm side of the wrist cardan: lugs on the flexion axis (y) + flange + pushrod ball-stud ears."""
    W = P.WRIST
    lug_in = W.ring_od / 2 + 0.6
    lug_out = lug_in + 6.5
    flange = box(PALM_X0 - 6.0, PALM_X0, -27.0, 27.0, -17.0, 15.0).edges("|X").fillet(5.0)
    lugs = []
    for s in (1, -1):
        y0, y1 = sorted((s * lug_in, s * lug_out))
        lug = box(-9.0, PALM_X0 - 5.0, y0, y1, -9.0, 9.0).union(cyl_y_local(9.0, y0, y1))
        lugs.append(lug)
    out = flange.union(union_all(lugs))
    ears = []
    for s in (1, -1):
        ear = box(PALM_X0 - 6.0, PALM_X0, s * 18.0 - 5.0, s * 18.0 + 5.0, 13.0, 21.0).edges("|X").fillet(2.0)
        ears.append(ear)
    out = out.union(union_all(ears))
    out = out.cut(cyl_x(11.0, PALM_X0 - 8, PALM_X0 + 1, z=-4.0))                 # sheath bundle
    out = out.cut(cq.Workplane().add(cq.Solid.makeCylinder(W.pin_d / 2 - 0.05, 80, pnt=cq.Vector(0, -40, 0),
                                                            dir=cq.Vector(0, 1, 0))))
    for y in (-17.0, 17.0):
        for z in (-9.0, 9.0):
            out = out.cut(cyl_x(1.4, PALM_X0 - 7, PALM_X0 + 1, y=y, z=z))
            out = out.cut(cyl_x(2.6, PALM_X0 - 7, PALM_X0 - 3.5, y=y, z=z))
    for s in (1, -1):
        out = out.cut(cyl_z(1.25, 12.0, 22.0, x=PALM_X0 - 3.0, y=s * 18.0))       # M3 ball stud (tapped 2.5)
    return out


def cyl_y_local(r, y0, y1, x=0.0, z=0.0):
    return cq.Workplane().add(cq.Solid.makeCylinder(r, y1 - y0, pnt=cq.Vector(x, y0, z), dir=cq.Vector(0, 1, 0)))
