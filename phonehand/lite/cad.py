"""Printed parts of the low-cost edition, each in the base frame at its assembled place (arm parts: in their own
link frame, origin on the joint axis, x along the link, z as in the base frame)."""
from __future__ import annotations

from typing import Dict, Tuple

import cadquery as cq

from ..cad.lib import box, cyl_x, cyl_y, cyl_z, union_all
from . import params as L

CL = 0.25                                   # pocket clearance per side
SL, SW = L.SV_L, L.SV_W
W = 2.8                                     # pocket wall
M3_TAP, M3, M3_HEAD = 2.7, 3.4, 6.4         # M3 screws cut their own thread in PETG
M4, M4_HEAD = 4.5, 8.5

# hobby servo (SG90 / MG90S class): case, ears, shaft.  These vary by maker: measure before printing.
MS_L, MS_W = 22.8, 12.2
MS_EAR_L, MS_EAR_PITCH = 32.5, 28.0
MS_SHAFT = 5.9                              # shaft axis from the near case end


def _vfillet(w, r):
    return w.edges("|Z").fillet(r)


def _corner_pads(cx: float, z0: float, z1: float, far: int) -> cq.Workplane:
    """Two pads that reach down to the servo's lower face at the corners beside the horn (far: +1 / -1 = the horn
    end of the case lies toward +x / -x).  In the servo's frame: x along the case, centre at cx."""
    xs = sorted((cx + far * (SL / 2 + CL), cx + far * 19.6))
    return box(*xs, 9.2, SW / 2 + CL, z0, z1).union(box(*xs, -SW / 2 - CL, -9.2, z0, z1))


def _horn_holes(b: cq.Workplane, seat: Tuple[float, float], x0: float = 0.0) -> cq.Workplane:
    """4 x M3 on the horn's circle, heads in the z range `seat`; opening for the horn's centre screw."""
    b = b.cut(cyl_z(3.0, 0, 200, x0))                                          # 0.8 mm web to the screw heads
    for k in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        x, y = x0 + k[0] * L.HORN_PCD / 2, k[1] * L.HORN_PCD / 2
        b = b.cut(cyl_z(M3 / 2, 0, 200, x, y)).cut(cyl_z(M3_HEAD / 2, *seat, x, y))
    return b


SEAT = 5.2                                  # M3 x 8 head seat above the horn face: 2.8 mm of screw in the 2.5 mm horn


# ------------------------------------------------------------------ deck
def deck() -> cq.Workplane:
    hw, zh, zl = L.DECK_HW, L.DECK_Z, L.DECK_LOW_Z
    d = box(-hw, hw, 0, L.DECK_L, 0, zl).union(box(-hw, hw, 0, L.DECK_HIGH_Y, 0, zh))
    d = d.union(box(-hw, hw, -L.STOP_T, 0, 0, zh + L.STOP_UP))
    # coil carriage window: 55 wide opening on 3 mm ledges (z 4)
    y0, y1 = L.COIL_Y[0] - 27.5, L.COIL_Y[1] + 27.5
    d = d.cut(box(-23.5, 23.5, y0 + 4, y1 - 4, -1, 20)).cut(box(-27.5, 27.5, y0, y1, 4.0, 20))
    d = d.cut(box(-6, 6, -L.STOP_T - 1, y0 + 6, -1, 4.0))                      # coil lead channel, to the front
    # screws to the board
    for x in (-hw + 5, hw - 5):
        for y in (12.0, L.DECK_L - 14.0):
            z = zh if y < 50 else zl
            d = d.cut(cyl_z(M4 / 2, -1, 20, x, y)).cut(cyl_z(M4_HEAD / 2, z - 4.6, 20, x, y))
    return d


COIL_FLOOR = 5.5                            # coil (up to 3 mm) + 0.5 mm foam end 1 mm below the deck surface


def coil_carriage() -> cq.Workplane:
    """Drops into the deck window (slides 33 mm along the phone); the coil lies in its tray, 1 mm below the deck
    surface.  An open centre lets the temperature sensor's bead touch the phone's back through foam."""
    c = box(-27.1, 27.1, -27.1, 27.1, 0, 9.0)
    c = c.cut(cyl_z(L.COIL_D / 2 + 0.6, COIL_FLOOR, 20))
    c = c.cut(cyl_z(8.0, -1, 20)).cut(box(-5, 5, -30, -7, -2, 7.0))
    return c


RAMP = (0.8, L.DECK_Z - L.DECK_LOW_Z - 0.6, 24.0)       # height at the low end, at the high end, length


def bump_wedge() -> cq.Workplane:
    """Sliding ramp under the camera bump (or the plain back) of the phone's upper end.  Its slope (11 deg) is
    below the friction angle, so it stays where it is pushed; non-slip tape goes under it, foam tape on it."""
    a, b, ln = RAMP
    return (cq.Workplane("YZ", origin=(-L.DECK_HW, 0, 0))
            .polyline([(0, 0), (ln, 0), (ln, b), (0, a)]).close().extrude(2 * L.DECK_HW))


# ------------------------------------------------------------------ shoulder
Z_CASE = L.Z_SHOULDER - L.SV_HI             # highest face of the shoulder servo's case (48.3)
Z_SPLATE = Z_CASE + 2.4                     # top of the tower


def shoulder_tower() -> cq.Workplane:
    """The servo stands in it, horn up (its long side along y, horn toward +y); it goes in from below."""
    cy = -L.SHAFT_OFF
    x1, y0, y1 = SW / 2 + CL + W, cy - SL / 2 - CL - W, cy + SL / 2 + CL + W
    t = _vfillet(box(-x1, x1, y0, y1, 0, Z_SPLATE), 3.0)
    fl = _vfillet(box(-x1, x1, y0 - 13, y1 + 13, 0, 6), 4.0)
    t = t.union(fl)
    t = t.cut(box(-SW / 2 - CL, SW / 2 + CL, cy - SL / 2 - CL, cy + SL / 2 + CL, -1, Z_CASE))
    pads = _corner_pads(cy, Z_CASE - (L.SV_LO - L.SV_HI) + 0.1, Z_CASE + 1, 1)
    t = t.union(pads.rotate((0, 0, 0), (0, 0, 1), 90))
    t = t.cut(cyl_z(11.0, 0, 60))
    # the servo's two sockets are on its underside: plugs and cables leave through the outer side
    yc = -(L.SV_CONN[0] + L.SV_CONN[1]) / 2
    t = t.cut(box(SW / 2 - 1, x1 + 1, yc - 8, yc + 8, 6.5, 17.0))
    for y in (cy - 14, cy + 14):                                              # clamp screws: no play in the pocket
        for z in (24.0, 40.0):
            t = t.cut(cyl_x(M3_TAP / 2, SW / 2, x1 + 1, y, z))
    for y in (y0 - 6.5, y1 + 6.5):
        for x in (-9, 9):
            t = t.cut(cyl_z(M4 / 2, -1, 10, x, y))
    return t.translate((L.SX, L.SY, 0))


def shoulder_pad() -> cq.Workplane:
    """Under the servo's rear plateau: the tower presses the case down on it.  Open around the sockets."""
    cy = -L.SHAFT_OFF
    top = L.Z_SHOULDER - L.SV_REAR + 0.1
    p = box(-SW / 2 + .2, SW / 2 - .2, cy - SL / 2 + .2, cy + SL / 2 - .2, 0, 2.4)
    return p.union(box(-9, 9, -30, -20.4, 0, top)).translate((L.SX, L.SY, 0))


# ------------------------------------------------------------------ links
Z_ECASE = L.Z_ELBOW + L.SV_HI               # lowest face of the elbow servo's case (51.7)
Z_ETOP = L.Z_ELBOW + L.SV_REAR              # its rear plateau (86.4)
Z_POD = Z_ECASE + 27.0                      # top of the pocket walls


def _lid_posts():
    cx = L.L1 - L.SHAFT_OFF
    y = SW / 2 + CL + W + 1.2
    return [(x, s * y) for x in (cx - SL / 2 - CL - W + 3.4, cx + SL / 2 + CL + W - 3.4) for s in (1, -1)]


def link1() -> cq.Workplane:
    z0, z1 = L.Z_LINK1
    cx = L.L1 - L.SHAFT_OFF
    hw = SW / 2 + CL + W
    xa, xb = cx - SL / 2 - CL - W, cx + SL / 2 + CL + W
    b = cyl_z(17.0, z0, z1).union(box(0, xa + 5, -11, 11, z0, z1)).union(cyl_z(L.BOSS_R, L.Z_SHOULDER, z0 + 1))
    pod = _vfillet(box(xa, xb, -hw, hw, Z_ECASE - 2.4, Z_POD), 3.0)
    b = b.union(pod)
    b = b.cut(box(cx - SL / 2 - CL, cx + SL / 2 + CL, -SW / 2 - CL, SW / 2 + CL, Z_ECASE, 120))
    b = b.union(_corner_pads(cx, Z_ECASE - 1, Z_ECASE + (L.SV_LO - L.SV_HI) - 0.1, 1))
    b = b.cut(cyl_z(11.0, 40, 60, L.L1))
    b = _horn_holes(b, (L.Z_SHOULDER + SEAT, z1 + 1))                           # shoulder horn: M3 x 8 from above
    for x in (cx - 14, cx + 14):
        b = b.cut(cyl_y(M3_TAP / 2, SW / 2, hw + 1, x, Z_ECASE + 14))
    for x, y in _lid_posts():                                                  # lid screws, in the wall corners
        b = b.union(cyl_z(3.4, Z_POD - 12, Z_POD, x, y))
        b = b.cut(cyl_z(M3_TAP / 2, Z_POD - 11, 120, x, y))
    for x in (28, 40):                                                         # cable ties
        b = b.cut(box(x, x + 3.5, -8.5, -6.5, z0 - 1, z1 + 1)).cut(box(x, x + 3.5, 6.5, 8.5, z0 - 1, z1 + 1))
    return b


def elbow_lid() -> cq.Workplane:
    """Strap across the elbow servo's rear plateau (the sockets beside it stay free): four M3 x 20 pull it down."""
    cx = L.L1 - L.SHAFT_OFF
    y0 = SW / 2 + CL + 0.4
    ps = _lid_posts()
    xs = sorted({p[0] for p in ps})
    yo = abs(ps[0][1]) + 3.4
    top = Z_ETOP + 3.4
    parts = [box(xs[0], xs[1], *sorted((s * y0, s * yo)), top - 5.0, top) for s in (1, -1)]
    parts.append(box(cx - 17.2, cx - 8.0, -yo + 0.5, yo - 0.5, Z_ETOP, top))
    parts += [cyl_z(3.4, Z_POD + 0.4, top, x, y) for x, y in ps]
    b = union_all(parts)
    for x, y in ps:                                                            # heads sunk so that M3 x 20 bites 9 mm
        b = b.cut(cyl_z(M3 / 2, 0, 200, x, y))
    return b


X_MS = L.L2 - 19.5                          # lift servo shaft (link 2 frame)
Z_MS = 59.5                                 # half way up the lifting tab's travel
Z_GUIDE = 80.0                              # lower end of the upper pen guide
Y_EAR = -1.0                                # the ears rest on this face of the bracket (servo body toward +y)


def link2() -> cq.Workplane:
    """Hangs under the elbow horn; carries the pen guide, the lift servo and the upper guide / tag post."""
    z0, z1 = L.Z_LINK2
    p = L.L2
    b = cyl_z(14.0, z0, z1).union(cyl_z(L.BOSS_R, z1 - 1, L.Z_ELBOW)).union(box(0, p, -11, 11, z0, z1)).union(cyl_z(10.0, z0, z1 + 3.0, p))
    # bracket for the lift servo: a plate across y, open window for the case, screwed through its ears
    e0, e1 = X_MS + MS_SHAFT - MS_L / 2 - MS_EAR_L / 2 - 1.5, X_MS + MS_SHAFT - MS_L / 2 + MS_EAR_L / 2 + 1.5
    cxm = X_MS + MS_SHAFT - MS_L / 2
    e1 = min(e1, p - 7.6)
    b = b.union(box(e0, e1, Y_EAR, Y_EAR + 3.0, z1 - 1, Z_MS + 10))
    b = b.cut(box(cxm - MS_L / 2 - .3, cxm + MS_L / 2 + .3, Y_EAR - 5, 40, Z_MS - MS_W / 2 - .3, Z_MS + MS_W / 2 + .3))
    for s in (1, -1):                                                          # the servo's own self-tapping screws
        b = b.cut(cyl_y(0.8, Y_EAR - 1, Y_EAR + 4, cxm + s * MS_EAR_PITCH / 2, Z_MS))
    # post behind the pen (+y side) up to the upper guide
    b = b.union(box(p - 6, p + 6, 9.4, 16, z0, L.HEAD_Z)).union(box(p - 6.2, p + 6.2, 5.6, 16, z0, z1))
    b = b.union(cyl_z(8.0, Z_GUIDE, L.HEAD_Z, p)).union(box(p - 6, p + 6, 0, 16, Z_GUIDE, L.HEAD_Z))
    b = b.union(box(p - 8.5, p + 8.5, -8.5, 8.5, L.HEAD_Z - 2.5, L.HEAD_Z))            # flat top for the tracking tag
    b = b.cut(cyl_z(L.PEN_D / 2 + 0.15, z0 - 1, 104.0, p))
    b = b.cut(cyl_x(M3 / 2, p, p + 20, 0, 95.0))                               # air / ground-wire hole
    b = _horn_holes(b, (z0 - 1, L.Z_ELBOW - SEAT))                              # elbow horn: M3 x 8 from below
    for x in (22, 32):
        b = b.cut(box(x, x + 3.5, -8.5, -6.5, z0 - 1, z1 + 1)).cut(box(x, x + 3.5, 6.5, 8.5, z0 - 1, z1 + 1))
    return b


def pen_collar() -> cq.Workplane:
    """Clamped on the pen (M3 grub screw); the lift lever pushes its tab up, the spring sits on top.
    Frame: pen axis, z = 0 at the tab's underside."""
    c = cyl_z(7.0, 0, 6.0).union(box(-4, 4, -16, 0, 0, 3.0)).union(box(-10, 4, -16, -10.5, 0, 3.0))
    # two prongs beside the post keep the collar from turning away from the lever
    for s in (1, -1):
        c = c.union(box(*sorted((s * 6.4, s * 9.0)), 2.6, 15.0, 0, 6.0)).union(box(*sorted((s * 3.0, s * 9.0)), 2.6, 5.0, 0, 6.0))
    return c.cut(cyl_z(L.PEN_D / 2 + 0.1, -1, 10)).cut(cyl_x(M3_TAP / 2, 0, 10, 0, 3.0))


# ------------------------------------------------------------------ camera mast (2020 aluminium profile)
def mast_foot() -> cq.Workplane:
    x, y = L.MAST
    f = _vfillet(box(-30, 30, -16, 24, 0, 7), 4).union(_vfillet(box(-14, 14, -14, 14, 0, 42), 3))
    f = f.cut(box(-10.15, 10.15, -10.15, 10.15, 3, 60))
    for z in (16.0, 33.0):
        f = f.cut(cyl_y(M3 / 2, 0, 20, 0, z))                                  # M3 into a T-nut in the profile
    for sx in (-23, 23):
        for yy in (-8, 16):
            f = f.cut(cyl_z(M4 / 2, -1, 10, sx, yy))
    return f.translate((x, y, 0))


Z_BOOM = L.CAM[2] + 23.0                    # tray 3 + rib 11 + board and lens ~9 below the boom


def boom() -> cq.Workplane:
    """Holds the camera tray over the phone's middle; slides on the mast to set the height."""
    x, y = L.MAST
    zc = Z_BOOM
    b = _vfillet(box(-14, 14, y - 14, y + 14, zc - 8, zc + 24), 3)
    b = b.union(box(-10, 10, L.CAM[1] + 20, y, zc, zc + 5)).union(box(-2, 2, L.CAM[1] + 20, y - 12, zc + 5, zc + 14))
    b = b.union(_vfillet(box(-28, 28, L.CAM[1] - 28, L.CAM[1] + 28, zc, zc + 5), 4))
    b = b.cut(box(-10.15, 10.15, y - 10.15, y + 10.15, zc - 20, zc + 40))
    for z in (zc + 2, zc + 16):
        b = b.cut(cyl_y(M3 / 2, y, y + 20, 0, z))
    b = b.cut(cyl_z(17.0, zc - 1, zc + 20, 0, L.CAM[1]))
    for sx in (-22, 22):                                                       # tray screws; square: turn by 90 deg
        for sy in (-22, 22):
            b = b.cut(cyl_z(M3 / 2, zc - 1, zc + 10, sx, L.CAM[1] + sy))
    for s in (-1, 1):                                                          # the board's cable ties run in here
        lo, hi = sorted((s * 16.5, s * 23.0))
        b = b.cut(box(-20, 20, L.CAM[1] + lo, L.CAM[1] + hi, zc - 1, zc + 1.6))
        b = b.cut(box(lo, hi, L.CAM[1] - 20, L.CAM[1] + 20, zc - 1, zc + 1.6))
    return b


def camera_tray() -> cq.Workplane:
    """Plate for the ESP32 camera board, hanging under it with the lens down.  The rib carries the board between its
    two header rows, so the plugs on the board's back have room; two cable ties hold any board up to 34 x 75 mm.
    Screwed under the boom, in either direction (the picture's long side must run along the phone)."""
    zc = Z_BOOM
    t = _vfillet(box(-28, 28, -41, 41, zc - 3, zc), 4).union(box(-7, 7, -30, 30, zc - 14, zc - 3))
    for sx in (-22, 22):
        for sy in (-22, 22):
            t = t.cut(cyl_z(M3_TAP / 2, zc - 5, zc + 5, sx, sy))
    for y in (-22, 18.5):                                                      # holds boards from 50 mm length on
        for sx in (-19.5, 17.5):
            t = t.cut(box(sx, sx + 2, y, y + 3.5, zc - 5, zc + 5))
    return t.translate((0, L.CAM[1], 0))


PARTS: Dict[str, Tuple] = {                 # name: (builder, chinese name, how to print)
    "deck": (deck, "手机托台", "平放，不用支撑"),
    "coil_carriage": (coil_carriage, "充电线圈滑座", "平放，不用支撑"),
    "bump_wedge": (bump_wedge, "镜头凸起托楔", "平放，不用支撑"),
    "shoulder_tower": (shoulder_tower, "肩部舵机座", "倒放（顶面朝下），法兰处加支撑"),
    "shoulder_pad": (shoulder_pad, "肩部舵机垫块", "平放，不用支撑"),
    "link1": (link1, "大臂", "底面朝下，凸台周围加支撑"),
    "elbow_lid": (elbow_lid, "肘部压条", "倒放，不用支撑"),
    "link2": (link2, "小臂（带笔座）", "底面朝下，上导向块下面加支撑"),
    "pen_collar": (pen_collar, "笔夹环", "平放，不用支撑"),
    "mast_foot": (mast_foot, "立柱底座", "平放，不用支撑"),
    "boom": (boom, "相机横臂", "平放，立柱套下面加支撑"),
    "camera_tray": (camera_tray, "摄像头板托盘", "平放，不用支撑"),
}
