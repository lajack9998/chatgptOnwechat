"""Printed parts of the low-cost edition, each in the base frame at its assembled place (arm parts: in their own
link frame, origin on the joint axis, x along the link, z as in the base frame)."""
from __future__ import annotations

from typing import Dict, Tuple

import cadquery as cq

from ..cad.lib import box, cyl_x, cyl_y, cyl_z, union_all
from . import params as L

CL = 0.25                                   # pocket clearance per side
SL, SW, SH = L.SERVO.body                   # 45.2 x 24.7 x 35
W = 2.8                                     # pocket wall
M2_TAP, M2, M2_HEAD = 1.7, 2.4, 4.4
M3_TAP, M3, M3_HEAD = 2.7, 3.4, 6.4         # M3 screws cut their own thread in PETG
M4, M4_HEAD = 4.5, 8.5

# hobby servo (SG90 / MG90S class): case, ears, shaft.  These vary by maker: measure before printing.
MS_L, MS_W = 22.8, 12.2
MS_EAR_L, MS_EAR_PITCH = 32.5, 28.0
MS_SHAFT = 5.9                              # shaft axis from the near case end


def _vfillet(w, r):
    return w.edges("|Z").fillet(r)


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


def coil_carriage() -> cq.Workplane:
    """Drops into the deck window (slides 33 mm along the phone); the coil lies in its tray, 1 mm below the deck
    surface.  An open centre lets the temperature sensor's bead touch the phone's back through foam."""
    c = box(-27.1, 27.1, -27.1, 27.1, 0, 9.0)
    c = c.cut(cyl_z(L.COIL_D / 2 + 0.6, 2.0, 20))
    c = c.cut(cyl_z(8.0, -1, 20)).cut(box(-5, 5, -30, -7, 2.0 - 4, 5.0))
    return c


RAMP = (0.8, L.DECK_Z - L.DECK_LOW_Z - 0.6, 44.0)       # height at the low end, at the high end, length


def bump_wedge() -> cq.Workplane:
    """Sliding ramp under the camera bump (or the plain back) of the phone's upper end.  Its slope (6 deg) is far
    below the friction angle, so it stays where it is pushed; non-slip tape goes under it, foam tape on it."""
    a, b, ln = RAMP
    return (cq.Workplane("YZ", origin=(-L.DECK_HW, 0, 0))
            .polyline([(0, 0), (ln, 0), (ln, b), (0, a)]).close().extrude(2 * L.DECK_HW))


# ------------------------------------------------------------------ shoulder
Z_CASE = L.Z_LINK1[0] - L.HORN_FACE         # top of the shoulder servo's case (46)


def shoulder_tower() -> cq.Workplane:
    """The servo stands in it, shaft up (its long side along y, shaft toward +y)."""
    cy = -L.SHAFT_OFF
    x1, y0, y1 = SW / 2 + CL + W, cy - SL / 2 - CL - W, cy + SL / 2 + CL + W
    t = _vfillet(box(-x1, x1, y0, y1, 0, Z_CASE + 2.4), 3.0)
    fl = _vfillet(box(-x1, x1, y0 - 13, y1 + 13, 0, 6), 4.0)
    t = t.union(fl)
    t = t.cut(box(-SW / 2 - CL, SW / 2 + CL, cy - SL / 2 - CL, cy + SL / 2 + CL, -1, Z_CASE))
    t = t.cut(cyl_z(13.0, 0, 60))
    t = t.cut(box(-8, 8, y0 - 1, y0 + 5, 6.5, 26))                             # cable (rear side of the case)
    for y in (cy - 12, cy + 12):                                              # clamp screws: no play in the pocket
        for z in (20.0, 36.0):
            t = t.cut(cyl_x(M3_TAP / 2, SW / 2, x1 + 1, y, z))
    for y in (y0 - 6.5, y1 + 6.5):
        for x in (-9, 9):
            t = t.cut(cyl_z(M4 / 2, -1, 10, x, y))
    return t.translate((L.SX, L.SY, 0))


def shoulder_pad() -> cq.Workplane:
    """Fills the space under the servo, so the tower presses the case down on the board."""
    cy = -L.SHAFT_OFF
    p = box(-SW / 2 + .2, SW / 2 - .2, cy - SL / 2 + .2, cy + SL / 2 - .2, 0, Z_CASE - SH - 0.2)
    return p.cut(box(-8, 8, cy - SL / 2 - 1, cy - SL / 2 + 16, 3, 20)).translate((L.SX, L.SY, 0))


# ------------------------------------------------------------------ links
Z_ECASE = L.Z_LINK2[1] + L.HORN_FACE        # lower face of the elbow servo's case (52)
Z_ETOP = Z_ECASE + SH                       # 87


def link1() -> cq.Workplane:
    z0, z1 = L.Z_LINK1
    cx = L.L1 - L.SHAFT_OFF
    hw = SW / 2 + CL + W
    xa, xb = cx - SL / 2 - CL - W, cx + SL / 2 + CL + W
    b = cyl_z(17.0, z0, z1).union(box(0, xa + 5, -11, 11, z0, z1))
    pod = _vfillet(box(xa, xb, -hw, hw, Z_ECASE - 2.4, Z_ECASE + 27), 3.0)
    b = b.union(pod)
    b = b.cut(box(cx - SL / 2 - CL, cx + SL / 2 + CL, -SW / 2 - CL, SW / 2 + CL, Z_ECASE, 120))
    b = b.cut(cyl_z(13.0, 40, 60, L.L1))
    for k in ((1, 0), (0, 1), (-1, 0), (0, -1)):                               # shoulder horn: M2 x 8 from above
        x, y = k[0] * L.HORN_PCD / 2, k[1] * L.HORN_PCD / 2
        b = b.cut(cyl_z(M2 / 2, z0 - 1, z1 + 1, x, y)).cut(cyl_z(M2_HEAD / 2, z0 + 5.0, z1 + 1, x, y))
    b = b.cut(cyl_z(3.4, z0 - 1, z1 + 1))                                      # horn centre screw
    for x in (cx - 12, cx + 12):
        b = b.cut(cyl_y(M3_TAP / 2, SW / 2, hw + 1, x, Z_ECASE + 16))
    b = b.cut(box(xa - 1, xa + 6, -8, 8, Z_ECASE + 14, 120))                    # cable, toward the shoulder
    for s in (1, -1):                                                          # lid screws, in the wall corners
        for x in (xa + 3.4, xb - 3.4):
            b = b.union(cyl_z(3.4, Z_ECASE + 15, Z_ECASE + 27, x, s * (hw + 1.2)))
            b = b.cut(cyl_z(M3_TAP / 2, Z_ECASE + 16, 120, x, s * (hw + 1.2)))
    for x in (28, 46):                                                         # cable ties
        b = b.cut(box(x, x + 3.5, -8.5, -6.5, z0 - 1, z1 + 1)).cut(box(x, x + 3.5, 6.5, 8.5, z0 - 1, z1 + 1))
    return b


def elbow_lid() -> cq.Workplane:
    """Strap over the elbow servo: four M3 x 20 pull it down on the case."""
    cx = L.L1 - L.SHAFT_OFF
    hw = SW / 2 + CL + W
    xa, xb = cx - SL / 2 - CL - W, cx + SL / 2 + CL + W
    zt = Z_ETOP
    parts = []
    for x in (xa + 3.4, xb - 3.4):
        parts.append(box(x - 3.4, x + 3.4, -hw - 1.2, hw + 1.2, zt, zt + 3.0))
        for s in (1, -1):
            parts.append(cyl_z(3.4, Z_ECASE + 27.4, zt + 3.0, x, s * (hw + 1.2)))
    parts.append(box(xa, xb, hw - 7, hw - 1, zt, zt + 3.0))
    b = union_all(parts)
    b = b.cut(box(cx - SL / 2 - CL, cx + SL / 2 + CL, -SW / 2 - CL, SW / 2 + CL, 0, zt))
    for x in (xa + 3.4, xb - 3.4):
        for s in (1, -1):
            b = b.cut(cyl_z(M3 / 2, 0, 200, x, s * (hw + 1.2)))
    return b


X_MS = L.L2 - 19.5                          # lift servo shaft (link 2 frame)
Z_MS = 59.5                                 # half way up the lifting tab's travel
Y_EAR = -1.0                                # the ears rest on this face of the bracket (servo body toward +y)


def link2() -> cq.Workplane:
    """Hangs under the elbow horn; carries the pen guide, the lift servo and the upper guide / tag post."""
    z0, z1 = L.Z_LINK2
    p = L.L2
    b = cyl_z(14.0, z0, z1).union(box(0, p, -11, 11, z0, z1)).union(cyl_z(10.0, z0, z1 + 3.0, p))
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
    b = b.union(cyl_z(8.0, 85.0, L.HEAD_Z, p)).union(box(p - 6, p + 6, 0, 16, 85.0, L.HEAD_Z))
    b = b.union(box(p - 8.5, p + 8.5, -8.5, 8.5, L.HEAD_Z - 2.5, L.HEAD_Z))            # flat top for the tracking tag
    b = b.cut(cyl_z(L.PEN_D / 2 + 0.15, z0 - 1, 104.0, p))
    b = b.cut(cyl_x(M3 / 2, p, p + 20, 0, 95.0))                               # air / ground-wire hole
    for k in ((1, 0), (0, 1), (-1, 0), (0, -1)):                               # elbow horn: M2 x 8 from below
        x, y = k[0] * L.HORN_PCD / 2, k[1] * L.HORN_PCD / 2
        b = b.cut(cyl_z(M2 / 2, z0 - 1, z1 + 1, x, y)).cut(cyl_z(M2_HEAD / 2, z0 - 1, z1 - 5.0, x, y))
    b = b.cut(cyl_z(3.4, z0 - 1, z1 + 1))
    for x in (22, 32):
        b = b.cut(box(x, x + 3.5, -8.5, -6.5, z0 - 1, z1 + 1)).cut(box(x, x + 3.5, 6.5, 8.5, z0 - 1, z1 + 1))
    return b


def pen_collar() -> cq.Workplane:
    """Clamped on the pen (M3 grub screw); the lift lever pushes its tab up, the spring sits on top.
    Frame: pen axis, z = 0 at the tab's underside."""
    c = cyl_z(7.0, 0, 6.0).union(box(-4, 4, -16, 0, 0, 3.0)).union(box(-10, 4, -16, -10.5, 0, 3.0))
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
    for y in (-37, 34):
        for sx in (-19.5, 17.5):
            t = t.cut(box(sx, sx + 2, y, y + 3.5, zc - 5, zc + 5))
    return t.translate((0, L.CAM[1], 0))


PARTS: Dict[str, Tuple] = {                 # name: (builder, chinese name, how to print)
    "deck": (deck, "手机托台", "平放，不用支撑"),
    "coil_carriage": (coil_carriage, "充电线圈滑座", "平放，不用支撑"),
    "bump_wedge": (bump_wedge, "镜头凸起托楔", "平放，不用支撑"),
    "shoulder_tower": (shoulder_tower, "肩部舵机座", "倒放（顶面朝下），法兰处加支撑"),
    "shoulder_pad": (shoulder_pad, "肩部舵机垫块", "平放，不用支撑"),
    "link1": (link1, "大臂", "底面朝下，两端落差 1.4 mm 处加支撑"),
    "elbow_lid": (elbow_lid, "肘部压条", "倒放，不用支撑"),
    "link2": (link2, "小臂（带笔座）", "底面朝下，上导向块下面加支撑"),
    "pen_collar": (pen_collar, "笔夹环", "平放，不用支撑"),
    "mast_foot": (mast_foot, "立柱底座", "平放，不用支撑"),
    "boom": (boom, "相机横臂", "平放，立柱套下面加支撑"),
    "camera_tray": (camera_tray, "摄像头板托盘", "平放，不用支撑"),
}
