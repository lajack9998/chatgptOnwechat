"""CadQuery helpers shared by all PhoneHand parts."""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import cadquery as cq

V = cq.Vector
BIG = 400.0


def box(x0, x1, y0, y1, z0, z1) -> cq.Workplane:
    return cq.Workplane().add(cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, pnt=V(x0, y0, z0)))


def cyl_y(r, y0, y1, x=0.0, z=0.0) -> cq.Workplane:
    return cq.Workplane().add(cq.Solid.makeCylinder(r, y1 - y0, pnt=V(x, y0, z), dir=V(0, 1, 0)))


def cyl_z(r, z0, z1, x=0.0, y=0.0) -> cq.Workplane:
    return cq.Workplane().add(cq.Solid.makeCylinder(r, z1 - z0, pnt=V(x, y, z0), dir=V(0, 0, 1)))


def cyl_x(r, x0, x1, y=0.0, z=0.0) -> cq.Workplane:
    return cq.Workplane().add(cq.Solid.makeCylinder(r, x1 - x0, pnt=V(x0, y, z), dir=V(1, 0, 0)))


def rod(p0: Sequence[float], p1: Sequence[float], r: float, ext: float = 0.0) -> cq.Workplane:
    """Cylinder between two points (optionally extended by ext at both ends)."""
    a, b = V(*p0), V(*p1)
    d = b - a
    L = d.Length
    u = d.normalized()
    a = a - u * ext
    return cq.Workplane().add(cq.Solid.makeCylinder(r, L + 2 * ext, pnt=a, dir=u))


def sphere(r, c=(0, 0, 0)) -> cq.Workplane:
    return cq.Workplane().add(cq.Solid.makeSphere(r, pnt=V(*c), angleDegrees1=-90, angleDegrees2=90))


def psi_dir(psi_deg: float) -> Tuple[float, float]:
    """Direction in the (x, z) plane for joint angle psi: 0 = +x, 90 = -z (palmar), -90 = +z."""
    a = math.radians(psi_deg)
    return math.cos(a), -math.sin(a)


def sector_y(apex_x: float, psi0: float, psi1: float, R: float = BIG, y_half: float = BIG) -> cq.Workplane:
    """Prism (extruded along y) of the angular sector psi in [psi0, psi1] around (apex_x, 0)."""
    n = max(3, int(abs(psi1 - psi0) / 20) + 2)
    pts = [(apex_x, 0.0)]
    for i in range(n + 1):
        dx, dz = psi_dir(psi0 + (psi1 - psi0) * i / n)
        pts.append((apex_x + R * dx, R * dz))
    return cq.Workplane("XZ").polyline(pts).close().extrude(y_half, both=True)


def ellipse_loft(stations: Sequence[Tuple[float, float, float]], ruled: bool = False) -> cq.Workplane:
    """Loft through ellipses; stations = [(x, width, height), ...] with increasing x."""
    x0, w0, h0 = stations[0]
    wp = cq.Workplane("YZ", origin=(x0, 0, 0)).ellipse(w0 / 2, h0 / 2)
    prev = x0
    for x, w, h in stations[1:]:
        wp = wp.workplane(offset=x - prev).ellipse(w / 2, h / 2)
        prev = x
    return wp.loft(combine=True, ruled=ruled)


def superellipse_pts(a: float, b: float, n: float = 3.0, k: int = 48) -> List[Tuple[float, float]]:
    pts = []
    for i in range(k):
        t = 2 * math.pi * i / k
        c, s = math.cos(t), math.sin(t)
        pts.append((a * math.copysign(abs(c) ** (2 / n), c), b * math.copysign(abs(s) ** (2 / n), s)))
    return pts


def rrect_loft(stations: Sequence[Tuple[float, float, float, float]], n: float = 3.2) -> cq.Workplane:
    """Loft through super-ellipses (rounded rectangles) stations = [(x, width, height, zc), ...]."""
    wp = None
    prev = None
    for x, w, h, zc in stations:
        pts = [(py, pz + zc) for py, pz in superellipse_pts(w / 2, h / 2, n)]
        if wp is None:
            wp = cq.Workplane("YZ", origin=(x, 0, 0)).spline(pts, periodic=True).close()
        else:
            wp = wp.workplane(offset=x - prev).spline(pts, periodic=True).close()
        prev = x
    return wp.loft(combine=True)


def counterbored_hole(p_surface: Sequence[float], direction: Sequence[float], d: float, depth: float,
                      cb_d: float, cb_depth: float) -> cq.Workplane:
    """Hole that starts at a surface point and goes 'direction' (into the part)."""
    u = V(*direction).normalized()
    s = V(*p_surface)
    h = cq.Solid.makeCylinder(d / 2, depth + 1.0, pnt=s - u * 1.0, dir=u)
    c = cq.Solid.makeCylinder(cb_d / 2, cb_depth + 3.0, pnt=s - u * 3.0, dir=u)
    return cq.Workplane().add(h).union(cq.Workplane().add(c))


def union_all(items: Iterable[cq.Workplane]) -> cq.Workplane:
    out = None
    for it in items:
        out = it if out is None else out.union(it)
    return out


def mirror_y(wp: cq.Workplane) -> cq.Workplane:
    return wp.mirror("XZ")


def text_engrave(wp: cq.Workplane, txt: str, at: Tuple[float, float, float], normal=(0, 0, 1),
                 size: float = 3.0, depth: float = 0.4) -> cq.Workplane:
    try:
        pl = cq.Plane(origin=at, xDir=(1, 0, 0) if abs(normal[0]) < 0.9 else (0, 1, 0), normal=normal)
        t = cq.Workplane(pl).text(txt, size, -depth, combine=False, halign="center", valign="center")
        return wp.cut(t)
    except Exception:
        return wp


def place(wp: cq.Workplane, T) -> cq.Workplane:
    """Rigidly move a Workplane's solids by a 4x4 homogeneous matrix (numpy)."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    T = np.asarray(T, float)
    rv = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    ang = float(np.linalg.norm(rv))
    t = V(*T[:3, 3])
    loc = cq.Location(t, V(*(rv / ang)), math.degrees(ang)) if ang > 1e-12 else cq.Location(t)
    return cq.Workplane().add([s.moved(loc) for s in wp.solids().vals()])


def involute_gear(module: float, teeth: int, width: float, bore: float = 0.0, pressure_deg: float = 20.0,
                  backlash: float = 0.25, pts_per_flank: int = 7) -> cq.Workplane:
    """Spur gear (z-extruded) with true involute flanks; standard addendum 1.0 m, dedendum 1.25 m."""
    import numpy as np

    m, z = module, teeth
    rp = m * z / 2
    rb = rp * math.cos(math.radians(pressure_deg))
    ra = rp + m
    rf = max(rp - 1.25 * m, 0.5)

    def inv(a):
        return math.tan(a) - a

    # half tooth thickness angle at the pitch circle (minus backlash)
    t_half = (math.pi / (2 * z)) - backlash / (2 * rp)
    a_p = math.acos(rb / rp)
    profile = []
    for i in range(pts_per_flank + 1):
        r = max(rb, rf) + (ra - max(rb, rf)) * i / pts_per_flank
        a = math.acos(min(1.0, rb / r))
        th = t_half + inv(a_p) - inv(a)
        profile.append((r, th))
    pts = []
    for k in range(z):
        c = 2 * math.pi * k / z
        flank1 = [(r * math.cos(c - th), r * math.sin(c - th)) for r, th in profile]
        flank2 = [(r * math.cos(c + th), r * math.sin(c + th)) for r, th in reversed(profile)]
        root_a = c - profile[0][1] - 0.0
        pts.append((rf * math.cos(root_a), rf * math.sin(root_a)))
        pts += flank1 + flank2
        root_b = c + profile[0][1]
        pts.append((rf * math.cos(root_b), rf * math.sin(root_b)))
    # remove consecutive duplicates
    clean = [pts[0]]
    for p in pts[1:]:
        if (p[0] - clean[-1][0]) ** 2 + (p[1] - clean[-1][1]) ** 2 > 1e-6:
            clean.append(p)
    g = cq.Workplane("XY").polyline(clean).close().extrude(width)
    if bore > 0:
        g = g.cut(cq.Workplane("XY").circle(bore / 2).extrude(width + 2).translate((0, 0, -1)))
    return g
