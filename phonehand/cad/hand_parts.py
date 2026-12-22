"""Finger & thumb segments, MCP / CMC yokes, fingertip pads and nail plates.

Joint construction (see docs/DESIGN.md "pin joint envelope"):
  child  = (body ∩ Wc  − lateral Cyl(R+gap)) ∪ tongue Cyl(R)·|y|<t/2
  parent = (body ∩ Wp  − central Cyl(R+gap)) ∪ fork discs Cyl(R)·|y|∈[t/2+g, w/2]
with Wc / Wp angular sectors whose palmar & dorsal reliefs define the hard stops.  This
construction is interference-free over the whole [hard_lo, hard_hi] range by design and is
verified on meshes by analysis/interference.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cadquery as cq

from ..model import params as P
from ..model.params import FingerSpec, JointSpec, SegmentSpec
from .lib import (BIG, box, counterbored_hole, cyl_x, cyl_y, cyl_z, ellipse_loft, psi_dir, rod,
                  sector_y, union_all)

G = P.JOINT_GAP
RG = P.RADIAL_GAP
TH = P.TENDON_HOLE / 2
GW = 1.30            # groove width


# ----------------------------------------------------------------------------- body shapes
def _w_at(seg: SegmentSpec, x: float) -> float:
    return seg.w0 + (seg.w1 - seg.w0) * max(0.0, min(1.0, x / seg.L))


def _h_at(seg: SegmentSpec, x: float) -> float:
    return seg.h0 + (seg.h1 - seg.h0) * max(0.0, min(1.0, x / seg.L))


def body_mid(seg: SegmentSpec) -> cq.Workplane:
    L = seg.L
    st = [(0.0, seg.w0, seg.h0),
          (0.5 * L, 0.5 * (seg.w0 + seg.w1) * 0.965, 0.5 * (seg.h0 + seg.h1) * 0.955),  # diaphysis waist
          (L, seg.w1, seg.h1)]
    return ellipse_loft(st)


def body_tip(seg: SegmentSpec) -> cq.Workplane:
    """Distal phalanx: tapered pulp with a rounded, slightly flattened tip."""
    L = seg.L
    x0 = 0.62 * L
    st = [(0.0, seg.w0, seg.h0), (0.35 * L, 0.5 * (seg.w0 + seg.w1) * 1.02, 0.5 * (seg.h0 + seg.h1))]
    for phi in (0, 28, 50, 66, 78, 86):
        s = math.cos(math.radians(phi))
        x = x0 + (L - x0) * math.sin(math.radians(phi))
        st.append((x, max(seg.w1 * s, 2.4), max(seg.h1 * s, 1.8)))
    return ellipse_loft(st)


# ----------------------------------------------------------------------------- joint features
def child_joint(body: cq.Workplane, j: JointSpec) -> cq.Workplane:
    wc = sector_y(0.0, -90 + j.d_child, 90 - j.c_child)
    out = body.intersect(wc)
    lat = cyl_y(j.R + RG, j.t / 2, BIG).union(cyl_y(j.R + RG, -BIG, -j.t / 2))
    out = out.cut(lat)
    out = out.union(cyl_y(j.R, -j.t / 2, j.t / 2))
    out = out.cut(cyl_y(P.PIN_HOLE_RUN / 2, -BIG, BIG))
    return out


def parent_joint(body: cq.Workplane, j: JointSpec, xj: float, w_fork: float) -> cq.Workplane:
    wp = sector_y(xj, 90 + j.c_parent, 270 - j.d_parent)
    out = body.intersect(wp)
    out = out.cut(cyl_y(j.R + RG, -(j.t / 2 + G), j.t / 2 + G, x=xj))
    f_in = j.t / 2 + G
    forks = cyl_y(j.R, f_in, w_fork / 2, x=xj).union(cyl_y(j.R, -w_fork / 2, -f_in, x=xj))
    out = out.union(forks)
    out = out.cut(cyl_y(P.PIN_HOLE_PRESS / 2, -BIG, BIG, x=xj))
    return out


def groove(xj: float, y: float, r: float, R: float) -> cq.Workplane:
    """Annular tendon groove (bottom radius r) in a disc of radius R at lateral position y."""
    ring = cyl_y(R + 2.0, y - GW / 2, y + GW / 2, x=xj).cut(cyl_y(r - TH * 0.5, y - GW, y + GW, x=xj))
    return ring


def fork_y(j: JointSpec, w_fork: float) -> float:
    """Mid-plane |y| of a fork plate."""
    f_in = j.t / 2 + G
    return 0.5 * (f_in + w_fork / 2)


# ----------------------------------------------------------------------------- routing records
@dataclass
class Anchor:
    """A tendon anchor: groove point -> straight hole along dir1 -> hole along dir2 to the surface."""
    p0: Tuple[float, float, float]
    run: float
    dir1: Tuple[float, float, float]
    exit_dir: Tuple[float, float, float]
    d: float = 1.6
    cb_d: float = 2.8
    cb_depth: float = 2.0


def anchor_cut(a: Anchor, surface_dist: float) -> cq.Workplane:
    x0, y0, z0 = a.p0
    d1 = cq.Vector(*a.dir1).normalized()
    p1 = cq.Vector(x0, y0, z0) + d1 * a.run
    h1 = rod((x0, y0, z0), (p1.x, p1.y, p1.z), a.d / 2, ext=0.4)
    d2 = cq.Vector(*a.exit_dir).normalized()
    p2 = p1 + d2 * (surface_dist + 4.0)
    h2 = rod((p1.x, p1.y, p1.z), (p2.x, p2.y, p2.z), a.d / 2, ext=0.4)
    cb = rod((p1.x + d2.x * (surface_dist - a.cb_depth), p1.y + d2.y * (surface_dist - a.cb_depth),
              p1.z + d2.z * (surface_dist - a.cb_depth)), (p2.x, p2.y, p2.z), a.cb_d / 2)
    return h1.union(h2).union(cb)


def anchor_at(j: JointSpec, r: float, y: float, psi: float, run: float, up: bool, h_here: float) -> Tuple[cq.Workplane, Tuple]:
    """Groove anchor on a child tongue at joint angle psi (0 = distal/front, 90 = palmar)."""
    dx, dz = psi_dir(psi)
    p0 = (r * dx, y, r * dz)
    a = Anchor(p0, run, (1, 0, 0), (0, 0, 1) if up else (0, 0, -1))
    dist = h_here / 2 - (p0[2] if up else -p0[2])
    return anchor_cut(a, dist), (p0[0] + run, y, (h_here / 2) if up else -(h_here / 2))


# ----------------------------------------------------------------------------- segments
@dataclass
class SegmentBuild:
    name: str
    solid: cq.Workplane
    notes: List[str] = field(default_factory=list)
    anchors_out: List[Tuple] = field(default_factory=list)


def lateral_wire_groove(seg: SegmentSpec, x0: float, x1: float, side: float, z: float = 0.0) -> cq.Workplane:
    """Shallow external groove (2.4 x 1.4) for the fingertip sensor wires (ulnar side)."""
    out = []
    n = 4
    for i in range(n):
        xa = x0 + (x1 - x0) * i / n
        xb = x0 + (x1 - x0) * (i + 1) / n
        ya = side * (_w_at(seg, xa) / 2 - 1.4 + P.WIRE_CHANNEL / 2)
        yb = side * (_w_at(seg, xb) / 2 - 1.4 + P.WIRE_CHANNEL / 2)
        out.append(rod((xa, ya, z), (xb, yb, z), P.WIRE_CHANNEL / 2, ext=0.3))
    return union_all(out)


def finger_segment(f: FingerSpec, k: int) -> SegmentBuild:
    """k = 0 proximal, 1 middle, 2 distal phalanx of a (right-hand canonical) finger."""
    seg = f.segments[k]
    jm, jp, jd = f.joints
    L = seg.L
    r_cp, r_cd = f.dip_coupling
    is_tip = k == 2
    body = body_tip(seg) if is_tip else body_mid(seg)
    prox = [jm, jp, jd][k]
    out = child_joint(body, prox)
    notes = []
    if not is_tip:
        dist = [jp, jd][k]
        out = parent_joint(out, dist, L, seg.w1)

    cuts = []
    if k == 0:
        # MCP tongue: MCP loop anchored (y=-2), PIP loop passes (y=+2, r_pass)
        cuts.append(groove(0, -2.0, jm.r_tendon, jm.R))
        cuts.append(groove(0, +2.0, f.r_pass, jm.R))
        a, _ = anchor_at(jm, jm.r_tendon, -2.0, 25, jm.R + 5.0 - jm.r_tendon * math.cos(math.radians(25)),
                         up=False, h_here=_h_at(seg, jm.R + 5))
        cuts.append(a)
        # PIP loop through the proximal phalanx (flexor palmar, extensor dorsal)
        cuts.append(rod((0.0, 2.0, -f.r_pass), (L, 0.0, -jp.r_tendon), TH, ext=1.0))
        cuts.append(rod((0.0, 2.0, +f.r_pass), (L, 0.0, +jp.r_tendon), TH, ext=1.0))
        # DIP coupling cables anchored on the PIP fork plates (A dorsal on +y, B palmar on -y)
        yf = fork_y(jp, seg.w1)
        for sgn in (+1, -1):
            cuts.append(groove(L, sgn * yf, r_cp, jp.R))
            px = L - r_cp * math.sin(math.radians(30))
            pz = r_cp * math.cos(math.radians(30))
            run = jp.R + 5.0
            a = Anchor((px, sgn * yf, pz), run, (-1, 0, 0), (0, 0, 1))
            cuts.append(anchor_cut(a, _h_at(seg, px - run) / 2 - pz))
        cuts.append(lateral_wire_groove(seg, jm.R + 3, L - jp.R - 3, -1))
        notes.append(f"MCP loop groove r={jm.r_tendon} @y=-2 (anchored), PIP loop pass groove r={f.r_pass} @y=+2")
        notes.append(f"DIP coupling grooves on PIP fork plates r={r_cp} @y=+/-{yf:.2f}")
    elif k == 1:
        cuts.append(groove(0, 0.0, jp.r_tendon, jp.R))
        a, _ = anchor_at(jp, jp.r_tendon, 0.0, 25, jp.R + 5.0 - jp.r_tendon * math.cos(math.radians(25)),
                         up=False, h_here=_h_at(seg, jp.R + 5))
        cuts.append(a)
        yf = fork_y(jp, f.segments[0].w1)
        cuts.append(rod((0.0, +yf, +r_cp), (L, +2.0, +r_cd), TH, ext=1.0))
        cuts.append(rod((0.0, -yf, -r_cp), (L, -2.0, -r_cd), TH, ext=1.0))
        cuts.append(lateral_wire_groove(seg, jp.R + 2, L - jd.R - 2, -1))
    else:
        # DIP tongue: coupling A (y=+2, dorsal wrap, anchor near front), B (y=-2, palmar wrap)
        cuts.append(groove(0, +2.0, r_cd, jd.R))
        cuts.append(groove(0, -2.0, r_cd, jd.R))
        for y, psi in ((+2.0, 5.0), (-2.0, 60.0)):
            dx, dz = psi_dir(psi)
            p0 = (r_cd * dx, y, r_cd * dz)
            run = jd.R + 1.0 - p0[0]
            a = Anchor(p0, run, (1, 0, 0), (0, 0, 1))
            cuts.append(anchor_cut(a, _h_at(seg, p0[0] + run) / 2 - p0[2]))
        cuts.append(lateral_wire_groove(seg, jd.R + 1.0, 0.40 * L, -1, z=-_h_at(seg, 0.3 * L) * 0.22))
    for c in cuts:
        out = out.cut(c)
    if is_tip:
        out = fingertip_features(out, seg)
    return SegmentBuild(seg.name, out, notes)


# ----------------------------------------------------------------------------- fingertip
from ..cad_geometry import NAIL_FLAT, NAIL_T, PAD_T  # noqa: E402  (shared with the vision code)


def _core(seg: SegmentSpec, t: float) -> cq.Workplane:
    """Distal phalanx body offset inward by ~t (elliptic sections shrunk by 2t)."""
    c = SegmentSpec(seg.name, seg.L - t, seg.w0 - 2 * t, seg.w1 - 2 * t, seg.h0 - 2 * t, seg.h1 - 2 * t)
    return body_tip(c)


def _pad_regions(seg: SegmentSpec) -> List[cq.Workplane]:
    """The pulp under the nail line, and around the tip up to the tip's equator (z 0): like a person's pulp,
    which wraps the fingertip's apex up to the nail's free edge (the desk hand presses with the tip pulp)."""
    L = seg.L
    # (the tip's end cap spans z +-0.9: region faces stay clear of it, or the boolean fails)
    return [box(0.30 * L, 1.10 * L, -BIG, BIG, -BIG, -0.12 * seg.h1), box(0.88 * L, 1.10 * L, -BIG, BIG, -BIG, -1.0),
            box(0.95 * L, 1.10 * L, -BIG, BIG, -BIG, 1.0)]


def _nail_region(seg: SegmentSpec) -> cq.Workplane:
    L = seg.L
    return box(0.47 * L, 0.985 * L, -0.38 * seg.w1, 0.38 * seg.w1, 0.15 * seg.h1, BIG)


def _pad_shell(seg: SegmentSpec) -> cq.Workplane:
    b = body_tip(seg)
    parts = [b.intersect(r) for r in _pad_regions(seg)]
    out = parts[0]
    for p in parts[1:]:
        out = out.union(p)
    return out.cut(_core(seg, PAD_T))


def _nail_shell(seg: SegmentSpec) -> cq.Workplane:
    return body_tip(seg).intersect(_nail_region(seg)).cut(_core(seg, NAIL_T))


def skin_board_z(seg: SegmentSpec) -> float:
    """Pad/core interface under the pulp centre (touch sensor board seat)."""
    return -(seg.h1 - 2 * PAD_T) / 2


SKIN_BOARD = (8.4, 4.8, 2.0)     # pocket for the fingertip touch board (2 x MLX90393 in line on 8 x 4.4 x 0.8 mm)


def fingertip_features(out: cq.Workplane, seg: SegmentSpec) -> cq.Workplane:
    L = seg.L
    out = out.cut(_pad_shell(seg)).cut(_nail_shell(seg))
    # touch board pocket in the core, open to the pad (the magnetometers face the magnetic pad), and a
    # 1.5 mm tunnel for its 5 wires toward the wire groove side
    zc = skin_board_z(seg)
    bl, bw, bh = SKIN_BOARD
    xc = 0.62 * L
    out = out.cut(box(xc - bl / 2, xc + bl / 2, -bw / 2, bw / 2, zc - 0.2, zc + bh - 0.2))   # sensors face the pad
    out = out.cut(box(0.30 * L - 0.5, xc, -BIG, -1.0, zc - 1.0, zc + 0.5))
    return out


def fingertip_pad(seg: SegmentSpec) -> cq.Workplane:
    """The fingertip pad: magnetic silicone with a conductive outer skin, cast onto the printed distal phalanx in
    fingertip_mold (a constant-thickness shell over the pulp, outer surface continuous with the finger).  This
    solid is the pad's shape for reference / the mold; it is not printed."""
    return _pad_shell(seg)


def fingertip_mold(seg: SegmentSpec, distal: cq.Workplane) -> cq.Workplane:
    """Open casting mold for the pad: the printed distal phalanx hangs on its DIP pin between two cheeks, pad side
    down, and the silicone is poured into the gap (= the pad) from the open top.  `distal` is the printed
    distal phalanx (with the pad cut away)."""
    L, w0, h0 = seg.L, seg.w0, seg.h0
    top = 1.0                                              # pad region upper edge (at the apex) = mold top
    body = box(0.20 * L, 1.10 * L + 3.0, -w0 / 2 - 4.0, w0 / 2 + 4.0, -h0 / 2 - 4.0, top)
    cheeks = box(-8.0, 0.20 * L + 0.5, -w0 / 2 - 4.0, w0 / 2 + 4.0, -9.0, 9.0)
    mold = body.union(cheeks)
    mold = mold.cut(distal).cut(_pad_shell(seg))           # cavity = the finished fingertip's outer shape
    mold = mold.cut(box(-10.0, 0.20 * L, -w0 / 2 - 0.6, w0 / 2 + 0.6, -BIG, BIG))   # cheeks: two plates beside the joint
    mold = mold.cut(cyl_y(P.PIN_HOLE_PRESS / 2, -BIG, BIG))   # DIP pin locates the phalanx
    return mold


def nail_plate(seg: SegmentSpec) -> cq.Workplane:
    """Nail: constant-thickness shell with a flat seat for the 7 mm ArUco fiducial."""
    n = _nail_shell(seg)
    return n.cut(box(-BIG, BIG, -BIG, BIG, seg.h1 / 2 - NAIL_FLAT, BIG))


# ----------------------------------------------------------------------------- yokes
def mcp_yoke(f: FingerSpec) -> cq.Workplane:
    """Parent of the MCP flexion joint; rotates about the abduction hinge (local z at x=-a)."""
    jm = f.joints[0]
    a = f.abd_offset
    wy = f.yoke_w
    hz = 21.0
    body = box(-(a + 6.0), jm.R + 2, -wy / 2, wy / 2, -hz / 2, hz / 2)
    # round the rear corners for the palm cavity
    body = body.edges("|Z").fillet(2.0)
    y = parent_joint(body, jm, 0.0, wy)
    # tendon slot through the hinge (4 tendons cross the abduction axis at |y|<=2.6)
    y = y.cut(box(-(a + 8.0), -jm.R + 1, -3.2, 3.2, -5.8, 5.8))
    # abduction hinge pin sockets (3 mm dowels pressed through the palm shells), 3.5 deep
    y = y.cut(cyl_z(P.PIN_HOLE_RUN / 2, hz / 2 - 3.5, hz / 2 + 1, x=-a))
    y = y.cut(cyl_z(P.PIN_HOLE_RUN / 2, -hz / 2 - 1, -hz / 2 + 3.5, x=-a))
    if f.abd_actuated:
        side = 1.0 if f.name == "index" else -1.0
        lever = box(-(a + 15.0), -(a + 4.0), side * (wy / 2 - 5.0) - 2.5, side * (wy / 2 - 5.0) + 2.5, 6.8, hz / 2)
        lever = lever.edges("|Z").fillet(1.2)
        y = y.union(lever)
        y = y.cut(cyl_z(0.8, 0, hz, x=-(a + 12.0), y=side * (wy / 2 - 5.0)))   # 1.5 mm pushrod Z-bend
    else:
        # locking hole: a 2 mm pin through palm boss fixes passive yokes at their rest splay
        y = y.cut(cyl_z(1.05, 0, hz, x=-(a + 4.0), y=wy / 2 - 3.0))
    return y


CMC_BOSS_R = 7.0       # round boss about the CMC abduction hinge
CMC_TOP_REAR = 9.0     # proximal end of the hinge boss (local z), clears the wrist fork
CMC_STEP_X = 4.5       # step from the full-height fork section down to the hinge boss


def cmc_yoke() -> cq.Workplane:
    """Thumb CMC gimbal yoke: abduction about local z (tendon sector), flexion fork about y."""
    T = P.THUMB
    j = JointSpec("thumb_cmc", R=T.cmc_R, t=T.cmc_t, lo=T.cmc_flex[0], hi=T.cmc_flex[1],
                  c_parent=30, c_child=30, d_parent=12.5, d_child=12.5, r_tendon=T.cmc_r_pulley)
    a = T.abd_offset
    wy = T.segments[0].w0 + 2.0
    hz = 26.0
    # The hinge axis points back toward the wrist, so the yoke is kept compact around it:
    # a round boss (radius CMC_BOSS_R) about the hinge, and the proximal (+z) end stepped
    # down to CMC_TOP_REAR behind the flexion fork so it clears the wrist fork flange.
    body = box(-a, j.R + 2, -wy / 2, wy / 2, -hz / 2 + 3.0, hz / 2)
    body = body.edges("|Z").fillet(2.0)
    body = body.union(cyl_z(CMC_BOSS_R, -hz / 2 + 3.0, CMC_TOP_REAR, x=-a))
    body = body.cut(box(-a - 10, -a + CMC_STEP_X, -wy, wy, CMC_TOP_REAR, hz))
    y = parent_joint(body, j, 0.0, wy)
    # abduction pulley sector (radius abd_r + 0.8) under the yoke, groove at abd_r_pulley
    sec = cyl_z(T.abd_r_pulley + 0.9, -hz / 2, -hz / 2 + 3.2, x=-a)
    sec = sec.cut(cyl_z(T.abd_r_pulley + 3.0, -hz / 2 + 0.95, -hz / 2 + 2.25, x=-a).cut(
        cyl_z(T.abd_r_pulley - 0.25, -hz / 2, -hz / 2 + 3.2, x=-a)))
    y = y.union(sec)
    y = y.cut(box(-(a + 8.0), -j.R + 1, -3.4, 3.4, -6.8, 6.8))
    y = y.cut(cyl_z(P.PIN_HOLE_RUN / 2, CMC_TOP_REAR - 4.3, CMC_TOP_REAR + 1, x=-a))
    y = y.cut(cyl_z(P.PIN_HOLE_RUN / 2, -hz / 2 - 1, -hz / 2 + 4.3, x=-a))
    # abduction loop anchor (cross hole through the sector rim)
    y = y.cut(cyl_x(0.8, -a - 1, -a + T.abd_r_pulley + 2, y=0.0, z=-hz / 2 + 1.6))
    return y


def cmc_joint_spec() -> JointSpec:
    T = P.THUMB
    return JointSpec("thumb_cmc", R=T.cmc_R, t=T.cmc_t, lo=T.cmc_flex[0], hi=T.cmc_flex[1],
                     c_parent=30, c_child=30, d_parent=12.5, d_child=12.5, r_tendon=T.cmc_r_pulley)


# ----------------------------------------------------------------------------- thumb
def thumb_segment(k: int) -> SegmentBuild:
    T = P.THUMB
    seg = T.segments[k]
    jmcp, jip = T.joints
    jcmc = cmc_joint_spec()
    L = seg.L
    is_tip = k == 2
    body = body_tip(seg) if is_tip else body_mid(seg)
    prox = [jcmc, jmcp, jip][k]
    out = child_joint(body, prox)
    if not is_tip:
        out = parent_joint(out, [jmcp, jip][k], L, seg.w1)
    cuts = []
    if k == 0:
        cuts.append(groove(0, 0.0, jcmc.r_tendon, jcmc.R))
        a, _ = anchor_at(jcmc, jcmc.r_tendon, 0.0, 25, jcmc.R + 5.0 - jcmc.r_tendon * math.cos(math.radians(25)),
                         up=False, h_here=_h_at(seg, jcmc.R + 5))
        cuts.append(a)
        # Bowden sheath stops for the MCP & IP loops on the dorsal-radial flank (sheaths keep CMC decoupled)
        xs = jcmc.R + 6.0
        hz = _h_at(seg, xs) / 2
        for (yy, zz_end, ry) in ((-2.0, -jmcp.r_tendon, -2.0), (-2.0, +jmcp.r_tendon, -2.0),
                                 (+2.0, -P.FINGERS["index"].r_pass, +2.0), (+2.0, +P.FINGERS["index"].r_pass, +2.0)):
            zs = 0.55 * hz if zz_end > 0 else 0.1 * hz
            ys = yy * 2.2
            entry = (xs, ys, hz + 2)
            stop = (xs + 4.0, ys, zs)
            cuts.append(rod(entry, stop, P.SHEATH_OD / 2 + 0.05, ext=0.5))
            cuts.append(rod(stop, (L, ry, zz_end), TH, ext=0.2))
        cuts.append(lateral_wire_groove(seg, jcmc.R + 3, L - jmcp.R - 3, -1))
    elif k == 1:
        r_pass = P.FINGERS["index"].r_pass
        cuts.append(groove(0, -2.0, jmcp.r_tendon, jmcp.R))
        cuts.append(groove(0, +2.0, r_pass, jmcp.R))
        a, _ = anchor_at(jmcp, jmcp.r_tendon, -2.0, 25, jmcp.R + 5.0 - jmcp.r_tendon * math.cos(math.radians(25)),
                         up=False, h_here=_h_at(seg, jmcp.R + 5))
        cuts.append(a)
        cuts.append(rod((0.0, 2.0, -r_pass), (L, 0.0, -jip.r_tendon), TH, ext=1.0))
        cuts.append(rod((0.0, 2.0, +r_pass), (L, 0.0, +jip.r_tendon), TH, ext=1.0))
        cuts.append(lateral_wire_groove(seg, jmcp.R + 3, L - jip.R - 3, -1))
    else:
        cuts.append(groove(0, 0.0, jip.r_tendon, jip.R))
        dx, dz = psi_dir(25)
        p0 = (jip.r_tendon * dx, 0.0, jip.r_tendon * dz)
        run = jip.R + 1.0 - p0[0]
        a = Anchor(p0, run, (1, 0, 0), (0, 0, 1))
        cuts.append(anchor_cut(a, _h_at(seg, p0[0] + run) / 2 - p0[2]))
        cuts.append(lateral_wire_groove(seg, jip.R + 1.0, 0.40 * L, -1, z=-_h_at(seg, 0.3 * L) * 0.22))
    for c in cuts:
        out = out.cut(c)
    if is_tip:
        out = fingertip_features(out, seg)
    return SegmentBuild(seg.name, out)
