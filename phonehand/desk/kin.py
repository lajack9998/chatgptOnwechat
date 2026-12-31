"""Forward / inverse kinematics of one desk arm (5 DOF: yaw, 3 x pitch, roll).  Frames as in desk.params.

A 5-DOF arm with one yaw and three parallel pitch axes keeps its tool axis in the vertical plane through the J1
axis.  The inverse solver therefore puts the tool point exactly where asked and turns the tool axis as close as
it can to the asked direction inside that plane; it reports the angle it could not reach (`tilt_err`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from . import params as D


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def roty(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[0, 0], T[0, 2], T[2, 0], T[2, 2] = c, s, -s, c
    return T


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[1, 1], T[1, 2], T[2, 1], T[2, 2] = c, -s, s, c
    return T


def tr(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def base_T(which: str) -> np.ndarray:
    """Arm base frame in the desk frame: holder at the left facing +x, operator at the right facing -x."""
    if which == "holder":
        x, y = D.DESK.holder_base
        return tr(x, y, 0.0)
    x, y = D.DESK.operator_base
    return tr(x, y, D.DESK.operator_riser) @ rotz(math.pi)


def fk(q: Sequence[float], arm: D.ArmSpec = D.ARM) -> List[np.ndarray]:
    """Frames in the arm base frame: [turntable (J1), upper arm (at J2), forearm (J3), wrist (J4), flange (J5)].

    Each link frame has its origin on its proximal joint axis, x along the link, y along the joint axis."""
    q1, q2, q3, q4, q5 = q
    T1 = rotz(q1)
    T2 = T1 @ tr(0, 0, arm.H2) @ roty(-q2)
    T3 = T2 @ tr(arm.L2) @ roty(-q3)
    T4 = T3 @ tr(arm.L3) @ roty(-q4)
    T5 = T4 @ tr(arm.L4) @ rotx(q5)
    return [T1, T2, T3, T4, T5]


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    tilt_err: float          # deg between the asked tool direction and the one reached
    why: str = ""
    limit_hit: Optional[int] = None


def within_limits(q, arm: D.ArmSpec = D.ARM) -> Optional[int]:
    for i, (lo, hi) in enumerate(arm.lim):
        if not (math.radians(lo) - 1e-9 <= q[i] <= math.radians(hi) + 1e-9):
            return i
    return None


def ik(p_tool: Sequence[float], d_tool: Sequence[float], tool_off: Sequence[float], up_hint: Optional[Sequence[float]] = None,
       arm: D.ArmSpec = D.ARM, elbow_up: Optional[bool] = None) -> IKResult:
    """Joint angles that put the tool point (tool_off in the flange frame, on or off the roll axis) at p_tool
    with the flange x axis as close to d_tool as the arm plane allows.

    up_hint: wanted direction of the flange z axis (sets the roll q5); None keeps q5 = 0.
    All vectors are in the arm base frame.  The yaw q1 must put the wrist point in the arm's own vertical plane;
    an off-axis tool point makes that a 1-D equation in q1, solved by a scan + bisection.  Every root, with the
    wrist in front of the J1 axis or reaching back over it, is tried; the one inside the joint limits with the
    smallest tilt error wins (elbow up before elbow down when elbow_up is None).
    """
    p = np.asarray(p_tool, float)
    d = np.asarray(d_tool, float)
    d = d / np.linalg.norm(d)
    off = np.asarray(tool_off, float)
    up = None if up_hint is None else np.asarray(up_hint, float)

    def wrist(q1):
        u = np.array([math.cos(q1), math.sin(q1), 0.0])
        a, dz = float(d @ u), float(d[2])
        n = math.hypot(a, dz)
        if n < 1e-9:
            return None
        dd = (a * u + dz * np.array([0, 0, 1.0])) / n
        q5 = _roll_for(dd, q1, up) if up is not None else 0.0
        w = p - _flange_R(dd, q5, q1) @ off - dd * arm.L4
        return dd, q5, w

    px, py = float(p[0]), float(p[1])
    dx, dy, dz_ = (float(v) for v in d)
    oy, oz = float(off[1]), float(off[2])
    hint = None if up is None else tuple(float(v) for v in up)

    def g(q1):                                       # wrist sideways of the arm plane (mm), in plain numbers: it
        c, s = math.cos(q1), math.sin(q1)            # runs thousands of times.  Only the tool offset's y component
        a = dx * c + dy * s                          # (after the roll) stands out of the arm plane
        n = math.hypot(a, dz_)
        if n < 1e-9:
            return float("nan")
        q5 = 0.0
        if hint is not None:
            x, y, z = a * c / n, a * s / n, dz_ / n
            ux, uy, uz = hint
            q5 = math.atan2(-(uy * c - ux * s), ux * -z * c + uy * -z * s + uz * (x * c + y * s))
        return -px * s + py * c - (oy * math.cos(q5) - oz * math.sin(q5))

    roots = []
    N = 90
    xs = [-math.pi + 2 * math.pi * i / N for i in range(N + 1)]
    gs = [g(x) for x in xs]
    for i in range(N):
        g0, g1 = gs[i], gs[i + 1]
        if not (math.isfinite(g0) and math.isfinite(g1)) or g0 * g1 > 0:
            continue
        lo, hi, glo = xs[i], xs[i + 1], g0
        for _ in range(42):
            m = 0.5 * (lo + hi)
            gm = g(m)
            if glo * gm <= 0:
                hi = m
            else:
                lo, glo = m, gm
        roots.append(0.5 * (lo + hi))
    best = None
    for q1 in roots:
        for up_ in ((elbow_up,) if elbow_up is not None else (True, False)):
            res = _solve_plane(q1, *wrist(q1), d, arm, up_)
            # equal tilt: face the target (small yaw, no reaching back over J1), then elbow up, then the least travel
            key = (not res.ok, res.why.startswith("out of reach"), round(res.tilt_err, 3), round(abs(res.q[0]), 1),
                   not up_, float(np.abs(res.q[1:4]).sum()))
            if best is None or key < best[0]:
                best = (key, res)
    if best is None:
        return IKResult(np.zeros(5), False, 90.0, "no yaw puts the wrist in the arm plane")
    return best[1]


def _solve_plane(q1, dd, q5, w, d, arm, elbow_up) -> IKResult:
    u = np.array([math.cos(q1), math.sin(q1), 0.0])
    r = float(w[:2] @ u[:2])                        # negative when reaching back over J1
    h = w[2] - arm.H2
    c = (r * r + h * h - arm.L2 ** 2 - arm.L3 ** 2) / (2 * arm.L2 * arm.L3)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(d @ dd)))))
    if abs(c) > 1:
        return IKResult(np.array([q1, 0, 0, 0, q5]), False, tilt, f"out of reach ({math.hypot(r, h):.0f} mm from J2)")
    q3 = -math.acos(c) if elbow_up else math.acos(c)
    q2 = math.atan2(h, r) - math.atan2(arm.L3 * math.sin(q3), arm.L2 + arm.L3 * math.cos(q3))
    phi = math.atan2(float(dd[2]), float(dd @ u))
    q4 = _wrap(phi - q2 - q3)
    qq = np.array([_wrap(q1), (q2 + math.pi / 2) % (2 * math.pi) - math.pi / 2, q3, q4, _wrap(q5)])   # J2 runs past 180
    lim = within_limits(qq, arm)
    return IKResult(qq, lim is None, tilt, "" if lim is None else f"J{lim + 1} limit ({math.degrees(qq[lim]):.0f} deg)", lim)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _flange_R(dd, q5, q1):
    """Flange rotation for tool axis dd (in the arm plane of yaw q1) and roll q5 (same convention as fk)."""
    x = dd / np.linalg.norm(dd)
    u = np.array([math.cos(q1), math.sin(q1), 0.0])
    y0 = np.cross(np.array([0, 0, 1.0]), u)            # pitch axis direction (arm plane normal)
    z0 = np.cross(x, y0)
    R0 = np.column_stack([x, y0, z0])
    return R0 @ rotx(q5)[:3, :3]


def _roll_for(dd, q1, up):
    R0 = _flange_R(dd, 0.0, q1)
    v = R0.T @ up
    return math.atan2(-v[1], v[2])


def flange_R_from_q(q, arm: D.ArmSpec = D.ARM):
    return fk(q, arm)[-1][:3, :3]


def gravity_torques(q, payload_g: float, payload_com: Sequence[float], which: str, arm: D.ArmSpec = D.ARM) -> np.ndarray:
    """Static gravity torque (N.m) about J2, J3, J4 for pose q (arm frame), payload at payload_com (flange frame)."""
    M = D.MASS
    F = fk(q, arm)
    g = 9.81e-3                                     # N per gram
    # (mass g, point in the arm frame)
    pts = [
        (M["upper_arm"] + M["lids"] + M["caps"], (F[1] @ np.array([arm.L2 * 0.5, 0, 0, 1]))[:3]),
        (M["servo"], (F[1] @ np.array([arm.L2 - D.SHAFT_OFF, 0, 0, 1]))[:3]),            # J3 servo
        (M["forearm"] + M["lids"] + M["caps"], (F[2] @ np.array([arm.L3 * 0.5, 0, 0, 1]))[:3]),
        (M["servo"], (F[2] @ np.array([arm.L3 - D.SHAFT_OFF, 0, 0, 1]))[:3]),            # J4 servo
        (M["wrist"] + M["lids"] + M["caps"], (F[3] @ np.array([arm.L4 * 0.55, 0, -8, 1]))[:3]),
        (M["servo"], (F[3] @ np.array([arm.L4 - 20.0, 0, -D.SHAFT_OFF, 1]))[:3]),        # J5 servo
        (payload_g, (F[4] @ np.array([*payload_com, 1.0]))[:3]),
    ]
    out = []
    for j in (1, 2, 3):                              # J2, J3, J4
        o = F[j][:3, 3]
        axis = F[j][:3, 1]
        t = 0.0
        for m, c in pts[2 * (j - 1):]:                # the masses beyond joint j
            f = np.array([0, 0, -m * g])
            t += float(np.cross((c - o) / 1000.0, f) @ axis)
        out.append(t)
    return np.array(out)
