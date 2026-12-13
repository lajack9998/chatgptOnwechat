"""Forward / inverse kinematics of the PhoneHand forearm-wrist-hand (pure numpy + scipy).

Shared by CAD (assembly poses), analysis (reach, interference) and the runtime controller.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from .params import FINGERS, THUMB, WRIST, FingerSpec, ThumbSpec

D2R = np.pi / 180.0
MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])


def rx(a: float) -> np.ndarray:
    c, s = np.cos(a * D2R), np.sin(a * D2R)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def ry(a: float) -> np.ndarray:
    c, s = np.cos(a * D2R), np.sin(a * D2R)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rz(a: float) -> np.ndarray:
    c, s = np.cos(a * D2R), np.sin(a * D2R)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def tr(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def flex(a: float) -> np.ndarray:
    """Flexion = rotation about +y; with our sign convention positive flexion moves tips palmar (-z).

    ry(+a) maps +x to (cos a, 0, -sin a): the tip goes to -z, i.e. palmar.  Exactly what we want.
    """
    return ry(a)


def apply(T: np.ndarray, p: Sequence[float]) -> np.ndarray:
    return (T @ np.array([p[0], p[1], p[2], 1.0]))[:3]


def pad_offset(h_tip: float, L: float) -> Tuple[float, float]:
    """Contact point of the fingertip pulp in the distal-segment frame (x, z)."""
    return 0.62 * L, -(0.5 * h_tip + 1.6)   # 1.6 mm TPU pad + conductive fabric


# --------------------------------------------------------------------------- fingers
class FingerKin:
    """Index/middle/ring/little: q = (abd, mcp, pip); dip = coupling(pip)."""

    def __init__(self, spec: FingerSpec):
        self.s = spec
        self.r_p, self.r_d = spec.dip_coupling
        self.ratio = self.r_p / self.r_d

    @property
    def limits(self) -> Tuple[np.ndarray, np.ndarray]:
        j = self.s.joints
        return (np.array([self.s.abd_lo, j[0].lo, j[1].lo]), np.array([self.s.abd_hi, j[0].hi, j[1].hi]))

    def dip(self, pip: float) -> float:
        return self.ratio * pip

    def base(self) -> np.ndarray:
        """Abduction hinge frame (axis = local z) at rest, in the palm frame."""
        x, y, z = self.s.mcp_pos
        return tr(x, y, z) @ rz(self.s.splay) @ rx(self.s.roll) @ tr(-self.s.abd_offset)

    def frames(self, q: Sequence[float]) -> List[np.ndarray]:
        """[yoke(at flexion axis), proximal, middle, distal, tip] frames in the palm frame."""
        abd, mcp, pip = q
        segs = self.s.segments
        T0 = self.base() @ rz(abd) @ tr(self.s.abd_offset)
        T1 = T0 @ flex(mcp)
        T2 = T1 @ tr(segs[0].L) @ flex(pip)
        T3 = T2 @ tr(segs[1].L) @ flex(self.dip(pip))
        T4 = T3 @ tr(segs[2].L)
        return [T0, T1, T2, T3, T4]

    def pad(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        F = self.frames(q)
        d = self.s.segments[2]
        px, pz = pad_offset(0.5 * (d.h0 + d.h1), d.L)
        p = apply(F[3], (px, 0.0, pz))
        n = F[3][:3, :3] @ np.array([0.0, 0.0, -1.0])
        return p, n


class ThumbKin:
    """Thumb: q = (cmc_abd, cmc_flex, mcp, ip)."""

    def __init__(self, spec: ThumbSpec = THUMB):
        self.s = spec

    @property
    def limits(self) -> Tuple[np.ndarray, np.ndarray]:
        j = self.s.joints
        return (np.array([self.s.cmc_abd[0], self.s.cmc_flex[0], j[0].lo, j[1].lo]),
                np.array([self.s.cmc_abd[1], self.s.cmc_flex[1], j[0].hi, j[1].hi]))

    def base(self) -> np.ndarray:
        x, y, z = self.s.cmc_pos
        r, p, yw = self.s.base_rpy
        return tr(x, y, z) @ rz(yw) @ ry(p) @ rx(r) @ tr(-self.s.abd_offset)

    def frames(self, q: Sequence[float]) -> List[np.ndarray]:
        abd, fl, mcp, ip = q
        segs = self.s.segments
        T0 = self.base() @ rz(abd) @ tr(self.s.abd_offset)
        T1 = T0 @ flex(fl)
        T2 = T1 @ tr(segs[0].L) @ flex(mcp)
        T3 = T2 @ tr(segs[1].L) @ flex(ip)
        T4 = T3 @ tr(segs[2].L)
        return [T0, T1, T2, T3, T4]

    def pad(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        F = self.frames(q)
        d = self.s.segments[2]
        px, pz = pad_offset(0.5 * (d.h0 + d.h1), d.L)
        return apply(F[3], (px, 0.0, pz)), F[3][:3, :3] @ np.array([0.0, 0.0, -1.0])


# --------------------------------------------------------------------------- hand / arm
DIGITS = ("thumb", "index", "middle", "ring", "little")


@dataclass
class HandPose:
    wrist: Tuple[float, float] = (0.0, 0.0)          # (flex, dev)  dev + = ulnar
    thumb: Tuple[float, float, float, float] = (20.0, 0.0, 10.0, 10.0)
    index: Tuple[float, float, float] = (0.0, 10.0, 10.0)
    middle: Tuple[float, float, float] = (0.0, 10.0, 10.0)
    ring: Tuple[float, float, float] = (0.0, 10.0, 10.0)
    little: Tuple[float, float, float] = (0.0, 10.0, 10.0)

    def get(self, digit: str):
        return getattr(self, digit)


class HandKin:
    """A complete arm (forearm frame -> wrist -> palm -> digits), right or left."""

    def __init__(self, side: str = "right", mount: Optional[np.ndarray] = None):
        assert side in ("right", "left")
        self.side = side
        self.mount = np.eye(4) if mount is None else mount  # forearm frame in world
        self.thumb = ThumbKin(THUMB)
        self.fingers: Dict[str, FingerKin] = {k: FingerKin(v) for k, v in FINGERS.items()}

    # canonical (right) -> this side
    def _m(self, T: np.ndarray) -> np.ndarray:
        return T if self.side == "right" else MIRROR @ T @ MIRROR

    def _mp(self, p: np.ndarray) -> np.ndarray:
        return p if self.side == "right" else p * np.array([1.0, -1.0, 1.0])

    def palm_in_forearm(self, flex_a: float, dev: float) -> np.ndarray:
        # deviation axis is fixed in the forearm (cardan ring), flexion axis rides on the ring
        return self._m(rz(-dev) @ flex(flex_a))

    def palm_world(self, pose: HandPose) -> np.ndarray:
        return self.mount @ self.palm_in_forearm(*pose.wrist)

    def digit_kin(self, digit: str):
        return self.thumb if digit == "thumb" else self.fingers[digit]

    def digit_frames(self, digit: str, q: Sequence[float], palm: Optional[np.ndarray] = None) -> List[np.ndarray]:
        P = np.eye(4) if palm is None else palm
        return [P @ self._m(F) for F in self.digit_kin(digit).frames(q)]

    def pad_world(self, pose: HandPose, digit: str, q=None) -> Tuple[np.ndarray, np.ndarray]:
        q = pose.get(digit) if q is None else q
        p, n = self.digit_kin(digit).pad(q)
        P = self.palm_world(pose)
        return apply(P, self._mp(p)), P[:3, :3] @ self._mp(n)


# --------------------------------------------------------------------------- IK
@dataclass
class IKResult:
    q: np.ndarray
    pos_err: float
    normal_angle: float
    ok: bool


def solve_pad_ik(fk, q0: np.ndarray, lo: np.ndarray, hi: np.ndarray, target: np.ndarray,
                 target_normal: Optional[np.ndarray] = None, max_normal_deg: float = 65.0,
                 w_normal: float = 6.0, seeds: Sequence[np.ndarray] = (), tol_mm: float = 0.5,
                 extra=None, extra_tol: float = 0.5) -> IKResult:
    """Bounded least-squares IK for a fingertip pad.

    fk(q) -> (p, n).  The pad normal should oppose the surface normal (pad pressing onto the
    surface); we penalise only the part of the angle beyond max_normal_deg so the solver
    prefers natural, human-like pad orientations without over-constraining a 3-4 DOF chain.
    """
    tn = None if target_normal is None else target_normal / np.linalg.norm(target_normal)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    free = hi - lo > 1e-9
    fixed_val = lo.copy()

    def full(qf):
        q = fixed_val.copy()
        q[free] = qf
        return q

    def resid(qf):
        p, n = fk(full(qf))
        r = list(p - target)
        if tn is not None:
            ang = np.degrees(np.arccos(np.clip(-n @ tn, -1, 1)))
            r.append(w_normal * max(0.0, ang - max_normal_deg) / 10.0)
        if extra is not None:
            r.extend(list(extra(full(qf))))
        return np.array(r)

    best = None
    for s in [q0, *seeds]:
        s = np.clip(np.asarray(s, float)[free], lo[free] + 1e-6, hi[free] - 1e-6)
        sol = least_squares(resid, s, bounds=(lo[free], hi[free]), xtol=1e-9, ftol=1e-9, max_nfev=400)
        qx = full(sol.x)
        p, n = fk(qx)
        err = float(np.linalg.norm(p - target))
        ang = 0.0 if tn is None else float(np.degrees(np.arccos(np.clip(-n @ tn, -1, 1))))
        pen = 0.0 if extra is None else float(np.max(np.abs(extra(qx)), initial=0.0))
        cand = IKResult(qx, err, ang, err <= tol_mm and (tn is None or ang <= max_normal_deg + 0.5) and pen <= extra_tol)
        key = (not cand.ok, cand.pos_err + 0.01 * cand.normal_angle)
        if best is None or key < (not best.ok, best.pos_err + 0.01 * best.normal_angle):
            best = cand
        if cand.ok:
            break
    return best
