"""Run-time self-collision model: every phalanx is a capsule (segment + radius), the palm is a box.

The exact printed geometry is checked offline (analysis/interference.py with mesh booleans).  At run
time the planner needs something fast: capsules are conservative (radius = half the larger of the
segment's width / thickness + margin) and are evaluated in microseconds, so every planned pose and
every trajectory sample can be screened.  Wanted contacts (thumb pad on a finger pad: pinch) can be
allowed explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..model import params as P
from ..model.kinematics import FingerKin, ThumbKin

DIGITS = ("thumb", "index", "middle", "ring", "little")


@dataclass(frozen=True)
class Capsule:
    name: str
    a: np.ndarray
    b: np.ndarray
    r: float


def seg_seg_dist(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Closest distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    c1, c2 = p1 + d1 * s, p2 + d2 * t
    return float(np.linalg.norm(c1 - c2))


def digit_capsules(digit: str, q: Sequence[float], margin: float = 0.5) -> List[Capsule]:
    if digit == "thumb":
        kin, segs = ThumbKin(), P.THUMB.segments
    else:
        kin, segs = FingerKin(P.FINGERS[digit]), P.FINGERS[digit].segments
    F = kin.frames(q)
    out = []
    for k, s in enumerate(segs):
        a, b = F[k + 1][:3, 3], (F[k + 2][:3, 3] if k + 2 < len(F) else F[-1][:3, 3])
        r = 0.5 * min(max(s.w0, s.h0), max(s.w1, s.h1)) + margin
        # shrink the ends by r so neighbouring segments of one digit meet at the joint, not overlap
        d = b - a
        L = float(np.linalg.norm(d))
        u = d / L if L > 1e-9 else d
        out.append(Capsule(f"{digit}_{k}", a + u * min(r * 0.5, L / 2), b - u * min(r * 0.5, L / 2), r))
    return out


def palm_box() -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned palm block in the palm frame (excluding the finger / thumb roots)."""
    return np.array([30.0, -38.0, -16.0]), np.array([72.0, 36.0, 15.0])


def point_box_dist(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - p, p - hi))))


def collisions(q: Dict[str, Sequence[float]], allow_pinch: bool = True, margin: float = 0.5) -> List[Tuple[str, str, float]]:
    """Return (capsule a, capsule b, penetration mm) for all colliding pairs of different digits, and
    capsules entering the palm block.  q maps digit -> joint vector (fingers (abd, mcp, pip), thumb 4)."""
    caps = {d: digit_capsules(d, q[d], margin) for d in DIGITS if d in q}
    out = []
    names = list(caps)
    for i, da in enumerate(names):
        for db in names[i + 1:]:
            for ca in caps[da]:
                for cb in caps[db]:
                    if allow_pinch and ca.name.endswith("_2") and cb.name.endswith("_2") and "thumb" in (da, db):
                        continue                                          # tip-to-tip: wanted pinch contact
                    dist = seg_seg_dist(ca.a, ca.b, cb.a, cb.b)
                    pen = ca.r + cb.r - dist
                    if pen > 0:
                        out.append((ca.name, cb.name, round(pen, 2)))
    lo, hi = palm_box()
    for d, cs in caps.items():
        for c in cs[1:]:                                                  # distal segments vs the palm
            for t in np.linspace(0, 1, 5):
                p = c.a + (c.b - c.a) * t
                pen = c.r - point_box_dist(p, lo, hi)
                if pen > 0 and p[2] < lo[2] + 2:                          # only from the palmar side
                    out.append((c.name, "palm", round(pen, 2)))
                    break
    return out


def thumb_ok(q_thumb: Sequence[float], fingers: Optional[Dict[str, Sequence[float]]] = None) -> bool:
    """Is a thumb pose free of collisions with the (given or straight) long fingers?"""
    if not ThumbKin().feasible(q_thumb):
        return False
    q = {d: (0.0, 0.0, 0.0) for d in ("index", "middle", "ring", "little")}
    if fingers:
        q.update(fingers)
    q["thumb"] = tuple(q_thumb)
    return not any("thumb" in a or "thumb" in b for a, b, _ in collisions(q))


def adjacent_ok(qa: Sequence[float], qb: Sequence[float], a: str, b: str) -> bool:
    """Adjacent long fingers: inside the coupled joint limits and no interpenetration of side-by-side capsules."""
    if not (FingerKin(P.FINGERS[a]).feasible(qa) and FingerKin(P.FINGERS[b]).feasible(qb)):
        return False
    return not collisions({a: qa, b: qb})
