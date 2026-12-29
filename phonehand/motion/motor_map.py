"""Motor map of the operating hand: a solved joint posture for every cell of a grid over the screen.

People do not solve inverse kinematics from scratch for every tap: they reuse a learned, smooth map of
"where my arm is when my fingertip is there".  The map is built once per workcell (flood fill from a
solved cell, every new cell seeded with its solved neighbours, so neighbouring cells share one posture
family) and then seeds every IK solve of the planner, which keeps postures continuous across the screen.

Cells prefer a human pad angle (<= 45 deg from the screen normal) and fall back to <= 60 deg.

Presentation: where the operating finger cannot reach a cell comfortably with the phone where it is, the
holding hand brings that part of the screen toward it (a person tilts the phone toward the tapping finger
for the far corner).  Such cells store the holding arm's offset (shoulder yaw, pitch, wrist flex, dev, deg)
with which the posture was solved; the hands ask the holding arm for it before the tap.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model import params as P
from ..model import scene as SC
from ..model.kinematics import solve_pad_ik

GOOD_NORMAL = 45.0
MAX_NORMAL = 60.0
BASE_SEEDS = [np.array(s, float) for s in [
    (0, 0, 10, 0, 0, 40, 45), (10, 10, 20, 0, 5, 50, 60), (-10, -10, 0, 0, 0, 30, 40),
    (-20, 10, 20, 10, 0, 20, 20), (-25, 0, -30, 20, 10, 50, 0), (0, 10, 0, 15, 0, 30, 40)]]


@dataclass
class MotorMap:
    us: np.ndarray
    vs: np.ndarray
    n: float
    Q: np.ndarray            # (nu, nv, 7), nan where unsolved
    angle: np.ndarray        # (nu, nv) pad normal angle, nan where unsolved
    present: Optional[np.ndarray] = None   # (nu, nv, 4) holding-arm offset the posture needs (0 = none)

    def presentation(self, u: float, v: float) -> np.ndarray:
        """Holding-arm offset for a target: that of the nearest solved cell (zero if it needs none)."""
        if self.present is None:
            return np.zeros(4)
        ii, jj = np.nonzero(np.isfinite(self.angle))
        if len(ii) == 0:
            return np.zeros(4)
        d = (self.us[ii] - u) ** 2 + (self.vs[jj] - v) ** 2
        o = int(np.argmin(d))
        return self.present[ii[o], jj[o]].copy()

    @property
    def coverage(self) -> Tuple[int, int, int]:
        ok = np.isfinite(self.angle)
        return int(np.sum(ok & (self.angle <= GOOD_NORMAL + 0.5))), int(np.sum(ok)), int(ok.size)

    def nearest(self, u: float, v: float, k: int = 3) -> List[np.ndarray]:
        """Solved postures of the k cells nearest to (u, v), nearest first."""
        ii, jj = np.nonzero(np.isfinite(self.angle))
        if len(ii) == 0:
            return []
        d = (self.us[ii] - u) ** 2 + (self.vs[jj] - v) ** 2
        order = np.argsort(d)[:k]
        return [self.Q[ii[o], jj[o]].copy() for o in order]


def build(sc: SC.Scene, nu: int = 7, nv: int = 13, n: float = -0.6, margin: Tuple[float, float] = (4.0, 5.0),
          seeds: Sequence[np.ndarray] = BASE_SEEDS, rounds: int = 3, present: bool = False) -> MotorMap:
    lo, hi = SC.right_index_limits()
    sw, sh = P.PHONE.screen
    us = np.linspace(-sw / 2 + margin[0], sw / 2 - margin[0], nu)
    vs = np.linspace(-sh / 2 + margin[1], sh / 2 - margin[1], nv)

    def solve(i, j, sd, maxn):
        return solve_pad_ik(lambda q: SC.right_index_fk(sc, q), sd[0], lo, hi, sc.screen_point(us[i], vs[j], n),
                            sc.screen_normal(), max_normal_deg=maxn, seeds=sd[1:], tol_mm=0.3,
                            extra=lambda q: SC.right_clearance(sc, q))

    M: Dict[Tuple[int, int], object] = {}

    def neighbours(a, b, diag=False):
        st = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diag else [])
        return [M[(a + x, b + y)].q for x, y in st if (a + x, b + y) in M and M[(a + x, b + y)].ok]

    Q = deque()
    # start from the cell nearest the screen centre that solves from the generic seeds
    cells = sorted(((i, j) for i in range(nu) for j in range(nv)), key=lambda c: (us[c[0]] ** 2 + vs[c[1]] ** 2))
    for c in cells:
        r = solve(*c, list(seeds), GOOD_NORMAL)
        if r.ok:
            M[c] = r
            Q.append(c)
            break
    for maxn in (GOOD_NORMAL, MAX_NORMAL):
        for _ in range(rounds):
            grew = False
            while Q:
                i, j = Q.popleft()
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = i + di, j + dj
                    if not (0 <= a < nu and 0 <= b < nv) or ((a, b) in M and M[(a, b)].ok):
                        continue
                    r = solve(a, b, neighbours(a, b, maxn > GOOD_NORMAL) + list(seeds), maxn)
                    if (a, b) not in M or r.ok:
                        M[(a, b)] = r
                    if r.ok:
                        Q.append((a, b))
                        grew = True
            Q = deque(k for k, r in M.items() if r.ok)
            if not grew:
                break
    Qa = np.full((nu, nv, 7), np.nan)
    A = np.full((nu, nv), np.nan)
    Pr = np.zeros((nu, nv, 4))
    for (i, j), r in M.items():
        if r.ok:
            Qa[i, j], A[i, j] = r.q, r.normal_angle
    if present:
        _present_cells(sc, us, vs, n, Qa, A, Pr, seeds)
    return MotorMap(us, vs, n, Qa, A, Pr)


# holding-arm offsets tried for cells out of comfortable reach, smallest first (deg: yaw, pitch, flex, dev).
# Wrist only, as a person tilts the phone toward the finger with the wrist: a shoulder offset swings the phone
# on a ~0.4 m lever (3 deg ~ 20 mm), out of the eyes' view of the bumper tags.
PRESENT_CANDIDATES = sorted(
    {(0.0, 0.0, f, d) for f in (-15.0, -8.0, 0.0, 8.0, 15.0) for d in (-10.0, -5.0, 0.0, 5.0, 10.0)}
    - {(0.0, 0.0, 0.0, 0.0)},
    key=lambda c: abs(c[2]) + abs(c[3]))


def _present_cells(sc, us, vs, n, Qa, A, Pr, seeds, max_tries: int = 40) -> None:
    lo, hi = SC.right_index_limits()
    todo = [(i, j) for i in range(len(us)) for j in range(len(vs)) if not np.isfinite(A[i, j])]
    for (i, j) in todo:
        nb = [Qa[a, b] for a in range(max(0, i - 1), min(len(us), i + 2))
              for b in range(max(0, j - 1), min(len(vs), j + 2)) if np.isfinite(A[a, b])]
        for c in PRESENT_CANDIDATES[:max_tries]:
            s2 = sc.with_left_pose((c[0], c[1]), (c[2], c[3]))
            r = solve_pad_ik(lambda q: SC.right_index_fk(s2, q), (nb + list(seeds))[0], lo, hi,
                             s2.screen_point(us[i], vs[j], n), s2.screen_normal(), max_normal_deg=GOOD_NORMAL,
                             seeds=(nb + list(seeds))[1:], tol_mm=0.3, extra=lambda q: SC.right_clearance(s2, q))
            if r.ok:
                Qa[i, j], A[i, j], Pr[i, j] = r.q, r.normal_angle, c
                break


_CACHE: Dict[tuple, MotorMap] = {}


def _disk_path(key: tuple) -> str:
    import hashlib
    import os
    h = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"motor_map_{h}.npz")


def _inputs_digest() -> str:
    """Digest of everything the map is computed from besides the key's numbers: the kinematics, scene, params,
    the left hand's clearance points (model/charger.left_hand_points) and this module's source, and the pad
    surface the contact is taken on (model/pad_surface.npz) - so a model change can never reuse a stale map
    from out/cache (once a contact-point change did)."""
    import hashlib
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha1()
    for rel in ("model/kinematics.py", "model/scene.py", "model/params.py", "model/pad_surface.npz",
                "model/charger.py", "motion/motor_map.py", "cad_geometry.py"):
        with open(os.path.join(root, rel), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def for_scene(sc: SC.Scene) -> MotorMap:
    """Cached per right-arm placement and phone layout (in memory and on disk under out/cache; the map is in
    the phone frame, so small changes of the phone's measured pose do not invalidate it as seeds)."""
    key = ("v10-pad-contact", _inputs_digest(), tuple(np.round(np.asarray(sc.right_cfg, float), 1)), tuple(np.round(SC.nominal_phone_key(), 1)),
           tuple(np.round(np.r_[[x for v in SC.FIST_POSE.values() for x in v]], 1)))
    if key not in _CACHE:
        p = _disk_path(key)
        try:
            z = np.load(p)
            _CACHE[key] = MotorMap(z["us"], z["vs"], float(z["n"]), z["Q"], z["angle"], z["present"])
        except (OSError, KeyError, ValueError):
            base = SC.build_scene()
            import copy
            s0 = copy.copy(base)
            s0.right_cfg, s0.right_mount = sc.right_cfg, sc.right_mount
            m = build(s0, present=True)
            np.savez(p, us=m.us, vs=m.vs, n=m.n, Q=m.Q, angle=m.angle, present=m.present)
            _CACHE[key] = m
    return _CACHE[key]
