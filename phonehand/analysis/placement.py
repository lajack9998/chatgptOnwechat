"""Right (operating) shoulder placement search.

The operating hand should tap like a person's: index finger curved, pad meeting the glass at <= 45 deg
from the normal, wrist and shoulder away from their limits.  The search varies the shoulder pivot
position, its base yaw/pitch and the fixed roll wedge, and scores each candidate on a grid of screen
points with the clearance-aware pad IK (palm / fist kept off the glass).  Cross-entropy method.

    python -m phonehand.analysis.placement          # prints the best RIGHT_STAND
"""
from __future__ import annotations

import sys
from typing import Sequence, Tuple

import numpy as np

from ..model import scene as SC
from ..model.kinematics import solve_pad_ik
from ..motion.planner import PRESS

GOOD_NORMAL = 45.0
U = (-25.0, 0.0, 25.0)
V = (-60.0, -30.0, 0.0, 30.0, 60.0)
SEEDS = [np.array(s, float) for s in [(0, 0, 10, 0, 0, 40, 45), (10, 10, 20, 0, 5, 50, 60), (-10, -10, 0, 0, 0, 30, 40)]]


def score(cfg: Sequence[float], sc0=None, pts=None) -> Tuple[float, int, int]:
    sc = sc0 or SC.build_scene()
    import copy
    s2 = copy.copy(sc)
    s2.right_cfg = tuple(cfg)
    hx, hy, hz, yaw, pitch, roll = cfg
    s2.right_mount = SC.right_forearm(np.array([hx, hy, hz]), yaw, pitch, roll)
    lo, hi = SC.right_index_limits()
    n45 = n60 = 0
    posture = 0.0
    prev = None
    for u, v in (pts or [(u, v) for v in V for u in U]):
        tgt = s2.screen_point(u, v, PRESS)
        seeds = ([prev] if prev is not None else []) + SEEDS
        r = solve_pad_ik(lambda q: SC.right_index_fk(s2, q), seeds[0], lo, hi, tgt, s2.screen_normal(),
                         max_normal_deg=GOOD_NORMAL, seeds=seeds[1:], tol_mm=0.3,
                         extra=lambda q: SC.right_clearance(s2, q))
        if r.ok:
            n45 += 1
            prev = r.q
            # comfort: away from the joint limits (normalised distance to the nearer limit)
            m = np.minimum(r.q - lo, hi - r.q) / (hi - lo)
            posture += float(np.mean(np.clip(m, 0, 0.25)))
        elif r.pos_err <= 0.3 and r.normal_angle <= 60.5:
            n60 += 1
    return n45 + 0.4 * n60 + posture, n45, n60


def score_full(cfg: Sequence[float], sc0=None, nu: int = 5, nv: int = 7) -> Tuple[float, int, int]:
    """Whole-screen coverage (edges included) with the motor-map flood fill: cells at a human pad angle
    (<= 45 deg) count 1, cells needing up to 60 deg count 0.5, plus a joint-limit margin bonus."""
    from ..motion import motor_map as MM
    sc = sc0 or SC.build_scene()
    import copy
    s2 = copy.copy(sc)
    s2.right_cfg = tuple(cfg)
    s2.right_mount = SC.right_forearm(np.array(cfg[:3]), *cfg[3:])
    m = MM.build(s2, nu, nv, PRESS)
    n45, nok, _ = m.coverage
    lo, hi = SC.right_index_limits()
    ok = np.isfinite(m.angle)
    marg = np.minimum(m.Q[ok] - lo, hi - m.Q[ok]) / (hi - lo) if nok else np.zeros((0, 7))
    return n45 + 0.5 * (nok - n45) + float(np.sum(np.mean(np.clip(marg, 0, 0.25), axis=1))), n45, nok


FULL = False


def _score0(c) -> float:
    return score_full(c)[0] if FULL else score(c)[0]


def search(iters: int = 5, pop: int = 36, seed: int = 0):
    rng = np.random.default_rng(seed)
    sc = SC.build_scene()
    mu = np.array(SC.RIGHT_STAND, float)
    mu[5] = SC.RIGHT_STAND[5]
    sd = np.array([40.0, 40.0, 30.0, 20.0, 12.0, 15.0])
    lo_b = np.array([-420.0, 40.0, 120.0, -90.0, -35.0, -40.0])
    hi_b = np.array([-150.0, 360.0, 330.0, 60.0, 35.0, 40.0])
    best = (_score0(mu), mu.copy())
    print("start", np.round(mu, 1), round(best[0], 2), flush=True)
    for it in range(iters):
        cand = np.clip(mu + rng.normal(size=(pop, 6)) * sd, lo_b, hi_b)
        from multiprocessing import Pool
        with Pool(initializer=_init, initargs=(FULL,)) as pool:
            scores = pool.map(_score0, list(cand))
        res = []
        for s, c in zip(scores, cand):
            res.append((s, c))
            if s > best[0]:
                best = (s, c.copy())
        res.sort(key=lambda t: -t[0])
        elite = np.array([c for _, c in res[:max(4, pop // 6)]])
        mu, sd = elite.mean(0), np.maximum(elite.std(0), [4.0, 4.0, 4.0, 2.0, 1.5, 2.0])
        print(f"iter {it}: best {best[0]:.2f} {np.round(best[1], 1)}  elite mean {np.round(mu, 1)}", flush=True)
    return best


def _init(full):
    global FULL
    FULL = full


if __name__ == "__main__":
    FULL = "--full" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    b = search(int(args[0]) if args else 5, pop=24 if FULL else 36)
    s, n45, nok = (score_full if FULL else score)(b[1])
    print("BEST", [round(float(x), 1) for x in b[1]], "score", round(s, 2), "ok45", n45, "ok", nok)
