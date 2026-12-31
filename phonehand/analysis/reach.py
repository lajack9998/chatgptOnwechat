"""Screen reach of the operating digits (left thumb, right index) and right-stand placement search."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ..model import scene as S
from ..model.kinematics import HandKin, HandPose, apply, solve_pad_ik
from ..model.params import FINGERS, PHONE, THUMB, WRIST

MAX_NORMAL = 60.0     # pad normal within 60 deg of pressing straight onto the glass
# holding-wrist re-orientation (flexion, deviation) in deg, within the documented limits: |flex| <= 15, |dev| <= 10
LEFT_ASSIST = [(10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0), (10.0, 10.0), (-10.0, -10.0),
               (10.0, -10.0), (-10.0, 10.0), (15.0, 0.0), (-15.0, 0.0), (15.0, 10.0), (-15.0, -10.0),
               (15.0, -10.0), (-15.0, 10.0)]


def screen_grid(nu: int = 7, nv: int = 14, margin: float = 3.0):
    sw, sh = PHONE.screen
    us = np.linspace(-sw / 2 + margin, sw / 2 - margin, nu)
    vs = np.linspace(-sh / 2 + margin, sh / 2 - margin, nv)
    return us, vs


DIGITS = ("left_thumb", "right_index")
CHUNKS = 5                            # the grid's rows are worked off in this many independent bands per digit


def coverage_maps(sc=None, nu: int = 7, nv: int = 14) -> Dict[str, dict]:
    """IK-verified coverage of the screen for the left thumb and the right index finger."""
    return merge_bands([coverage_band(d, k, sc, nu, nv) for d in DIGITS for k in range(CHUNKS)], nu, nv)


def merge_bands(bands: Sequence[dict], nu: int = 7, nv: int = 14) -> Dict[str, dict]:
    us, vs = screen_grid(nu, nv)
    out: Dict[str, dict] = {}
    for d in DIGITS:
        grid = np.zeros((nv, nu), bool)
        sols, assists = {}, {}
        for b in bands:
            if b["digit"] == d:
                for i, row in b["rows"].items():
                    grid[i] = row
                sols.update(b["solutions"])
                assists.update(b["left_wrist_assist"])
        out[d] = {"coverage": float(grid.mean()), "direct_coverage": float(grid.mean()) - len(assists) / grid.size,
                  "grid": grid.tolist(), "u": us.tolist(), "v": vs.tolist(), "solutions": sols, "left_wrist_assist": assists}
    union = np.array(out["left_thumb"]["grid"]) | np.array(out["right_index"]["grid"])
    out["union_coverage"] = float(union.mean())
    return out


def coverage_band(digit: str, band: int, sc=None, nu: int = 7, nv: int = 14) -> dict:
    """One band of grid rows for one digit (each band starts from the standard seeds)."""
    sc = sc or S.build_scene()
    us, vs = screen_grid(nu, nv)
    sn = sc.screen_normal()
    tlo, thi = HandKin("left").thumb.limits
    rlo, rhi = S.right_index_limits()
    jobs = {
        "left_thumb": (lambda q: S.left_thumb_fk(sc, q), tlo, thi, (lambda q: S.left_thumb_clearance(sc, q)),
                       [np.array(s, float) for s in [(25, 15, 20, 20), (40, 30, 30, 40), (5, 0, 5, 0), (50, 40, 50, 70), (15, -10, 10, -10), (30, 20, 40, 60)]]),
        "right_index": (lambda q: S.right_index_fk(sc, q), rlo, rhi, (lambda q: S.right_clearance(sc, q)),
                        [np.array(s, float) for s in [(0, 0, 0, 0, 0, 30, 30), (10, 10, 20, 0, 0, 40, 60), (-10, -10, -20, 0, 0, 20, 20),
                                                       (0, 10, 0, 15, 0, 30, 40), (0, -10, 0, -15, 0, 30, 40), (20, -15, 30, 10, 5, 50, 70),
                                                       (-20, 15, -30, -10, -5, 10, 10)]]),
    }
    for name, (fk, lo, hi, extra, seeds) in [(digit, jobs[digit])]:
        rows = {}
        sols = {}
        assists = {}
        prev = None
        for i in np.array_split(np.arange(nv), CHUNKS)[band].tolist():
            v = vs[i]
            rows[i] = [False] * nu
            for j, u in enumerate(us):
                tgt = sc.screen_point(u, v)
                sd = ([prev] if prev is not None else []) + seeds
                r = solve_pad_ik(fk, sd[0], lo, hi, tgt, sn, max_normal_deg=MAX_NORMAL, seeds=sd[1:], tol_mm=0.5,
                                 extra=extra)
                if not r.ok:   # deterministic random restarts before declaring a cell unreachable
                    rng = np.random.default_rng(1000 * i + j)
                    rs = [lo + rng.random(len(lo)) * (hi - lo) for _ in range(24)]
                    r2 = solve_pad_ik(fk, rs[0], lo, hi, tgt, sn, max_normal_deg=MAX_NORMAL, seeds=rs[1:], tol_mm=0.5,
                                      extra=extra)
                    if r2.ok:
                        r = r2
                if not r.ok and name == "right_index":
                    # bimanual cooperation: the holding wrist tilts the phone a little (human-like)
                    for off in LEFT_ASSIST:
                        sc2 = sc.with_left_offset(off)
                        r3 = solve_pad_ik(lambda q: S.right_index_fk(sc2, q), sd[0], lo, hi, sc2.screen_point(u, v),
                                          sc2.screen_normal(), max_normal_deg=MAX_NORMAL, seeds=sd[1:], tol_mm=0.5,
                                          extra=lambda q: S.right_clearance(sc2, q))
                        if r3.ok:
                            r = r3
                            assists[(round(float(u), 2), round(float(v), 2))] = off
                            break
                rows[i][j] = bool(r.ok)
                if r.ok:
                    prev = r.q
                    sols[(round(float(u), 2), round(float(v), 2))] = [round(float(x), 2) for x in r.q]
        return {"digit": name, "rows": rows, "solutions": {f"{k[0]},{k[1]}": v for k, v in sols.items()},
                "left_wrist_assist": {f"{k[0]},{k[1]}": list(v) for k, v in assists.items()}}
    raise ValueError(digit)


if __name__ == "__main__":
    if True:
        cm = coverage_maps()
        for k in ("left_thumb", "right_index"):
            print(k, round(cm[k]["coverage"], 3))
            for row in cm[k]["grid"][::-1]:
                print("  " + "".join("#" if c else "." for c in row))
        print("union", cm["union_coverage"])
