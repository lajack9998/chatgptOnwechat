"""Mesh interference across the range of motion (exact booleans with manifold3d).

Every printed hand part is placed with the kinematic model at sampled joint configurations
(all combinations of lower limit / mid / upper limit) and every pair of parts that is not
rigidly fastened together is intersected.  A pair "collides" when the intersection volume
exceeds VOL_TOL (meshing noise of curved faces is well below it).

Run:  python -m phonehand.analysis.interference
"""
from __future__ import annotations

import itertools
import os
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import manifold3d as mf
import numpy as np
import trimesh

from ..model import params as P
from ..model.kinematics import FingerKin, ThumbKin

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
VOL_TOL = 1.0          # mm^3

# parts glued / screwed together (never checked against each other)
_PALM_RIGID = ("palm_dorsal", "palm_palmar", "wrist_lug_radial", "wrist_lug_ulnar", "sheath_stop_bar")
RIGID = {frozenset((a, b)) for i, a in enumerate(_PALM_RIGID) for b in _PALM_RIGID[i + 1:]}
for d in ("index", "middle", "ring", "little", "thumb"):
    RIGID |= {frozenset((f"{d}_distal", f"{d}_pad")), frozenset((f"{d}_distal", f"{d}_nail")),
              frozenset((f"{d}_pad", f"{d}_nail"))}
RIGID.add(frozenset(("thumb_metacarpal", "thenar_cover")))


@lru_cache(maxsize=None)
def _mesh(name: str, side: str = "right") -> trimesh.Trimesh:
    sub = side
    p = os.path.join(OUT, "stl", sub, f"{name}.stl")
    if not os.path.exists(p):
        p = os.path.join(OUT, "stl", "common", f"{name}.stl")
    return trimesh.load(p)


@lru_cache(maxsize=None)
def manifold(name: str) -> mf.Manifold:
    m = _mesh(name)
    mm = mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32))
    out = mf.Manifold(mm)
    if out.status() != mf.Error.NoError:
        raise ValueError(f"{name}: not a manifold ({out.status()})")
    return out


def placed(name: str, T: np.ndarray) -> mf.Manifold:
    return manifold(name).transform(np.asarray(T[:3, :4], np.float64))


def overlap(a: mf.Manifold, b: mf.Manifold) -> float:
    return float((a ^ b).volume())


# ----------------------------------------------------------------------------- hand placement
PALM_PARTS = _PALM_RIGID


def digit_parts(digit: str, F: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    if digit == "thumb":
        names = ["thumb_cmc_yoke", "thumb_metacarpal", "thumb_proximal", "thumb_distal"]
    else:
        names = [f"{digit}_yoke", f"{digit}_proximal", f"{digit}_middle", f"{digit}_distal"]
    out = {n: F[k] for k, n in enumerate(names)}
    out[f"{digit}_pad"] = F[3]
    out[f"{digit}_nail"] = F[3]
    if digit == "thumb":
        out["thenar_cover"] = F[1]
    return out


def kin(digit: str):
    return ThumbKin() if digit == "thumb" else FingerKin(P.FINGERS[digit])


def samples(digit: str, n_mid: int = 1) -> List[Tuple[float, ...]]:
    lo, hi = kin(digit).limits
    axes = []
    for a, b in zip(lo, hi):
        vals = [a, b] + [a + (b - a) * (k + 1) / (n_mid + 1) for k in range(n_mid)]
        axes.append(sorted(set(round(float(v), 2) for v in vals)))
    out = list(itertools.product(*axes))
    # project onto the coupled limits (thumb CMC circumduction, finger abduction vs MCP flexion):
    # the samples then lie on the boundary itself
    k = kin(digit)
    out = sorted({tuple(round(float(x), 2) for x in k.clamp(q)) for q in out})
    return out


def check_pairs(parts: Dict[str, np.ndarray], pairs) -> List[Tuple[str, str, float]]:
    cache = {}

    def g(n):
        if n not in cache:
            cache[n] = placed(n, parts[n])
        return cache[n]
    hits = []
    for a, b in pairs:
        if frozenset((a, b)) in RIGID:
            continue
        v = overlap(g(a), g(b))
        if v > VOL_TOL:
            hits.append((a, b, round(v, 2)))
    return hits


def self_digit(digit: str, n_mid: int = 1) -> dict:
    """One digit against itself and the palm, over the full sampled ROM (other digits removed)."""
    k = kin(digit)
    worst: Dict[Tuple[str, str], Tuple[float, tuple]] = {}
    qs = samples(digit, n_mid)
    for q in qs:
        parts = {n: np.eye(4) for n in PALM_PARTS}
        parts.update(digit_parts(digit, k.frames(q)))
        names = list(parts)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                 if not (a in PALM_PARTS and b in PALM_PARTS)]
        for a, b, v in check_pairs(parts, pairs):
            if v > worst.get((a, b), (0, None))[0]:
                worst[(a, b)] = (v, q)
    return {"digit": digit, "poses": len(qs),
            "collisions": [{"a": a, "b": b, "vol_mm3": v, "q": list(q)} for (a, b), (v, q) in sorted(worst.items())]}


NEIGHBOURS = [("index", "middle"), ("middle", "ring"), ("ring", "little")]


def neighbour_check() -> dict:
    """Adjacent long fingers at the same flexion with the actuated finger abducted toward its neighbour."""
    res = []
    flexes = [(0, 0), (45, 50), (90, 105), (-20, 0)]
    for a, b in NEIGHBOURS:
        for (m, p) in flexes:
            for ab_a in sorted({P.FINGERS[a].abd_lo, 0.0, P.FINGERS[a].abd_hi}):
                for ab_b in sorted({P.FINGERS[b].abd_lo, 0.0, P.FINGERS[b].abd_hi}):
                    qa = tuple(kin(a).clamp((ab_a, m, p)))
                    qb = tuple(kin(b).clamp((ab_b, m, p)))
                    parts = {}
                    parts.update(digit_parts(a, kin(a).frames(qa)))
                    parts.update(digit_parts(b, kin(b).frames(qb)))
                    na = [n for n in parts if n.startswith(a)]
                    nb = [n for n in parts if n.startswith(b)]
                    for x, y, v in check_pairs(parts, [(x, y) for x in na for y in nb]):
                        res.append({"a": x, "b": y, "vol_mm3": v, "q_a": list(qa), "q_b": list(qb)})
    return {"collisions": res}


def thumb_vs_fingers() -> dict:
    """Thumb over its ROM against the long fingers held straight (grip / pointing posture).

    Thumb pad <-> finger pad contact is a wanted opposition contact and is reported separately.
    """
    from ..motion.collision import thumb_ok
    res, pad_contacts = [], 0
    qs = samples("thumb", 1)
    n_guard_reject = 0
    for q in qs:
        guard_ok = thumb_ok(q)
        n_guard_reject += not guard_ok
        parts = digit_parts("thumb", ThumbKin().frames(q))
        for d in ("index", "middle"):
            parts.update(digit_parts(d, kin(d).frames((0.0, 0.0, 0.0))))
        tn = [n for n in parts if n.startswith("thumb") or n == "thenar_cover"]
        fn = [n for n in parts if n not in tn]
        for x, y, v in check_pairs(parts, [(x, y) for x in tn for y in fn]):
            if x.endswith(("_pad", "_nail", "_distal")) and y.endswith(("_pad", "_nail", "_distal")):
                pad_contacts += 1
                continue
            res.append({"a": x, "b": y, "vol_mm3": v, "q_thumb": list(q), "guard_rejects": not guard_ok})
    missed = [c for c in res if not c["guard_rejects"]]
    return {"collisions": res, "tip_contacts_ignored": pad_contacts, "guard_missed": missed,
            "poses": len(qs), "guard_rejected_poses": n_guard_reject}


WRIST_FIXED = ("forearm_wrist_fork", "forearm_tray_front", "forearm_cover_front")
WRIST_PALM = ("palm_dorsal", "palm_palmar", "wrist_lug_radial", "wrist_lug_ulnar", "thenar_cover", "thumb_cmc_yoke")


def wrist_check(n: int = 5) -> dict:
    """Forearm front / cardan ring / palm over the wrist ROM grid (thumb at rest)."""
    from ..model.kinematics import HandKin, rz
    W = P.WRIST
    hk = HandKin("right")
    th = ThumbKin().frames((20.0, 0.0, 10.0, 10.0))
    res = []
    for fl in np.linspace(W.flex_lo, W.flex_hi, n):
        for dv in np.linspace(W.dev_lo, W.dev_hi, n):
            Pf = hk.palm_in_forearm(fl, dv)
            parts = {k: np.eye(4) for k in WRIST_FIXED}
            parts["wrist_ring"] = rz(-dv)
            for k in ("palm_dorsal", "palm_palmar", "wrist_lug_radial", "wrist_lug_ulnar"):
                parts[k] = Pf
            parts["thumb_cmc_yoke"] = Pf @ th[0]
            parts["thenar_cover"] = Pf @ th[1]
            pairs = [(a, b) for a in WRIST_FIXED for b in ("wrist_ring",) + WRIST_PALM]
            pairs += [("wrist_ring", b) for b in WRIST_PALM]
            for a, b, v in check_pairs(parts, pairs):
                res.append({"a": a, "b": b, "vol_mm3": v, "flex": round(float(fl), 1), "dev": round(float(dv), 1)})
    return {"collisions": res}


def run(n_mid: int = 1) -> dict:
    out = {"vol_tol_mm3": VOL_TOL, "digits": [self_digit(d, n_mid) for d in ("index", "middle", "ring", "little", "thumb")],
           "neighbours": neighbour_check(), "thumb_vs_fingers": thumb_vs_fingers(), "wrist": wrist_check()}
    n = sum(len(d["collisions"]) for d in out["digits"]) + len(out["neighbours"]["collisions"]) + \
        len(out["thumb_vs_fingers"]["collisions"]) + len(out["wrist"]["collisions"])
    out["total_collisions"] = n
    return out


if __name__ == "__main__":
    import json
    import sys
    r = run(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    for d in r["digits"]:
        print(d["digit"], d["poses"], "poses")
        for c in d["collisions"]:
            print("   ", c)
    print("neighbours", len(r["neighbours"]["collisions"]))
    for c in r["neighbours"]["collisions"][:30]:
        print("   ", c)
    print("wrist", len(r["wrist"]["collisions"]))
    for c in r["wrist"]["collisions"][:30]:
        print("   ", c)
    print("thumb_vs_fingers", len(r["thumb_vs_fingers"]["collisions"]), "tip contacts", r["thumb_vs_fingers"]["tip_contacts_ignored"])
    for c in r["thumb_vs_fingers"]["collisions"][:30]:
        print("   ", c)
