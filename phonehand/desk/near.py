"""Closest approach between two groups of placed meshes, quick enough to ask at hundreds of arm poses: each mesh's
search tree is built once, and pairs whose bounding boxes are further apart than the limit are skipped."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import fcl
import numpy as np
import trimesh
from trimesh.collision import mesh_to_BVH

_TREE: Dict[int, tuple] = {}

Placed = Tuple[trimesh.Trimesh, np.ndarray]


def _tree(m: trimesh.Trimesh):
    k = hash(m)                                  # from the mesh's own data
    if k not in _TREE:
        _TREE[k] = (mesh_to_BVH(m), trimesh.bounds.corners(m.bounds))
    return _TREE[k]


def _place(g: Sequence[Placed]):
    out = []
    for m, T in g:
        tree, c = _tree(m)
        w = c @ T[:3, :3].T + T[:3, 3]
        out.append((fcl.CollisionObject(tree, fcl.Transform(T[:3, :3], T[:3, 3])), w.min(axis=0), w.max(axis=0)))
    return out


def nearest(a: Sequence[Placed], b: Sequence[Placed], limit: float) -> float:
    """Smallest distance if it is below limit (negative: they touch or overlap), otherwise limit."""
    best = limit
    B = _place(b)
    for oa, la, ha in _place(a):
        for ob, lb, hb in B:
            gap = np.maximum(0.0, np.maximum(la - hb, lb - ha))
            if float(gap @ gap) >= best * best:
                continue
            best = min(best, float(fcl.distance(oa, ob, fcl.DistanceRequest(), fcl.DistanceResult())))
            if best <= 0:
                return best
    return best
