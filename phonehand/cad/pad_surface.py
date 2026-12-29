"""Sample the fingertip pads' outer surface for the runtime contact model (model/kinematics.pad_contact).

A fingertip touches a surface with whatever part of the pad is lowest along the surface's normal: the flat
pulp when the finger lies nearly flat, the rounded tip when it is steep (a tap at 50-60 deg lands about
5-6 mm toward the tip from the pulp's lowest point).  This keeps, from each built pad (out/stl/right/
<digit>_pad.stl, in its distal-phalanx frame), the surface points that are the lowest point - within 0.8 mm -
for some pressing direction a digit uses (palmar, tilted up to 105 deg toward the tip or 30 deg toward the
base, and up to 90 deg sideways), thinned to a 0.12 mm grid, into model/pad_surface.npz.

    python -m phonehand.cad.pad_surface      # after python -m phonehand.cad.build (the pads changed)
"""
from __future__ import annotations

import os

import numpy as np
import trimesh

from ..model.kinematics import DIGITS, PAD_SURFACE_FILE

OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "out")
NEAR = 0.8          # mm below the lowest point still kept for a direction
GRID = 0.12         # mm voxel the kept points are thinned to


def directions() -> np.ndarray:
    """Pressing directions (into the surface) in the distal frame: -z is straight palmar, +x the tip."""
    out = []
    for t in np.radians(np.arange(-30.0, 105.1, 2.5)):           # tilt toward the tip
        for s in np.radians(np.arange(-90.0, 90.1, 2.5)):        # sideways
            g = np.array([np.sin(t) * np.cos(s), np.sin(s), -np.cos(t) * np.cos(s)])
            out.append(g / np.linalg.norm(g))
    return np.array(out)


def sample(digit: str) -> np.ndarray:
    m = trimesh.load(os.path.join(OUT, "stl", "right", f"{digit}_pad.stl"))
    V = np.asarray(m.vertices, float)
    keep = np.zeros(len(V), bool)
    for g in directions():
        h = V @ g
        keep |= h >= h.max() - NEAR
    P = V[keep]
    _, idx = np.unique(np.round(P / GRID).astype(np.int64), axis=0, return_index=True)
    return P[np.sort(idx)].astype(np.float32)


def main() -> None:
    data = {d: sample(d) for d in DIGITS}
    np.savez_compressed(PAD_SURFACE_FILE, **data)
    print(PAD_SURFACE_FILE, {d: len(v) for d, v in data.items()})


if __name__ == "__main__":
    main()
