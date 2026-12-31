"""Forearm servo bay fit: everything inside the forearm against the printed trays, cover, deck and fork.

Built straight from the CAD: each cadquery solid is tessellated finely (0.02 mm chord) and the overlaps are
manifold3d mesh booleans (exact on the meshes; the 0.5 mm^3 tolerance is far above the tessellation error).  The 14 STS3215s (their real shape with horn and plugs,
cad/sts.py) in their slots, a flat wire bundle from every servo's plugs along the floor, the capstans' swept envelopes (they turn), the deviation pushrod horn's swept envelope and the
pushrod itself over the deviation range, the fork screws, and the right roll wedge under the forearm.
A pair "collides" when the common volume exceeds VOL_TOL.  Also reports the running clearances that
matter (capstan flange to sheath-stop bar, capstans to the cover, servos to the bay walls).

Run:  python -m phonehand.analysis.forearm_fit
"""
from __future__ import annotations

import itertools
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np

from ..cad import arm_parts as A
from ..cad.lib import box, cyl_x, cyl_z, place, rod
from ..cad import sts as STS
from ..model import params as P
from ..model import sts3215 as SV
from ..model.kinematics import rx, tr

VOL_TOL = 0.5          # mm^3
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
SW = SV.W


_MF: Dict[int, object] = {}


def _mf(wp):
    """cadquery Workplane -> manifold3d.Manifold (cached per object)."""
    import manifold3d as mf
    k = id(wp)
    if k not in _MF:
        from ..cad.build import to_mesh
        tm = to_mesh(wp, fine=True)
        m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(tm.vertices, np.float32),
                                tri_verts=np.asarray(tm.faces, np.uint32)))
        _MF[k] = (wp, m)              # keep wp alive so its id is not reused
    return _MF[k][1]


def _vol(a, b) -> float:
    return float((_mf(a) ^ _mf(b)).volume())


def bay_items() -> Dict[str, object]:
    it: Dict[str, object] = {}
    for name, (row, col) in P.CAPSTANS.items():
        sx, sy = A.shaft_xy(row, col)
        T = tr(sx, sy, A.CAPSTAN_Z0)
        it[f"servo:{name}"] = place(STS.servo(horn=False), T)
        it[f"horn:{name}"] = place(STS.horn_solid(), T)
        # wires: out of the plugs' rear, then along the lane between the rails to the rows in front and behind
        z0, z1 = P.FOREARM.floor_z + 2.5, A.CAPSTAN_Z0 - SV.PLUG_BACK - 0.1          # 2.4 mm: a flat bundle
        xp = sx - (SV.PLUG_A[0] + SV.PLUG_A[1]) / 2
        w = box(xp - 20.0, xp + 25.0, sy - 2.0, sy + 2.0, z0, z1)
        it[f"wires:{name}:lane"] = w.union(box(sx - 2.0, sx + 2.0, sy - 13.0, sy + 13.0, z0, z1)) if col == 1 else w
        if name == "wrist_b":
            # pushrod horn arm (r 7.5 + 4 tip) swept over the stroke: a disc envelope
            it["sweep:pushrod_horn"] = cyl_z(P.FOREARM.pushrod_horn_r + 4.5, A.CAPSTAN_Z0 + 0.7, A.CAPSTAN_Z0 + 4.0, x=sx, y=sy) \
                .cut(cyl_z(3.1, 0, 30, x=sx, y=sy))
        else:
            it[f"sweep:capstan:{name}"] = cyl_z(P.FOREARM.capstan_r + 2.2, A.CAPSTAN_Z0 + A.CAPSTAN_FLANGES[0][0], A.CAPSTAN_Z0 + A.CAPSTAN_FLANGES[-1][1], x=sx, y=sy)
    for k, (y, z) in enumerate(A.FORK_SCREWS):
        it[f"screw:fork{k}"] = cyl_x(1.5, A.TRAY_FRONT_X - 5.8, A.FRONT_X - 3.0, y=y, z=z)
    return it


def pushrod_sweep(n: int = 7) -> List[object]:
    """The deviation pushrod (rod 4 mm + ball links 9 mm) at n deviation angles over the range."""
    from ..motion.tendon import DevLinkage
    dl = DevLinkage("right")
    out = []
    for dev in np.linspace(P.WRIST.dev_lo, P.WRIST.dev_hi, n):
        a = dl.servo_angle(float(dev))
        p0, p1 = dl._horn_ball(a), dl._ear_forearm(float(dev))
        out.append(rod(tuple(p0), tuple(p1), 2.0))
    return out


def wedge_in_forearm():
    """The right roll wedge expressed in the forearm frame (forearm = seat plane @ tr(225, 0, 32))."""
    from ..model.scene import RIGHT_ROLL, wedge_mid
    Pl = tr(0, 0, wedge_mid(RIGHT_ROLL)) @ rx(RIGHT_ROLL)
    F = Pl @ tr(225.0, 0, -P.FOREARM.floor_z)
    return place(A.roll_wedge(RIGHT_ROLL), np.linalg.inv(F))


def run() -> dict:
    printed = dict(A.forearm_parts())
    printed["forearm_deck"] = A.forearm_deck()
    printed["forearm_wrist_fork"] = A.forearm_wrist_fork()
    items = bay_items()
    res = []
    # 1. everything in the bay against every printed part (the fork screws only against parts they do not
    #    pass through: their holes are in the fork and the tray)
    for (iname, ib), (pname, pb) in itertools.product(items.items(), printed.items()):
        v = _vol(ib, pb)
        if v > VOL_TOL:
            res.append({"a": iname, "b": pname, "vol_mm3": round(v, 2)})
    # 2. bay items against each other (servo-servo, capstan-capstan, ...): a servo and its own horn share
    #    only the horn's base plane
    names = list(items)
    for a, b in itertools.combinations(names, 2):
        if a.split(":")[-1] == b.split(":")[-1]:
            continue
        v = _vol(items[a], items[b])
        if v > VOL_TOL:
            res.append({"a": a, "b": b, "vol_mm3": round(v, 2)})
    # 3. the deviation pushrod over its stroke against the deck (row-0 bar), fork, tray and cover fronts
    for k, r in enumerate(pushrod_sweep()):
        for pname in ("forearm_deck", "forearm_wrist_fork", "forearm_tray_front", "forearm_cover_front"):
            v = _vol(r, printed[pname])
            if v > VOL_TOL:
                res.append({"a": f"pushrod@{k}", "b": pname, "vol_mm3": round(v, 2)})
    # 3b. every servo drops in from above with its plugs on: the lifted shapes against the trays
    for name, (row, col) in P.CAPSTANS.items():
        sx, sy = A.shaft_xy(row, col)
        for d in (1.0, 4.0, 8.0, 12.0):
            sv = place(STS.servo(), tr(sx, sy, A.CAPSTAN_Z0 + d))
            for pname in ("forearm_tray_front", "forearm_tray_rear"):
                v = _vol(sv, printed[pname])
                if v > VOL_TOL:
                    res.append({"a": f"servo:{name} {d:.0f} mm up", "b": pname, "vol_mm3": round(v, 2)})
    # 3c. the capstan, the lever and the deck against the parts they stand on
    sv = STS.servo()
    for nm, wp in (("capstan", A.capstan()), ("pushrod_horn", A.pushrod_horn())):
        v = _vol(wp, sv)
        if v > VOL_TOL:
            res.append({"a": nm, "b": "servo", "vol_mm3": round(v, 2)})
    # 4. right roll wedge vs the trays (the pads sit in pockets)
    wg = wedge_in_forearm()
    for pname in ("forearm_tray_front", "forearm_tray_rear"):
        v = _vol(wg, printed[pname])
        if v > VOL_TOL:
            res.append({"a": "roll_wedge", "b": pname, "vol_mm3": round(v, 2)})
    clear = {
        "capstan_flange_to_bar_mm": round(A.BAR_DX - (P.FOREARM.servo_shaft_offset + P.FOREARM.capstan_r + 2.2), 2),
        "row0_bar_to_front_wall_mm": round((A.TRAY_FRONT_X - P.FOREARM.wall) - (A.row_x(0) + A.BAR_DX + A.BAR_T), 2),
        "outer_servo_to_bay_wall_mm": round(A.BAY_IN - (P.FOREARM.col_pitch + SW / 2), 2),
        "rear_servo_to_rear_wall_mm": round((A.row_x(P.FOREARM.rows - 1) - SV.L / 2) - (A.REAR_X + P.FOREARM.wall), 2),
        "capstan_to_deck_mm": round((A.CAPSTAN_Z0 + A.CAPSTAN_FLANGES[0][0]) - (A.SERVO_TOP + A.DECK_T), 2),
        "wires_under_servo_mm": round((A.CAPSTAN_Z0 - SV.PLUG_BACK) - (P.FOREARM.floor_z + 2.4), 2),
    }
    return {"vol_tol_mm3": VOL_TOL, "collisions": res, "n_collisions": len(res), "clearances": clear}


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Forearm servo bay fit -> out/forearm_fit.json").parse_args()
    r = run()
    for c in r["collisions"]:
        print("  ", c)
    print("collisions:", r["n_collisions"])
    print("clearances:", r["clearances"])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "forearm_fit.json"), "w") as f:
        json.dump(r, f, indent=1)
