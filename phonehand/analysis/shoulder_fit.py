"""Shoulder module fit: the powered 2-DOF shoulder (both arms) assembled from the CAD and swept over its joint range.

Parts in place: column, yaw housing, yaw STS3215 (body box + stock horn), yaw pinion, turret, retainer, pitch
STS3215 (body + horn) on its plate, pitch pinion on its stand-off hub, the 8 mm pitch shaft, spacers, saddle,
roll wedge and the whole forearm (trays, covers, fork, deck, servos, capstans) on it.  Three groups move
differently: fixed (column, housing, yaw servo, yaw pinion), turret (yaw), arm (yaw + pitch).  For every yaw
and pitch sample the common volume of the groups is computed with manifold3d booleans; the two gear meshes
(yaw pinion / turret gear, pitch pinion / saddle sector) are reported separately: there the teeth are meant
to touch, and the overlap must stay at the tessellation level.

The result gives the pitch interval free of collisions for each arm, which model/scene.py's SHOULDER_PITCH
and LEFT_SHOULDER_PITCH must lie inside.

Run:  python -m phonehand.analysis.shoulder_fit
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np

from ..cad import arm_parts as A
from ..cad.lib import box, cyl_y, cyl_z
from ..model import params as P
from ..model import scene as SC
from ..model.kinematics import rx, ry, rz, tr

VOL_TOL = 1.0          # mm^3 between groups
MESH_TOL = 6.0         # mm^3 at a gear mesh (involute flanks touching, tessellated)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
SL, SW, SH = P.STS3215.body


def _man(tm):
    import manifold3d as mf
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(tm.vertices, np.float32),
                               tri_verts=np.asarray(tm.faces, np.uint32)))


_CQ: Dict[str, object] = {}


def _cq_mesh(key: str, wp):
    """cadquery solid -> manifold, cached by key."""
    if key not in _CQ:
        from ..cad.build import to_mesh
        _CQ[key] = _man(to_mesh(wp, fine=False))
    return _CQ[key]


def _xf(m, T: np.ndarray):
    return m.transform(np.asarray(T, float)[:3, :])


def _union(ms):
    out = None
    for m in ms:
        out = m if out is None else out + m
    return out


def fixed_group(col_h: float):
    H = A.SH_HOUSING_H
    xc = A._yaw_servo_xc()
    parts = {
        "column": _xf(_cq_mesh(f"col{col_h}", A.stand_column(col_h)), tr(0, 0, -col_h)),
        "yaw_housing": _cq_mesh("housing", A.shoulder_yaw_housing()),
        "yaw_servo": _cq_mesh("yaw_servo", box(xc - SL / 2, xc + SL / 2, -SW / 2, SW / 2, H - 4.0 - SH, H - 4.0)),
        "yaw_horn": _cq_mesh("yaw_horn", cyl_z(P.FOREARM.horn_d / 2, H - 4.0, H - 4.0 + A.HORN_ABOVE_CASE, x=A.CENTRE_D)),
    }
    T = tr(A.CENTRE_D, 0, H - 4.0 + A.HORN_ABOVE_CASE + 1.8)
    base = _cq_mesh("pinion_yaw", A.pinion())
    pins = _Pins(_xf(base, T @ rz(a)) for a in PHASES)
    pins.base, pins.T = base, T
    return parts, pins


def turret_group():
    jl = A.BEARING_6807[2] - 0.3
    AH = A.TURRET_AXIS_H
    xc = A._pitch_servo_xc()
    y1 = A.PITCH_PLATE_Y[1]
    horn_top = y1 - A.HORN_ABOVE_CASE
    parts = {
        "turret": _cq_mesh("turret", A.shoulder_turret()),
        "retainer": _xf(_cq_mesh("retainer", A.yaw_retainer()), tr(0, 0, -jl - 3.0)),
        "pitch_servo": _cq_mesh("pitch_servo", box(xc - SL / 2, xc + SL / 2, y1, y1 + SH, AH - SW / 2, AH + SW / 2)),
        "pitch_horn": _cq_mesh("pitch_horn", cyl_y(P.FOREARM.horn_d / 2, horn_top, y1, x=-A.CENTRE_D, z=AH)),
    }
    T = tr(-A.CENTRE_D, 0, AH) @ tr(0, horn_top - 1.8, 0) @ rx(90.0)
    base = _cq_mesh("pinion_pitch", A.pinion(A.pitch_pinion_stand()))
    pins = _Pins(_xf(base, T @ rz(a)) for a in PHASES)
    pins.base, pins.T = base, T
    return parts, pins


def arm_group(side: str, phi: float):
    """Saddle, shaft, spacers, wedge and forearm in the turret frame at total pitch phi."""
    from ..cad import build as B
    AH = A.TURRET_AXIS_H
    Pf = tr(0, 0, AH) @ ry(-phi)
    sp = A.PITCH_SPACERS
    parts = {
        "saddle": _cq_mesh("saddle", A.shoulder_saddle()),
        "shaft": _cq_mesh("shaft", cyl_y(4.0, -29.0, 29.0)),
        "spacer_plain": _cq_mesh("sp_plain", cyl_y(5.9, -9.0 - sp["pitch_spacer_plain"] + 0.2, -9.0)),
        "spacer_sector": _cq_mesh("sp_sector", cyl_y(5.9, A.SECTOR_Y[1], A.SECTOR_Y[1] + sp["pitch_spacer_sector"] - 0.2)),
    }
    if side == "right":
        roll = SC.RIGHT_ROLL
        parts["wedge"] = _xf(_cq_mesh("wedge_r", A.roll_wedge(roll)), tr(0, 0, SC.SADDLE_TOP))
        F = tr(0, 0, SC.SADDLE_TOP + SC.wedge_mid(roll)) @ rx(roll) @ tr(225.0, 0.0, 32.0)
    else:
        roll = SC.build_scene().left_cfg[5]
        parts["wedge"] = _xf(_cq_mesh("wedge_l", A.roll_wedge_left(roll, SC.LEFT_FACE_Z)), tr(0, 0, SC.SADDLE_TOP))
        F = tr(0, 0, SC.SADDLE_TOP + SC.wedge_mid(roll)) @ rx(roll) @ tr(225.0, 0.0, SC.LEFT_FACE_Z) @ SC.FLIP_X
    key = f"forearm_{side}"
    if key not in _CQ:
        _CQ[key] = _union(_man(it.mesh) for it in B.forearm_items(side, F, 0.0))
    parts["forearm"] = _CQ[key]
    sector_ok = {k: _xf(v, Pf) for k, v in parts.items()}
    return sector_ok


# pinion phases over one tooth pitch: the drive train sets the pinion's phase so that the teeth mesh; the check
# takes the best-meshing phase at each joint angle (anything but the flanks shows up at every phase)
PHASES = np.arange(0.0, 30.0, 0.75)


class _Pins(list):
    """Pinion meshes at PHASES, with the untransformed pinion and its placement for finer phases."""
    base = None
    T = None


REFINE = np.arange(-0.7, 0.71, 0.1)   # deg around the best coarse phase (0.1 deg = 0.02 mm at the pitch circle)


def _best_mesh(gear, pinions, make=None) -> float:
    """Overlap of a gear with its pinion at the best-meshing phase: the coarse PHASES (0.75 deg = 0.16 mm at
    the pitch circle, coarser than the 0.1 mm backlash), then 0.1 deg steps around the best one; stops early
    once the teeth clear."""
    best, ia = float("inf"), 0
    for i, p in enumerate(pinions):
        v = _common(gear, p)
        if v < best:
            best, ia = v, i
        if best <= MESH_TOL / 4:
            return best
    if make is not None:
        for d in REFINE:
            best = min(best, _common(gear, make(float(PHASES[ia] + d))))
            if best <= MESH_TOL / 4:
                break
    return best


def _common(a, b) -> float:
    return float((a ^ b).volume())


def sweep(side: str, col_h: float, yaws=(-45.0, 0.0, 45.0), q_pitch=None) -> dict:
    if side == "right":
        base = SC.RIGHT_STAND[4]
        rng = SC.SHOULDER_PITCH
    else:
        base = SC.build_scene().left_cfg[4]
        rng = SC.LEFT_SHOULDER_PITCH
    if q_pitch is None:
        q_pitch = np.arange(-40.0, 40.01, 2.5)
    fixed, yaw_pins = fixed_group(col_h)
    tur, pitch_pins = turret_group()
    yaw_pin, pitch_pin = yaw_pins[0], pitch_pins[0]
    rows = []
    # within the turret group and the fixed group: their parts must not overlap each other either
    static = []
    for grp in (fixed, tur):
        ks = list(grp)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                v = _common(grp[ks[i]], grp[ks[j]])
                if v > VOL_TOL:
                    static.append((ks[i], ks[j], round(v, 1)))
    for k, v in fixed.items():
        vv = _common(v, yaw_pin) if k != "yaw_horn" else 0.0
        if vv > VOL_TOL:
            static.append((k, "pinion_yaw", round(vv, 1)))
    for k, v in tur.items():
        vv = _common(v, pitch_pin) if k != "pitch_horn" else 0.0
        if vv > VOL_TOL:
            static.append((k, "pinion_pitch", round(vv, 1)))
    fixed_u = _union(fixed.values())
    for yaw in yaws:
        Ty = tr(0, 0, A.SH_HOUSING_H) @ rz(yaw)
        tur_w = {k: _xf(v, Ty) for k, v in tur.items()}
        pp_w = _xf(pitch_pin, Ty)
        pps_w = [_xf(p, Ty) for p in pitch_pins]
        yaw_mesh = _best_mesh(tur_w["turret"], yaw_pins, lambda a: _xf(yaw_pins.base, yaw_pins.T @ rz(a)))
        t_vs_f = {k: _common(v, fixed_u) for k, v in tur_w.items()}
        t_vs_f["pinion_pitch"] = _common(pp_w, fixed_u)
        tur_u = _union(list(tur_w.values()) + [pp_w])
        for q in q_pitch:
            arm = {k: _xf(v, Ty) for k, v in arm_group(side, base + float(q)).items()}
            hits = {}
            for k, v in arm.items():
                a = _common(v, fixed_u)
                b = _common(v, _union([x for kk, x in tur_w.items()]))
                c = _common(v, pp_w) if k != "saddle" else 0.0
                if a > VOL_TOL:
                    hits[f"{k}-fixed"] = round(a, 1)
                if b > VOL_TOL and not (k in ("shaft",)):
                    hits[f"{k}-turret"] = round(b, 1)
                if c > VOL_TOL:
                    hits[f"{k}-pinion_pitch"] = round(c, 1)
            pitch_mesh = _best_mesh(arm["saddle"], pps_w, lambda a, Ty=Ty: _xf(pitch_pins.base, Ty @ pitch_pins.T @ rz(a)))
            rows.append({"yaw": yaw, "q_pitch": float(q), "hits": hits, "pitch_mesh": round(pitch_mesh, 2),
                         "yaw_mesh": round(yaw_mesh, 2),
                         "turret_vs_fixed": {k: round(v, 1) for k, v in t_vs_f.items() if v > VOL_TOL}})
    free = sorted({r["q_pitch"] for r in rows} - {r["q_pitch"] for r in rows if r["hits"] or r["turret_vs_fixed"]
                                                    or r["pitch_mesh"] > MESH_TOL})
    # the contiguous collision-free interval around q = 0
    lo = hi = None
    if 0.0 in free:
        qs = sorted({r["q_pitch"] for r in rows})
        i0 = qs.index(0.0)
        lo = hi = 0.0
        i = i0
        while i - 1 >= 0 and qs[i - 1] in free:
            i -= 1
        lo = qs[i]
        i = i0
        while i + 1 < len(qs) and qs[i + 1] in free:
            i += 1
        hi = qs[i]
    within = lo is not None and lo <= rng[0] + 1e-6 and rng[1] <= hi + 1e-6
    return {"side": side, "base_pitch": base, "range": list(rng), "free_interval": [lo, hi], "range_ok": within,
            "static_overlaps": static, "max_yaw_mesh": max(r["yaw_mesh"] for r in rows),
            "max_pitch_mesh_in_range": max([r["pitch_mesh"] for r in rows if rng[0] <= r["q_pitch"] <= rng[1]] or [0.0]),
            "rows": rows}


def run() -> dict:
    from ..cad.build import LEFT_COLUMN_H, RIGHT_COLUMN_H
    return {"right": sweep("right", RIGHT_COLUMN_H), "left": sweep("left", LEFT_COLUMN_H)}


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Shoulder module fit over its joint range -> out/shoulder_fit.json").parse_args()
    r = run()
    for s in ("right", "left"):
        d = r[s]
        print(s, "free", d["free_interval"], "range", d["range"], "ok", d["range_ok"], "static", d["static_overlaps"],
              "yaw mesh", d["max_yaw_mesh"], "pitch mesh", d["max_pitch_mesh_in_range"])
        for row in d["rows"]:
            if row["hits"] or row["turret_vs_fixed"]:
                print("  ", row["yaw"], row["q_pitch"], row["hits"], row["turret_vs_fixed"])
    with open(os.path.join(OUT, "shoulder_fit.json"), "w") as f:
        json.dump({s: {k: v for k, v in r[s].items() if k != "rows"} for s in r}, f, indent=1)
