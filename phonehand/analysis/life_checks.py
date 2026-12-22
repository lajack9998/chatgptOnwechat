"""Acceptance checks for "used like a person": the mid-air hold as the phone's IMU feels it, and the
charging cable (reach, clearance, sleeve fit)."""
from __future__ import annotations

import json
import math
import os
import tempfile
from typing import List

import numpy as np


def _item(name, ok, value, limit, detail="", warn=False):
    return {"name": name, "status": "PASS" if ok else ("WARN" if warn else "FAIL"),
            "value": value, "limit": limit, "detail": detail}


def hold_checks(seeds=(0, 1, 2), duration: float = 30.0) -> List[dict]:
    from ..motion import hold as H
    out = []
    per = {k: [] for k in H.HUMAN_REF}
    sat = 0.0
    shares = []
    for sd in seeds:
        s = H.simulate_hold(duration=duration, seed=sd)
        m = H.imu_metrics(s)
        shares.append(m["gyro_axis_share"])
        sat = max(sat, s["traj"].piezo_saturation)
        for k in per:
            per[k].append(m[k])
    for k, (lo, hi) in H.HUMAN_REF.items():
        v = per[k]
        out.append(_item(f"hold/{k}", all(lo <= x <= hi for x in v), [round(x, 4) for x in v], [lo, hi],
                         f"phone IMU (200 Hz MEMS model), {len(seeds)} seeds x {duration:.0f} s"))
    sh = np.mean(shares, axis=0)
    out.append(_item("hold/gyro_axis_share", bool(sh[0] >= 0.15), [round(float(x), 3) for x in sh],
                     "pitch (x) >= 0.15 of the sway-band gyro RMS",
                     "x pitch / y roll / z turn; a person pitches a phone with the elbow and forearm, which this arm "
                     "does not have, so pitch is weakly actuated (motion/hold.py docstring)", warn=True))
    out.append(_item("hold/piezo_saturation", sat <= 0.01, round(sat, 4), "<= 1 % of samples at the stroke limit"))
    rigid = H.imu_metrics(H.simulate_hold(duration=duration, seed=0, human_like=False))
    n_out = sum(not (lo <= rigid[k] <= hi) for k, (lo, hi) in H.HUMAN_REF.items())
    out.append(_item("hold/model_differs_from_rigid_mount", n_out >= 3, n_out, ">= 3 metrics outside the human bands",
                     "a phone in a clamp, for comparison: " + json.dumps({k: round(rigid[k], 4) for k in H.HUMAN_REF})))
    taps = [(5.0, 0.1, 1.0), (9.0, 0.08, 0.8)]
    tr = H.tap_response(H.simulate_hold(duration=12.0, seed=0, taps=taps), taps)
    out.append(_item("hold/tap_dip", 0.2 <= tr["tap_dip_mm"] <= 2.0, round(tr["tap_dip_mm"], 3), [0.2, 2.0],
                     "phone pushed away by a 0.8-1 N tap through the holding arm's compliance"))
    out.append(_item("hold/tap_settle", tr["tap_settle_s"] <= 0.3, round(tr["tap_settle_s"], 3), "<= 0.3 s"))
    return out


def _to_manifold(wp):
    import cadquery as cq
    import manifold3d as mf
    import trimesh
    d = tempfile.mkdtemp()
    p = os.path.join(d, "s.stl")
    cq.exporters.export(wp, p, tolerance=0.05, angularTolerance=0.1)
    m = trimesh.load(p)
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                               tri_verts=np.asarray(m.faces, np.uint32)))


def charging_checks() -> List[dict]:
    from ..model import charger as CH
    from ..model import scene as SC
    from ..model.kinematics import FingerKin, HandKin, ThumbKin
    from ..model.params import FINGERS
    out = []
    sc = SC.build_scene()
    L = CH.left_hand_points(sc)
    ok_pinch = ThumbKin().feasible(CH.PINCH_THUMB) and FingerKin(FINGERS["index"]).feasible(CH.PINCH_INDEX)
    out.append(_item("charging/pinch_within_joint_limits", ok_pinch, {"thumb": CH.PINCH_THUMB, "index": CH.PINCH_INDEX},
                     "thumb CMC cone, index abduction vs MCP flexion"))
    hk = HandKin("right")
    pose = CH.pinch_pose()
    (pt, nt), (pi, ni), u = CH.pinch_pads(hk, pose)
    gap = float((pi - pt) @ u)
    off = max(math.degrees(math.acos(float(np.clip(nt @ u, -1, 1)))), math.degrees(math.acos(float(np.clip(-ni @ u, -1, 1)))))
    squeeze = (CH.PINCH_GAP - gap) / 2
    out.append(_item("charging/pads_squeeze_the_sleeve", 0.2 <= squeeze <= 1.0 and off <= 20.0,
                     {"pad_gap_mm": round(gap, 2), "sleeve_mm": CH.PINCH_GAP, "squeeze_each_mm": round(squeeze, 2),
                      "pad_normal_off_axis_deg": round(off, 1)},
                     "each pad's lowest point along the pinch axis (CAD pad surface): each pad squeezes the sleeve flat 0.2..1 mm, normals <= 20 deg off the pinch axis"))
    pre, seat, ax = CH.plug_approach(sc)
    for nm, p in (("port_seated", seat), ("port_pre_insert", pre)):
        r = CH.solve_head(sc, p, ax, phi=CH.DOCK_PHI, left_pts=L)
        out.append(_item(f"charging/reach_{nm}", r.ok, {"pos_err_mm": round(r.pos_err, 3), "axis_err_deg": round(r.axis_err_deg, 1),
                         "clearance_pen_mm": round(r.clear_pen, 2), "q": np.round(r.q4, 1).tolist()},
                         f"<= 0.5 mm, <= 10 deg (magnet captures <= {CH.CAPTURE_DEG:.0f} deg), hands/phone clear"))
    dpre, dseat, dax = CH.dock_targets()
    for nm, p in (("dock_seated", dseat), ("dock_pre", dpre)):
        r = CH.solve_head(sc, p, dax, phi=CH.DOCK_PHI, left_pts=L)
        out.append(_item(f"charging/reach_{nm}", r.ok, {"pos_err_mm": round(r.pos_err, 3), "axis_err_deg": round(r.axis_err_deg, 1),
                         "clearance_pen_mm": round(r.clear_pen, 2)}, "<= 0.5 mm, <= 10 deg, hands/phone clear"))
    # sleeve vs the pinching thumb / index / palm (meshes of the printed parts)
    try:
        from ..cad import arm_parts as A
        from . import interference as IF
        S = _to_manifold(A.charger_sleeve())
        hk = HandKin("right")
        pose = CH.pinch_pose()
        Pm = hk.palm_world(pose)
        Ts = Pm @ CH.head_in_palm(CH.DOCK_PHI)
        Sp = S.transform(np.asarray(Ts[:3, :4], np.float64))
        hits, pads = [], {}
        for d in ("thumb", "index", "middle"):
            for n, T in IF.digit_parts(d, hk.digit_frames(d, pose.get(d), Pm)).items():
                v = IF.overlap(IF.placed(n, T), Sp)
                if n in ("thumb_pad", "index_pad"):
                    pads[n] = round(v, 2)            # the silicone pads must press into the flats (squeeze)
                elif v > IF.VOL_TOL:
                    hits.append((n, round(v, 2)))   # nothing rigid may touch the sleeve
        for n in IF.PALM_PARTS:
            v = IF.overlap(IF.placed(n, Pm), Sp)
            if v > IF.VOL_TOL:
                hits.append((n, round(v, 2)))
        ok = not hits and len(pads) == 2 and min(pads.values()) > IF.VOL_TOL
        # smallest gap from the rigid distal shells to the sleeve (surface samples vs the sleeve mesh)
        import trimesh
        mm = Sp.to_mesh()
        Sm = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)
        pq = trimesh.proximity.ProximityQuery(Sm)
        gaps = {}
        for d in ("thumb", "index"):
            n = f"{d}_distal"
            m = IF._mesh(n).copy()
            m.apply_transform(IF.digit_parts(d, hk.digit_frames(d, pose.get(d), Pm))[n])
            pts = np.vstack([trimesh.sample.sample_surface(m, 8000, seed=0)[0], m.vertices])
            sd = np.concatenate([pq.signed_distance(pts[i:i + 1000]) for i in range(0, len(pts), 1000)])
            gaps[n] = round(float(-sd.max()), 2)
        out.append(_item("charging/sleeve_vs_pinching_hand", ok, {"rigid_hits": len(hits), "pad_press_mm3": pads,
                         "rigid_gap_mm": gaps},
                         "no rigid part touches the sleeve; both pads press into its flats", json.dumps(hits)))
    except (OSError, ValueError) as e:
        out.append(_item("charging/sleeve_vs_pinching_hand", False, "not run", 0, f"needs the built STL: {e}"))
    return out
