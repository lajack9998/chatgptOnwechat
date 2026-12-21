"""Engineering checks of the desk edition -> out/desk/analysis.json (and a printed summary).

    python -m phonehand.desk.build --fast && python -m phonehand.desk.analysis

1. Joint range of J2..J4 from the CAD meshes: each joint is swept in 1 deg steps until the two sides come
   closer than CLEAR mm (servo cases included; the horn faces touch the cheeks by design and are left out).
2. Hold pose of the holder arm and every tap point of a 5 x 9 grid on the screen for the operator arm: joint
   limits, tilt of the finger from the screen normal, gravity torque of J2..J4 against the servo rating, and a
   whole-desk collision check with the finger hovering 3 mm off the glass.
3. Plug / unplug and dock poses of the gripper.
4. What the eyes see: rays from both cameras to the screen grid, blocked by the holder or the parked operator.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import trimesh

from ..model import params as P
from . import build as Bd
from . import kin as K
from . import params as D

CLEAR = 0.3            # mm: closest allowed approach (the cheeks run 0.5 mm off the link walls by design)
RATED_NM = D.SERVO.rated_kgcm * 0.0981
STALL_NM = D.SERVO.stall_kgcm * 0.0981


def _group(items: Sequence["Bd.Item"], names: Sequence[str]) -> trimesh.Trimesh:
    ms = []
    for it in items:
        if it.name in names:
            m = it.mesh.copy()
            m.apply_transform(it.T)
            ms.append(m)
    return trimesh.util.concatenate(ms)


def _case_items(which: str, q) -> List["Bd.Item"]:
    """Arm items with horn-less servo cases (horns touch the fork cheeks by design)."""
    it = Bd.arm_items(which, q, np.eye(4), with_payload=False)
    for x in it:
        if x.name.startswith("servo_") and x.name != "servo_grip":
            x.mesh = Bd.servo_mesh(horn=False)
    return it


PROX = {2: ["base_foot", "servo_J1", "shoulder", "shoulder_lid", "servo_J2"],
        3: ["upper_arm", "upper_arm_lid", "servo_upper_arm"],
        4: ["forearm", "forearm_lid", "servo_forearm"]}
DIST = {2: ["upper_arm", "upper_arm_lid", "servo_upper_arm", "cap"],
        3: ["forearm", "forearm_lid", "servo_forearm", "cap"],
        4: ["wrist", "wrist_lid", "servo_J5", "cap", "clamp_rail", "clamp_jaw", "tool_body", "finger", "nib", "grip_jaw"]}


def joint_rom(which: str = "holder") -> Dict[int, Tuple[float, float]]:
    """Collision-free range of J2, J3, J4 (deg), each swept with the other joints at a neutral pose."""
    out = {}
    base_q = {2: [0, 90, 0, 0, 0], 3: [0, 0, 0, 0, 0], 4: [0, 0, 0, 0, 0]}
    for j in (2, 3, 4):
        lims = []
        for sgn in (1, -1):
            last = None
            for a in range(0, 200):
                q = np.radians(base_q[j])
                q[j - 1] += math.radians(sgn * a)
                items = _case_items(which, q)
                # caps of the joint's own fork belong to the distal side; caps of other joints are left out
                d_items = [x for x in items if x.name in DIST[j] and (x.name != "cap" or _cap_joint(x, items) == j)]
                p_items = [x for x in items if x.name in PROX[j]]
                cm = trimesh.collision.CollisionManager()
                cm.add_object("p", _group(p_items, PROX[j]))
                dmin = cm.min_distance_single(_group(d_items, DIST[j]))
                if dmin < CLEAR:
                    break
                last = sgn * a + (90 if j == 2 else 0)
            lims.append(last)
        out[j] = (min(lims), max(lims))
    return out


def _cap_joint(cap, items) -> int:
    """Which joint (2, 3, 4) a cap item sits on, from its position along the chain."""
    caps = [id(x) for x in items if x.name == "cap"]
    return 2 + caps.index(id(cap)) // 2


def desk_collisions(items: Sequence["Bd.Item"], skip_pairs=()) -> List[Tuple[str, str, float]]:
    """Closest approach between the operator arm and everything else (holder arm, phone, desk) and between the
    holder arm and the desk. Returns pairs closer than CLEAR."""
    groups: Dict[str, List[trimesh.Trimesh]] = {}
    for it in items:
        if it.name in ("base_foot", "servo_J1"):            # bolted to the plate
            continue
        m = it.mesh.copy()
        m.apply_transform(it.T)
        key = it.group if it.group in ("operator", "phone", "cable") else ("holder" if it.group == "holder" else "desk")
        groups.setdefault(key, []).append(m)
    cm = {k: trimesh.util.concatenate(v) for k, v in groups.items()}
    bad = []
    for a, b in (("operator", "holder"), ("operator", "phone"), ("operator", "desk"), ("holder", "desk")):
        if (a, b) in skip_pairs or a not in cm or b not in cm:
            continue
        m = trimesh.collision.CollisionManager()
        m.add_object(b, cm[b])
        d = m.min_distance_single(cm[a])
        if d < CLEAR:
            bad.append((a, b, round(float(d), 2)))
    return bad


def main() -> dict:
    res: dict = {"servo_rated_Nm": round(RATED_NM, 3), "servo_stall_Nm": round(STALL_NM, 3)}
    rom = joint_rom("holder")
    rom_op = joint_rom("operator")
    res["joint_range_deg"] = {f"J{j}": {"holder": rom[j], "operator": rom_op[j]} for j in rom}
    res["joint_limits_used_deg"] = {f"J{i + 1}": list(l) for i, l in enumerate(D.ARM.lim)}
    for j in (2, 3, 4):
        lo, hi = D.ARM.lim[j - 1]
        for r in (rom[j], rom_op[j]):
            assert r[0] is not None and r[1] is not None
            if lo < r[0] or hi > r[1]:
                res.setdefault("limit_outside_rom", []).append(f"J{j}: limits {lo}..{hi} vs collision-free {r[0]}..{r[1]}")
    # hold pose
    qh, Tp = Bd.hold_pose()
    th = K.gravity_torques(qh, D.MASS["clamp"] + D.MASS["phone"], [D.SCREEN_X - 6, 0, 0], "holder")
    res["hold"] = {"q_deg": [round(math.degrees(x), 1) for x in qh], "ok": K.within_limits(qh) is None,
                   "torque_Nm_J2_J4": [round(float(x), 3) for x in th],
                   "torque_vs_rated": round(float(np.abs(th).max() / RATED_NM), 2)}
    # tap grid
    n, yp, xp, c = Tp[:3, 2], Tp[:3, 1], Tp[:3, 0], Tp[:3, 3]
    sw, sh = P.PHONE.screen
    T_ = D.TOOL
    pts, fails, tilts, torques, coll = [], [], [], [], []
    for i in np.linspace(-sw / 2 + 4, sw / 2 - 4, 5):
        for j in np.linspace(-sh / 2 + 4, sh / 2 - 4, 9):
            p = c + xp * i + yp * j
            r = Bd.operator_q(p + n * 3.0, -n, [T_.tip_x, 0, 0], yp)        # hovering 3 mm off the glass
            pts.append((round(float(i), 1), round(float(j), 1)))
            tilts.append(r.tilt_err)
            if not r.ok:
                fails.append({"at_mm": pts[-1], "why": r.why})
                continue
            torques.append(np.abs(K.gravity_torques(r.q, D.MASS["tool"] + D.MASS["grip_servo"], [40, 0, -12], "op")).max())
            if abs(i) > sw / 2 - 5 and abs(j) > sh / 2 - 5 or (i == 0 and abs(j) < 1):
                items = [x for x in Bd.desk_items("rest") if x.group != "operator"] + Bd.arm_items("operator", r.q, K.base_T("operator"))
                bad = desk_collisions(items)
                if bad:
                    coll.append({"at_mm": pts[-1], "pairs": bad})
    res["tap_grid"] = {"points": len(pts), "unreachable": fails, "tilt_max_deg": round(max(tilts), 1),
                       "tilt_mean_deg": round(float(np.mean(tilts)), 1),
                       "torque_max_Nm": round(float(max(torques)), 3) if torques else None,
                       "collisions_at_corners_and_centre": coll}
    # plug and dock
    Hh = Bd.port_frame(Tp) @ K.tr(0, 0, -6.0)
    out = {}
    for nm, ho in (("plug_pre", 12.0), ("plug_seated", 0.0)):
        r = Bd.grip_head_q(Bd.port_frame(Tp) @ K.tr(0, 0, -ho))
        out[nm] = {"ok": r.ok, "why": r.why, "tilt_deg": round(r.tilt_err, 1), "q_deg": [round(math.degrees(x), 1) for x in r.q]}
    r = Bd.grip_head_q(Bd.dock_frame())
    out["dock_pick"] = {"ok": r.ok, "why": r.why, "tilt_deg": round(r.tilt_err, 1), "q_deg": [round(math.degrees(x), 1) for x in r.q]}
    # the gripper at the port and at the dock: nothing of the operator may touch the holder, the phone or the desk
    for nm, scene, ho in (("collisions_head_12mm_out", "plug", 12.0), ("collisions_head_seated", "plug", 0.0),
                          ("collisions_dock_pick", "dock", 0.0)):
        items = Bd.desk_items(scene, head_out=ho)
        out[nm] = desk_collisions([x for x in items if x.group != "cable"])
    res["cable"] = out
    # eyes: rays to the screen grid, blocked by anything but the phone screen itself
    items = Bd.desk_items("rest")
    ms = []
    for it in items:
        if it.name in ("screen", "phone", "bumper") or it.name.startswith("eye_housing"):
            continue
        m = it.mesh.copy()
        m.apply_transform(it.T)
        ms.append(m)
    occ = trimesh.util.concatenate(ms)
    Te = Bd.eye_T()
    eyes = [(Te @ np.array([40.0, s * P.EYES.ipd / 2, 0, 1]))[:3] for s in (1, -1)]
    blocked = 0
    total = 0
    angles = []
    for i in np.linspace(-sw / 2 + 4, sw / 2 - 4, 5):
        for j in np.linspace(-sh / 2 + 4, sh / 2 - 4, 9):
            p = c + xp * i + yp * j + n * 0.5
            for e in eyes:
                d = p - e
                L = np.linalg.norm(d)
                hits = occ.ray.intersects_location([e], [d / L])[0]
                total += 1
                if len(hits) and np.min(np.linalg.norm(hits - e, axis=1)) < L - 1.0:
                    blocked += 1
                angles.append(math.degrees(math.acos(float(-d @ n / L))))
    res["eyes"] = {"rays": total, "blocked": blocked, "view_angle_from_normal_deg": [round(min(angles), 1), round(max(angles), 1)],
                   "distance_mm": round(float(np.linalg.norm(c - eyes[0])), 0)}
    os.makedirs(Bd.OUT, exist_ok=True)
    with open(os.path.join(Bd.OUT, "analysis.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
