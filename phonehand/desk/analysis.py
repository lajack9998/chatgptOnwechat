"""Engineering checks of the desk edition -> out/desk/analysis.json (and a printed summary).

    python -m phonehand.desk.build --fast && python -m phonehand.desk.analysis

1. Joint range of J2..J4 from the CAD meshes: each joint is swept in 1 deg steps until the two sides come
   closer than CLEAR mm (servo cases included; the horn faces touch the cheeks by design and are left out).
2. Hold pose of the holder arm and every tap point of a 5 x 9 grid on the screen for the operator arm: joint
   limits, tilt error of the touch, gravity torque of J2..J4 against the servo rating, and a whole-desk
   collision check at every grid point with the fingertip hovering 3 mm off the glass.
3. The operator's human hand: mass, tap point, pinch point and gap, pinch force from the two index loops,
   servo travel, collisions between its own parts in every hand pose.
4. Plug / unplug and dock poses of the thumb-index pinch on the cable's sleeve flag.
5. What the eyes see: rays from both cameras to the screen grid, blocked by the holder or the parked operator.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import trimesh

from ..model import params as P
from ..model.charger import HEAD_FACE_D as CH_HEAD_FACE
from . import build as Bd
from . import kin as K
from . import params as D
from .near import nearest

CLEAR = 0.3            # mm: closest allowed approach (the cheeks run 0.5 mm off the link walls by design)
RATED_NM = D.SERVO.rated_kgcm * 0.0981
STALL_NM = D.SERVO.stall_kgcm * 0.0981


def _case_items(which: str, q) -> List["Bd.Item"]:
    """Arm items with horn-less servo cases (horns touch the fork cheeks by design)."""
    it = Bd.arm_items(which, q, np.eye(4), with_payload=False)
    for x in it:
        if x.name.startswith("servo_") and not x.name.startswith("servo_index"):
            x.mesh = Bd.servo_mesh(horn=False)
    return it


PROX = {2: ["base_foot", "base_pad", "servo_J1", "shoulder", "shoulder_lid", "servo_J2"],
        3: ["upper_arm", "upper_arm_lid", "servo_upper_arm"],
        4: ["forearm", "forearm_lid", "servo_forearm"]}
DIST = {2: ["upper_arm", "upper_arm_lid", "servo_upper_arm", "cap"],
        3: ["forearm", "forearm_lid", "servo_forearm", "cap"],
        4: ["wrist", "wrist_lid", "servo_J5", "cap", "clamp_rail", "clamp_jaw"] + list(Bd.HAND_NAMES)}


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
                if nearest([(x.mesh, x.T) for x in p_items], [(x.mesh, x.T) for x in d_items], CLEAR) < CLEAR:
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
    """Closest approach between the operator arm and everything else (holder arm, phone, desk), between the
    holder arm and the desk, and between the cable head + its sleeve and everything but the two fingertip pads
    (which squeeze the sleeve's flag on purpose: see grip_contact; the fingertips' printed cores are checked).
    The drawn cable itself is schematic and left out.  Returns pairs closer than CLEAR."""
    cm: Dict[str, List[Tuple[trimesh.Trimesh, np.ndarray]]] = {}
    for it in items:
        if it.name in ("base_foot", "base_pad", "servo_J1", "cable"):    # bolted to the plate / schematic drape
            continue
        m = (it.mesh, it.T)
        key = it.group if it.group in ("operator", "phone", "cable") else ("holder" if it.group == "holder" else "desk")
        cm.setdefault(key, []).append(m)
        if key == "operator" and it.name not in ("index_pad", "thumb_pad"):
            cm.setdefault("operator_body", []).append(m)
    bad = []
    for a, b in (("operator", "holder"), ("operator", "phone"), ("operator", "desk"), ("holder", "desk"),
                 ("cable", "holder"), ("cable", "phone"), ("cable", "desk"), ("cable", "operator_body")):
        if (a, b) in skip_pairs or a not in cm or b not in cm:
            continue
        d = nearest(cm[a], cm[b], CLEAR)
        if d < CLEAR:
            bad.append((a, b, round(float(d), 2)))
    return bad


def grip_contact(items: Sequence["Bd.Item"], H: np.ndarray, step: float = 0.25) -> dict:
    """Where each fingertip pad presses on the sleeve's flag: points on both flag faces, 0.25 mm inside the
    flag, that lie inside a pad.  Per side: contact area (mm2) and its centre (head frame), how far the centre
    is inside the flag's nearest edge (the fingertips may overhang the edge, like a fingertip on a card); the
    offset between the two centres (a large offset twists the flag instead of pinching it); the gap from every
    rigid part of the hand to the sleeve (only the soft pads may touch it)."""
    S = D.SLEEVE
    ys = np.arange(S.flag_y[0], S.flag_y[1] + 1e-6, step)
    zs = np.arange(S.flag_z[0], S.flag_z[1] + 1e-6, step)
    Y, Z = np.meshgrid(ys, zs)
    pads, cores = [], []
    for it in items:
        if it.group == "operator" and it.name not in ("tendon", "base_foot"):
            m = it.mesh.copy()
            m.apply_transform(it.T)
            (pads if it.name in ("index_pad", "thumb_pad") else cores).append(m)
    sl = [x for x in items if x.name == "sleeve"][0]
    slm = sl.mesh.copy()
    slm.apply_transform(sl.T)
    cmm = trimesh.collision.CollisionManager()
    cmm.add_object("sleeve", slm)
    core_gap = float(cmm.min_distance_single(trimesh.util.concatenate(cores)))
    out = {}
    cents = []
    for side, x in (("+x", S.t / 2 - 0.25), ("-x", -S.t / 2 + 0.25)):
        P_ = np.column_stack([np.full(Y.size, x), Y.ravel(), Z.ravel(), np.ones(Y.size)])
        W = (H @ P_.T).T[:, :3]
        inside = np.zeros(len(W), bool)
        for m in pads:
            inside |= m.contains(W)
        a = float(inside.sum() * step * step)
        c = P_[inside, 1:3].mean(axis=0) if inside.any() else np.array([np.nan, np.nan])
        cents.append(c)
        edge = None
        if inside.any():
            edge = float(min(c[0] - S.flag_y[0], S.flag_y[1] - c[0], c[1] - S.flag_z[0], S.flag_z[1] - c[1]))
        out[side] = {"area_mm2": round(a, 1), "centre_yz_mm": [round(float(v), 1) for v in c],
                     "centre_inside_flag_edge_mm": None if edge is None else round(edge, 1)}
    out["centre_offset_mm"] = round(float(np.linalg.norm(cents[0] - cents[1])), 1)
    out["rigid_parts_to_sleeve_mm"] = round(core_gap, 2)
    out["ok"] = bool(min(out["+x"]["area_mm2"], out["-x"]["area_mm2"]) >= GRIP_AREA_MIN and out["centre_offset_mm"] <= 3.0
                     and core_gap >= 0.2
                     and min(out["+x"]["centre_inside_flag_edge_mm"] or -1, out["-x"]["centre_inside_flag_edge_mm"] or -1) >= 3.0)
    return out


GRIP_AREA_MIN = 15.0      # mm2 per pad: a fingertip pad squeezed ~0.9 mm onto a flat (a person's ~20-40 mm2 at 1-3 N)
MU_PAD = 0.8              # silicone skin on the TPU flag (dry); measure on the built hand (docs/TOUCH.md)


def pinch_force() -> dict:
    """Largest squeeze of the index pad on the flag along the pinch axis (the thumb is fixed: it reacts), from
    the two index loops at the servo's continuous rating and at stall: J^T F = tau, the PIP loop driving PIP and
    DIP through the coupling.  The flag needs F >= SF * (breakaway pull) / (2 mu) to come off the port."""
    from . import hand as HD
    G = np.linalg.inv(HD.palm_in_flange()) @ Bd.pinch_frame()
    n = -G[:3, 2]                                   # the index pushes toward the thumb
    p = G[:3, 3]
    mcp, pip = HD.POSES["pinch"]
    F = HD.index_frames(mcp, pip)
    ax = [F[1][:3, 1], F[2][:3, 1], F[3][:3, 1]]    # flexion axes (y) of MCP, PIP, DIP
    org = [F[1][:3, 3], F[2][:3, 3], F[3][:3, 3]]
    # moment arm of a unit force along n about each joint: positive when it resists flexion
    m = [float(np.cross(p - o, n) @ a) / 1000.0 for o, a in zip(org, ax)]
    ratio = HD.FK.ratio
    out = {}
    for nm, kgcm in (("rated", P.SCS0009.rated_kgcm), ("stall", P.SCS0009.stall_kgcm)):
        T = kgcm * 0.0981 / (HD.SPOOL_R / 1000.0)               # tendon tension (N)
        tau_mcp = T * HD.INDEX.joints[0].r_tendon / 1000.0
        tau_pip = T * HD.INDEX.joints[1].r_tendon / 1000.0      # PIP loop: work = tau (dpip); DIP via coupling
        f_mcp = tau_mcp / abs(m[0]) if abs(m[0]) > 1e-9 else float("inf")
        f_pip = tau_pip / abs(m[1] + ratio * m[2]) if abs(m[1] + ratio * m[2]) > 1e-9 else float("inf")
        out[nm] = {"tension_N": round(T, 1), "force_N": round(min(f_mcp, f_pip), 2),
                   "limited_by": "MCP loop" if f_mcp < f_pip else "PIP loop"}
    need = 1.5 * 3.0 / (2 * MU_PAD)
    out["needed_N"] = round(need, 2)
    out["needed_for"] = "1.5 x the 3 N magnet breakaway, two pads, mu 0.8"
    out["ok_at_rated"] = bool(out["rated"]["force_N"] >= need)
    out["ok_at_stall"] = bool(out["stall"]["force_N"] >= need)
    return out


OVERLAP_TOL = 0.5          # mm3: tessellation noise of two curved faces 0.2 mm apart


def _overlap_mm3(a: trimesh.Trimesh, b: trimesh.Trimesh) -> float:
    import manifold3d as mf

    def man(m):
        return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                   tri_verts=np.asarray(m.faces, np.uint32)))
    return float((man(a) ^ man(b)).volume())


def hand_self_check(pose: str) -> List[Tuple[str, str, float]]:
    """Parts of the hand that come closer than 0.1 mm in a pose (joint gaps are 0.3 mm, pocket clearances
    0.2 mm by design): palm vs fingers, thumb, servos, spools; finger segments vs each other and the thumb.
    Pairs that touch by design (pinned joints, servo on its spool, hub in the palm) are checked for overlap
    volume instead (reported with a negative value, mm3)."""
    items = [x for x in Bd.hand_items(np.eye(4), pose) if x.name != "tendon"]
    groups: Dict[str, List[trimesh.Trimesh]] = {}
    alias = {"palm_dorsal": "palm", "palm_palmar": "palm", "wrist_hub": "hub", "index_pad": "index_distal", "index_nail": "index_distal",
             "thumb_pad": "thumb_distal", "thumb_nail": "thumb_distal"}
    for it in items:
        m = it.mesh.copy()
        m.apply_transform(it.T)
        k = alias.get(it.name, it.name)
        if it.name in ("spool",):
            k = "spool_%d" % sum(1 for g in groups if g.startswith("spool_"))
        groups.setdefault(k, []).append(m)
    cm = {k: trimesh.util.concatenate(v) for k, v in groups.items()}
    # parts that touch by design: pinned joints (tongue in fork) and the servo on its spool
    touching = {("palm", "index_yoke"), ("index_yoke", "index_proximal"), ("index_proximal", "index_middle"),
                ("index_middle", "index_distal"), ("palm", "thumb"), ("thumb", "thumb_distal"),
                ("servo_index_mcp", "spool_0"), ("servo_index_pip", "spool_1"), ("palm", "hub")}
    bad = []
    keys = sorted(cm)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if (a, b) in touching or (b, a) in touching:
                # pinned / seated pairs sit 0.2-0.3 mm apart by design, so they may come closer than 0.1 mm
                # but must not interpenetrate (once the CMC bridge filled the thumb tongue's slot: ~960 mm3)
                v = _overlap_mm3(cm[a], cm[b])
                if v > OVERLAP_TOL:
                    bad.append((a, b, -round(v, 1)))
                continue
            m = trimesh.collision.CollisionManager()
            m.add_object(b, cm[b])
            d = float(m.min_distance_single(cm[a]))
            if d < 0.1:
                bad.append((a, b, round(d, 2)))
    return bad


DRIVER_R = 1.5          # screwdriver shaft for M2 (PH0 / 1.5 mm hex key in a 3 mm shaft), mm
DRIVER_L = 80.0


def screw_sites_palm() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Every screw driven with the hand assembled (palm frame): (name, head seat point, direction the driver
    comes from).  The hub's 4 horn screws go in before the palm is on, so they are not listed."""
    from . import hand_cad as HC
    out = []
    for (x, y) in HC.screw_sites():
        if (x, y) in HC.SCREWS_FROM_DORSAL:
            out.append((f"shell({x:.0f},{y:.0f}) from dorsal", np.array([x, y, HC.SPLIT_Z + 3.0]), np.array([0, 0, 1.0])))
        else:
            out.append((f"shell({x:.0f},{y:.0f}) from palmar", np.array([x, y, HC.SPLIT_Z - 3.0]), np.array([0, 0, -1.0])))
    for a in HC.HUB_SCREW_ANGLES:
        u = HC._hub_dir(a)
        out.append((f"hub radial {a:.0f} deg", np.array([HC._hub_axis_x(), 0, 0]) + (HC.BOSS_R - 2.2) * u, u))
    return out


def spool_walls() -> dict:
    """Walls round the spool's line-anchor chord holes (desk/hand_cad.spool), from the design dimensions: hole to
    hub skin at the spot face (the thinnest place: the skin curves away from the hole there), hole to the rim of
    the spline bore, hole to the horn-screw hole.  Each must be >= 0.8 mm (FDM PA12-CF at 0.08 mm layers).  On the
    spool's mesh: the material over each hole's -z end, where the line turns into it (rays up from inside the
    hole, across its width, over the first 1.2 mm), and the knot pocket's room round the hole axis."""
    import math as _m
    import trimesh as _tm
    from . import hand_cad as HC
    s = HC.SPOOL
    x, y, r = HC.SPOOL_ANCHOR_X, HC.SPOOL_ANCHOR_Y, HC.SPOOL_ANCHOR_R
    skin = _m.sqrt(s["hub_r"] ** 2 - HC.SPOOL_SPOT_Z ** 2) - (x + r)
    bore_top = s["bottom"] + 3.5
    bore = _m.hypot(x - 2.3, y - bore_top) - r
    horn = x - r - 1.15
    w = {"to_skin_mm": round(skin, 2), "to_spline_bore_mm": round(bore, 2), "to_horn_screw_mm": round(horn, 2)}
    m = Bd.part_mesh("desk_spool")
    back = []
    ts = np.arange(0.0, 3.0, 0.01)
    for sx in (x, -x):
        for dx in (-0.3, 0.0, 0.3):
            for z in np.arange(-HC.SPOOL_SPOT_Z + 0.02, -HC.SPOOL_SPOT_Z + 1.2, 0.1):
                pts = np.column_stack([np.full_like(ts, sx + dx), y + ts, np.full_like(ts, z)])
                inside = m.contains(pts)
                if inside.any():                              # first solid run straight above the hole
                    i0 = int(np.argmax(inside))
                    run = np.argmin(inside[i0:]) if not inside[i0:].all() else len(ts) - i0
                    back.append(float(run * 0.01))
    w["bend_backing_mm"] = round(min(back), 2) if back else None
    yf0 = HC.HD.SPOOL_STACK - s["groove_w"] / 2 - s["flange_t"]
    w["knot_room_mm"] = {"down": round(y - HC.SPOOL_POCKET[0], 2), "up": round(yf0 - y, 2),
                         "inward": round(x - HC.SPOOL_POCKET[1], 2)}
    w["ok"] = bool(min(skin, bore, horn) >= 0.8 and back and min(back) >= 0.8)
    return w


def screw_access(pose: str = "rest") -> List[Tuple[str, str, float]]:
    """Driver reach to every screw of the assembled hand: a DRIVER_R shaft from the head seat out along the
    screw axis for DRIVER_L must not touch any part (the counterbores are 4.2 mm, the shaft 3 mm).  Returns the
    blocked screws with the part in the way and the distance from the seat where it is hit."""
    items = [x for x in Bd.hand_items(np.eye(4), pose) if x.name != "tendon"]
    Pm = next(x.T for x in items if x.name == "palm_dorsal")
    cm = trimesh.collision.CollisionManager()
    for k, it in enumerate(items):
        m = it.mesh.copy()
        m.apply_transform(it.T)
        cm.add_object(f"{it.name}#{k}", m)
    bad = []
    for name, p, u in screw_sites_palm():
        pw = (Pm @ np.r_[p, 1.0])[:3]
        uw = Pm[:3, :3] @ u
        a = pw + 0.6 * uw
        cyl = trimesh.creation.cylinder(radius=DRIVER_R, segment=[a, a + DRIVER_L * uw], sections=24)
        hit, names = cm.in_collision_single(cyl, return_names=True)
        if hit:
            bad.append((name, sorted(n.split("#")[0] for n in names)[0], round(float(len(names)), 0)))
    return bad


RESIDUAL_AT_PEEL = 0.30   # magnet pull left with the head tipped PEEL_DEG about its face edge (far edge 3.4 mm off,
                          # mean gap ~1.7 mm on an 8 mm disc magnet): an estimate - measure it on the built cable


def unplug_check(Tp: np.ndarray) -> dict:
    """Unplugging the way a person takes a magnetic plug off: tip it, then lift it away.
    1. Peel: the index pad pushes the flag along its normal at the pinch point until the head tips about the
       thumb-side edge of its magnet face (build.peel_frame): F = breakaway x face radius / pinch height above
       the face.  The push goes into the index pad (no friction), so it is held by the index's own squeeze.
    2. Lift: with the head tipped PEEL_DEG the magnet holds only RESIDUAL_AT_PEEL of the breakaway; the pads'
       friction (2 mu F_pinch) must carry that + the cable's weight along the head axis.
    The arm pose with the head tipped is checked (same grasp), and the joint torques at the push."""
    S = D.SLEEVE
    lever = abs(S.pinch[2])
    F_push = 3.0 * (CH_HEAD_FACE / 2) / lever
    pf = pinch_force()
    need_lift = RESIDUAL_AT_PEEL * 3.0 + D.MASS["cable_pull"] * 9.81e-3
    hold = {k: round(2 * MU_PAD * pf[k]["force_N"], 2) for k in ("rated", "stall")}
    rho = math.radians(Bd.grip_head_q(Bd.port_frame(Tp), return_frame=True)[1]["rho_deg"])
    Hp = Bd.peel_frame(Bd.port_frame(Tp), rho)
    r = Bd.grip_head_q(Hp, rho=0.0)
    out = {"push_N": round(F_push, 2), "push_through": "index pad (compression), held by the index's squeeze",
           "push_safety": {"rated": round(pf["rated"]["force_N"] / F_push, 2), "stall": round(pf["stall"]["force_N"] / F_push, 2)},
           "peel_deg": Bd.PEEL_DEG, "peel_pose": {"ok": r.ok, "why": r.why, "tilt_deg": round(r.tilt_err, 2)},
           "lift_needs_N": round(need_lift, 2), "pads_hold_N": hold,
           "lift_safety_at_rated": round(hold["rated"] / need_lift, 2),
           "straight_pull_hold_at_rated_N": hold["rated"], "straight_pull_needs_N": 3.0}
    if r.ok:
        mp, cp = Bd.hand_mass_com("pinch")
        Bi = np.linalg.inv(K.base_T("operator"))
        Hs = Bd.port_frame(Tp) @ K.rotz(rho)
        F = Bi[:3, :3] @ (Hs[:3, 0] * Bd.GRASP[0] * F_push)        # the flag pushes back on the index (+x)
        tg = K.gravity_torques(r.q, mp, cp, "operator")
        tf = force_torques(r.q, F, Bd.pinch_frame()[:3, 3], "operator")
        out["torque_Nm_J2_J4"] = [round(float(x), 3) for x in tg + tf]
        out["torque_vs_rated"] = round(float(np.abs(tg + tf).max() / RATED_NM), 2)
    out["ok"] = bool(r.ok and r.tilt_err < 1.5 and out["push_safety"]["rated"] >= 1.2 and out["lift_safety_at_rated"] >= 1.5
                     and out.get("torque_vs_rated", 9) <= 1.0)
    return out


def force_torques(q, F_N: np.ndarray, p_flange: Sequence[float], which: str) -> np.ndarray:
    """Torque (N.m) about J2..J4 from a force F_N (arm frame, N) applied at p_flange (flange frame, mm)."""
    Fk = K.fk(q)
    p = (Fk[4] @ np.r_[p_flange, 1.0])[:3]
    return np.array([float(np.cross((p - Fk[j][:3, 3]) / 1000.0, F_N) @ Fk[j][:3, 1]) for j in (1, 2, 3)])


def holder_envelope(n: int = 400, seed: int = 0) -> dict:
    """Gravity torque of the holder over the poses its hand-like motion uses: the screen centre within +-60 mm
    of the hold point and the screen tilted 30 +- 20 deg, turned +-20 deg; and, for comparison, the phone held
    straight out at the arm's full horizontal reach (the controller keeps the phone inside the envelope)."""
    rng = np.random.default_rng(seed)
    B = K.base_T("holder")
    Bi = np.linalg.inv(B)
    pay = D.MASS["clamp"] + D.MASS["phone"]
    tmax, over, nok = 0.0, 0, 0
    for _ in range(n):
        c = np.array(D.DESK.hold_screen) + rng.uniform(-60, 60, 3)
        t = math.radians(D.DESK.hold_tilt + rng.uniform(-20, 20))
        y = math.radians(rng.uniform(-20, 20))
        nrm = np.array([math.cos(t) * math.cos(y), math.cos(t) * math.sin(y), math.sin(t)])
        yp = np.array([-math.sin(t) * math.cos(y), -math.sin(t) * math.sin(y), math.cos(t)])
        r = K.ik((Bi @ np.r_[c, 1])[:3], Bi[:3, :3] @ nrm, [D.SCREEN_X, 0, 0], up_hint=Bi[:3, :3] @ yp)
        if not r.ok or r.tilt_err > 8.0:
            continue
        nok += 1
        tq = float(np.abs(K.gravity_torques(r.q, pay, [D.SCREEN_X - 6, 0, 0], "holder")).max())
        tmax = max(tmax, tq)
        over += tq > RATED_NM
    reach = np.radians([0, 0, 0, 0, 0])
    t_reach = float(np.abs(K.gravity_torques(reach, pay, [D.SCREEN_X - 6, 0, 0], "holder")).max())
    return {"poses": nok, "torque_max_Nm": round(tmax, 3), "max_vs_rated": round(tmax / RATED_NM, 2),
            "poses_over_rated": over, "full_horizontal_reach_Nm": round(t_reach, 3),
            "full_reach_vs_rated": round(t_reach / RATED_NM, 2)}


def _tap_grid(rows: Sequence[float]) -> List[dict]:
    """Every tap point in these columns of the grid: pose, tilt, gravity torque, whole-desk collisions."""
    qh, Tp = Bd.hold_pose()
    n, yp, xp, c = Tp[:3, 2], Tp[:3, 1], Tp[:3, 0], Tp[:3, 3]
    sh = P.PHONE.screen[1]
    m_hand, com_hand = Bd.hand_mass_com("tap")
    static_tap = [x for x in Bd.desk_items("rest") if x.group != "operator"]
    out = []
    for i in rows:
        for j in np.linspace(-sh / 2 + 4, sh / 2 - 4, 9):
            p = c + xp * i + yp * j
            r = Bd.tap_q(p, n, yp, hover=3.0)                               # hovering 3 mm off the glass
            d = {"at": (round(float(i), 1), round(float(j), 1)), "tilt": r.tilt_err, "ok": r.ok, "why": r.why, "bad": []}
            if r.ok:
                d["torque"] = float(np.abs(K.gravity_torques(r.q, m_hand, com_hand, "op")).max())
                d["bad"] = desk_collisions(static_tap + Bd.arm_items("operator", r.q, K.base_T("operator")))
            out.append(d)
    return out


def _call(job: Tuple[str, tuple]):
    return globals()[job[0]](*job[1])


def main() -> dict:
    sw = P.PHONE.screen[0]
    cols = [float(x) for x in np.linspace(-sw / 2 + 4, sw / 2 - 4, 5)]
    with mp.get_context("spawn").Pool(3) as pool:        # the slow, independent parts side by side
        jobs = [pool.apply_async(_call, (j,)) for j in [("joint_rom", ("operator",)), ("joint_rom", ("holder",))]
                + [("_tap_grid", ([x],)) for x in cols] + [("holder_envelope", ())]]
        got = [j.get() for j in jobs]
    return _summary(got[1], got[0], [d for g in got[2:7] for d in g], got[7])


def _summary(rom: dict, rom_op: dict, grid: List[dict], envelope: dict) -> dict:
    res: dict = {"servo_rated_Nm": round(RATED_NM, 3), "servo_stall_Nm": round(STALL_NM, 3)}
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
    m_hand, com_hand = Bd.hand_mass_com("tap")
    res["hand"] = {"mass_g": round(m_hand, 1), "com_flange_mm": [round(float(v), 1) for v in com_hand],
                   "tap_point_flange_mm": [round(float(v), 1) for v in Bd.tap_point()],
                   "pinch_point_flange_mm": [round(float(v), 1) for v in Bd.pinch_frame()[:3, 3]],
                   "pinch_gap_mm": round(Bd.pinch_gap(), 2), "pinch_force": pinch_force(),
                   "servo_travel_deg": {k: [round(v[0], 1), round(v[1], 1)] for k, v in Bd.HD.servo_travel().items()},
                   "self_collisions": {ps: hand_self_check(ps) for ps in ("tap", "pinch", "open", "rest")},
                   "screw_access_blocked": {ps: screw_access(ps) for ps in ("rest", "pinch")},
                   "spool_walls": spool_walls()}
    pts, tilts = [d["at"] for d in grid], [d["tilt"] for d in grid]
    fails = [{"at_mm": d["at"], "why": d["why"]} for d in grid if not d["ok"]]
    torques = [d["torque"] for d in grid if d["ok"]]
    coll = [{"at_mm": d["at"], "pairs": d["bad"]} for d in grid if d["bad"]]
    res["tap_grid"] = {"points": len(pts), "unreachable": fails, "tilt_max_deg": round(max(tilts), 1),
                       "tilt_mean_deg": round(float(np.mean(tilts)), 1),
                       "torque_max_Nm": round(float(max(torques)), 3) if torques else None,
                       "collisions": coll}
    res["holder_envelope"] = envelope
    # plug and dock
    out = {"grasp_side_phi_deg": [Bd.GRASP[0], round(math.degrees(Bd.GRASP[1]), 1)]}
    for nm, ho in (("plug_pre", 12.0), ("plug_seated", 0.0)):
        Hh = Bd.port_frame(Tp) @ K.tr(0, 0, -ho)
        r, grasp = Bd.grip_head_q(Hh, return_frame=True)
        out[nm] = {"ok": r.ok, "why": r.why, "tilt_deg": round(r.tilt_err, 2), "q_deg": [round(math.degrees(x), 1) for x in r.q],
                   "head_turn_rho_deg": grasp["rho_deg"]}
    out["unplug"] = unplug_check(Tp)
    r, grasp = Bd.grip_head_q(Bd.dock_frame(), return_frame=True)
    out["dock_pick"] = {"ok": r.ok, "why": r.why, "tilt_deg": round(r.tilt_err, 2), "q_deg": [round(math.degrees(x), 1) for x in r.q],
                        "head_turn_rho_deg": grasp["rho_deg"]}
    S0 = Bd.C.dock_seat_T()
    S0[:3, 3] = 0
    sx, sy, sz = D.DESK.dock_seat
    worst = 0.0
    for dx in (-8, 0, 8):
        for dy in (-8, 0, 8):
            for dz in (-8, 0, 8):
                rr = Bd.grip_head_q(K.tr(sx + dx, sy + dy, sz + dz) @ S0)
                worst = max(worst, 99.0 if not rr.ok else rr.tilt_err)
    out["dock_pick"]["worst_tilt_within_8mm_deg"] = round(worst, 2)
    # the pinch at the port and at the dock: nothing of the operator may touch the holder, the phone or the
    # desk; the head + sleeve touch nothing but the two fingertip pads (seated / docked: checked 0.5 mm before the magnet face
    # lands, where it only touches the port / the steel disc)
    for nm, scene, ho, hp in (("collisions_head_12mm_out", "plug", 12.0, None), ("collisions_head_seated", "plug", 0.5, None),
                              ("collisions_hand_open_at_port", "plug", 0.5, "open"), ("collisions_peel", "peel", 0.5, None),
                              ("collisions_dock_pick", "dock", 0.5, None), ("collisions_hand_open_at_dock", "dock", 0.5, "open"),
                              ("collisions_dock_12mm_out", "dock", 12.0, None)):
        items = Bd.desk_items(scene, head_out=ho, hand_pose=hp)
        out[nm] = desk_collisions(items, skip_pairs=(("cable", "operator_body"),) if hp == "open" else ())
    for nm, scene in (("grip_on_flag_at_port", "plug"), ("grip_on_flag_at_dock", "dock")):
        H = Bd.port_frame(Tp) if scene == "plug" else Bd.dock_frame()
        H = H @ K.rotz(math.radians(Bd.grip_head_q(H, return_frame=True)[1]["rho_deg"]))
        out[nm] = grip_contact(Bd.desk_items(scene, head_out=0.0), H)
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
