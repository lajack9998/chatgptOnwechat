"""Build every PhoneHand part, export STEP + STL (right / left / common), assemble the workcell,
render images, write the BOM and the print table.

    python -m phonehand.cad.build            # full build into phonehand/out/
    python -m phonehand.cad.build --fast     # coarser tessellation, no STEP
    python -m phonehand.cad.drawings_1to1    # then: the 1:1 print drawings out/drawings_1to1.pdf (from out/step;
                                             # rerun after every full build, they are not part of it)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from functools import lru_cache
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cadquery as cq
import numpy as np
import trimesh

from ..model import params as P
from ..model import scene as SC
from ..model.kinematics import HandKin, HandPose, MIRROR, apply, rx, ry, rz, tr
from . import arm_parts as A
from . import hand_parts as H
from . import palm as PL
from ..cad_geometry import DEV_HORN_PHASE
from .lib import box, cyl_x, cyl_z, ellipse_loft, place

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")

DENSITY = {"PETG": 1.27, "PA12-CF": 1.15, "PLA": 1.24, "TPU-85A": 1.20, "TPU-95A": 1.21,
           "SILICONE-MAG": 1.45}     # Ecoflex 00-50 + 30 wt% NdFeB powder, cast (model/tactile.py)


@dataclass
class PartDef:
    name: str
    build: Callable[[], cq.Workplane]
    material: str
    qty: int                 # per instance (per arm / per hand / per system)
    group: str               # hand | arm | shoulders | head | phone
    chiral: bool             # True: separate right/left (mirrored) files
    settings: str = "0.16 mm layers, 4 walls, 30% gyroid"
    orient: str = "as modelled"
    fill: float = 0.55       # effective solid fraction for the mass estimate


def _thenar_cover() -> cq.Workplane:
    seg = P.THUMB.segments[0]
    j = H.cmc_joint_spec()
    jm = P.THUMB.joints[0]
    outer = ellipse_loft([(j.R + 2.0, seg.w0 + 8.0, seg.h0 + 7.0), (0.55 * seg.L, seg.w0 + 11.0, seg.h0 + 9.0),
                          (seg.L - jm.R - 2.0, seg.w1 + 6.0, seg.h1 + 5.0)])
    inner = H.body_mid(seg)
    c = outer.cut(inner).intersect(box(-1, seg.L, -40, 40, -40, 1.0))
    return c


def part_defs() -> List[PartDef]:
    d: List[PartDef] = []
    for f in P.FINGERS.values():
        for k, nm in enumerate(("proximal", "middle", "distal")):
            d.append(PartDef(f"{f.name}_{nm}", (lambda f=f, k=k: H.finger_segment(f, k).solid), "PETG", 1, "hand", True,
                             orient="on its side (lateral face down), tree supports under the fork discs"))
        d.append(PartDef(f"{f.name}_yoke", (lambda f=f: H.mcp_yoke(f)), "PA12-CF", 1, "hand", True,
                         orient="flat side down (y), no supports"))
        d.append(PartDef(f"{f.name}_pad", (lambda f=f: H.fingertip_pad(f.segments[2])), "SILICONE-MAG", 1, "hand", True,
                         settings="cast, not printed: magnetic silicone in the pad mold (docs/TOUCH.md)",
                         orient="-", fill=1.0))
        d.append(PartDef(f"{f.name}_pad_mold", (lambda f=f: H.fingertip_mold(f.segments[2], H.finger_segment(f, 2).solid)),
                         "PLA", 1, "tooling", True, settings="0.12 mm, 3 walls, 30%; sand the cavity, mold release",
                         orient="open top up", fill=0.5))
        d.append(PartDef(f"{f.name}_nail", (lambda f=f: H.nail_plate(f.segments[2])), "PLA", 1, "hand", True,
                         settings="0.08 mm, 100%", orient="flat face down", fill=1.0))
    for k, nm in enumerate(("metacarpal", "proximal", "distal")):
        d.append(PartDef(f"thumb_{nm}", (lambda k=k: H.thumb_segment(k).solid), "PETG", 1, "hand", True,
                         orient="on its side, tree supports under the fork discs"))
    d += [
        PartDef("thumb_cmc_yoke", H.cmc_yoke, "PA12-CF", 1, "hand", True, orient="flat side down (y)"),
        PartDef("thumb_pad", lambda: H.fingertip_pad(P.THUMB.segments[2]), "SILICONE-MAG", 1, "hand", True,
                settings="cast, not printed: magnetic silicone in the pad mold (docs/TOUCH.md)", orient="-", fill=1.0),
        PartDef("thumb_pad_mold", lambda: H.fingertip_mold(P.THUMB.segments[2], H.thumb_segment(2).solid), "PLA", 1, "tooling",
                True, settings="0.12 mm, 3 walls, 30%; sand the cavity, mold release", orient="open top up", fill=0.5),
        PartDef("thumb_nail", lambda: H.nail_plate(P.THUMB.segments[2]), "PLA", 1, "hand", True, settings="0.08 mm, 100%", fill=1.0),
        PartDef("thenar_cover", _thenar_cover, "TPU-85A", 1, "hand", True, settings="0.2 mm, 15% gyroid (soft)", fill=0.35),
        PartDef("palm_dorsal", lambda: _palm()[0], "PETG", 1, "hand", True, orient="split face down, tree supports in pockets",
                fill=0.35),
        PartDef("palm_palmar", lambda: _palm()[1], "PETG", 1, "hand", True, orient="split face down", fill=0.40),
        PartDef("sheath_stop_bar", PL.sheath_stop_bar, "PETG", 1, "hand", False, orient="flat (x) face down", fill=0.8),
        PartDef("abd_servo_strap", PL.abd_servo_strap, "PETG", 2, "hand", False, fill=1.0),
        PartDef("wrist_lug_radial", lambda: PL.wrist_palm_lug(1), "PA12-CF", 1, "hand", True,
                orient="arm side face down (y)", fill=0.8),
        PartDef("wrist_lug_ulnar", lambda: PL.wrist_palm_lug(-1), "PA12-CF", 1, "hand", True,
                orient="pulley face down (y)", fill=0.8),
        # the forearm parts are handed (the flexion stops, the deviation ear, the sheath-stop bars and the
        # covers' cut-outs are on one side): the left arm's are the mirror images
        PartDef("wrist_ring", A.wrist_ring, "PA12-CF", 1, "arm", True, orient="flat face down", fill=0.9),
        PartDef("forearm_wrist_fork", A.forearm_wrist_fork, "PA12-CF", 1, "arm", True, orient="flange face down", fill=0.6),
    ]
    fp = {}

    def forearm(n):
        if not fp:
            fp.update(A.forearm_parts())
        return fp[n]
    for n in ("forearm_tray_front", "forearm_tray_rear", "forearm_cover_front", "forearm_cover_rear"):
        d.append(PartDef(n, (lambda n=n: forearm(n)), "PETG", 1, "arm", True,
                         orient="open side up (tray) / outer face down (cover)", fill=0.35,
                         settings="0.24 mm layers, 3 walls, 20% gyroid"))
    d += [
        PartDef("forearm_deck", A.forearm_deck, "PETG", 1, "arm", True, orient="plate down, sheath-stop bars up (the label-plate pockets bridge 15 mm)",
                fill=0.6, settings="0.2 mm layers, 4 walls, 40% gyroid (inserts in the bars)"),
        PartDef("capstan", A.capstan, "PA12-CF", 13, "arm", False, orient="horn boss up (flat top down)", fill=0.9),
        PartDef("pushrod_horn", A.pushrod_horn, "PA12-CF", 1, "arm", False, settings="0.16 mm layers, 4 walls, 100% infill", orient="upside down vs the model (no overhangs that way)", fill=1.0),
        # both arms hang from identical powered 2-DOF shoulders (the holding arm is not on a fixed stand)
        PartDef("stand_base", A.stand_base, "PETG", 2, "shoulders", False, fill=0.35),
        PartDef("stand_column_left", lambda: A.stand_column(LEFT_COLUMN_H), "PETG", 1, "shoulders", False, fill=0.5),
        PartDef("stand_column_r", lambda: A.stand_column(RIGHT_COLUMN_H), "PETG", 1, "shoulders", False, fill=0.5),
        PartDef("shoulder_yaw_housing", A.shoulder_yaw_housing, "PETG", 2, "shoulders", False, orient="upside down vs the model: the large flat face on the bed", fill=0.5),
        PartDef("shoulder_turret", A.shoulder_turret, "PA12-CF", 2, "shoulders", False, fill=0.6),
        PartDef("shoulder_saddle", A.shoulder_saddle, "PA12-CF", 2, "shoulders", False, orient="upside down vs the model: the large flat face on the bed (as modelled it stands on one gear tooth / an edge)", fill=0.7),
        PartDef("roll_wedge", lambda: A.roll_wedge(SC.RIGHT_ROLL), "PETG", 1, "shoulders", False, fill=0.5),
        PartDef("roll_wedge_left", lambda: A.roll_wedge_left(SC.build_scene().left_cfg[5], SC.LEFT_FACE_Z), "PETG", 1,
                "shoulders", False, orient="saddle face down", fill=0.35),
        PartDef("pinion_yaw", A.yaw_pinion, "PA12-CF", 2, "shoulders", False, orient="gear face down", fill=1.0),
        PartDef("pinion_pitch", A.pitch_pinion, "PA12-CF", 2, "shoulders", False,
                orient="gear face down", fill=1.0),
        PartDef("yaw_retainer", A.yaw_retainer, "PA12-CF", 2, "shoulders", False, fill=1.0),
        PartDef("pitch_spacer_sector", lambda: A.pitch_spacer(A.PITCH_SPACERS["pitch_spacer_sector"]), "PA12-CF", 2,
                "shoulders", False, fill=1.0),
        PartDef("pitch_spacer_plain", lambda: A.pitch_spacer(A.PITCH_SPACERS["pitch_spacer_plain"]), "PA12-CF", 2,
                "shoulders", False, fill=1.0),
    ]
    eh = {}

    def eye(n):
        if not eh:
            eh.update(A.eye_housing())
        return eh[n]
    d += [
        PartDef("eye_housing_front", lambda: eye("eye_housing_front"), "PETG", 1, "head", False, orient="upside down vs the model: the large flat face on the bed", fill=0.5),
        PartDef("eye_housing_back", lambda: eye("eye_housing_back"), "PETG", 1, "head", False, orient="upside down vs the model: the large flat face on the bed", fill=0.5),
        PartDef("neck_yoke", A.neck_yoke, "PETG", 1, "head", False, fill=0.6),
        PartDef("neck_base", A.neck_base, "PETG", 1, "head", False, fill=0.6),
        PartDef("mast_base", A.mast_base, "PETG", 1, "head", False, fill=0.4),
        PartDef("phone_bumper", A.phone_bumper, "TPU-95A", 1, "phone", False, settings="0.16 mm, 100%", fill=1.0),
        PartDef("charger_sleeve", A.charger_sleeve, "TPU-95A", 1, "charging", False, settings="0.12 mm, 100%",
                orient="flag face on the bed", fill=1.0),
        PartDef("charger_dock", A.charger_dock, "PETG", 1, "charging", False, orient="base plate on the bed", fill=0.5),
    ]
    return d


RIGHT_COLUMN_H = round(SC.RIGHT_STAND[2] - 12.0 - A.SH_HOUSING_H - A.TURRET_AXIS_H, 1)
LEFT_COLUMN_H = round(SC.build_scene().left_cfg[2] - 12.0 - A.SH_HOUSING_H - A.TURRET_AXIS_H, 1)
_PALM_CACHE: Dict[str, cq.Workplane] = {}


def _palm():
    if not _PALM_CACHE:
        b = PL.palm_body()
        up, dn = PL.split(b)
        _PALM_CACHE["up"], _PALM_CACHE["dn"] = up, dn
    return _PALM_CACHE["up"], _PALM_CACHE["dn"]


# --------------------------------------------------------------------------- export
def to_mesh(wp: cq.Workplane, fine: bool = True) -> trimesh.Trimesh:
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    cq.exporters.export(wp, path, tolerance=0.02 if fine else 0.08, angularTolerance=0.1 if fine else 0.3)
    m = trimesh.load(path)
    os.remove(path)
    m.merge_vertices()
    return m


def mirror_mesh(m: trimesh.Trimesh) -> trimesh.Trimesh:
    mm = m.copy()
    mm.apply_transform(MIRROR)       # determinant -1: trimesh flips the winding to keep normals out
    if mm.volume < 0:
        mm.invert()
    return mm


def _build_part(job: Tuple[str, bool]) -> Tuple[str, dict]:
    """One part: solid, STL (both sides if chiral), STEP."""
    name, fast = job
    pd = next(p for p in part_defs() if p.name == name)
    t0 = time.time()
    wp = pd.build()
    sols = wp.solids().vals()
    valid = all(s.isValid() for s in sols)
    mesh = to_mesh(wp, fine=not fast)
    if pd.chiral:
        files = {"right": f"stl/right/{pd.name}.stl", "left": f"stl/left/{pd.name}.stl"}
        mesh.export(os.path.join(OUT, files["right"]))
        mirror_mesh(mesh).export(os.path.join(OUT, files["left"]))
    else:
        files = {"common": f"stl/common/{pd.name}.stl"}
        mesh.export(os.path.join(OUT, files["common"]))
    if not fast:
        cq.exporters.export(wp, os.path.join(OUT, "step", f"{pd.name}.step"))
        if pd.chiral:
            cq.exporters.export(wp.mirror("XZ"), os.path.join(OUT, "step", f"{pd.name}_left.step"))
    vol = sum(s.Volume() for s in sols)
    bb = mesh.bounds
    info = {
        "material": pd.material, "qty": pd.qty, "group": pd.group, "chiral": pd.chiral,
        "solids": len(sols), "valid": valid, "watertight": bool(mesh.is_watertight),
        "volume_mm3": round(vol, 1), "bbox_mm": [round(float(x), 1) for x in (bb[1] - bb[0])],
        "mass_g_est": round(vol / 1000.0 * DENSITY[pd.material] * pd.fill, 1),
        "settings": pd.settings, "orient": pd.orient, "files": files, "build_s": round(time.time() - t0, 1),
    }
    print(f"  {pd.name:24s} solids={len(sols)} valid={valid} wt={mesh.is_watertight} "
          f"bbox={info['bbox_mm']} {info['build_s']}s", flush=True)
    return name, info


def build_parts(fast: bool = False, only: Optional[List[str]] = None) -> Dict[str, dict]:
    os.makedirs(OUT, exist_ok=True)
    if not only:
        # full build: start from empty part folders so parts that were removed or renamed do not linger
        for sub in ("stl", "step"):
            shutil.rmtree(os.path.join(OUT, sub), ignore_errors=True)
    for sub in ("stl/right", "stl/left", "stl/common", "step"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    names = [pd.name for pd in part_defs() if not only or pd.name in only]
    if len(names) > 3:                            # a few parts at a time; the slow palm halves first
        with mp.get_context("spawn").Pool(3) as pool:
            order = sorted(names, key=lambda n: not n.startswith("palm"))
            done = dict(pool.imap_unordered(_build_part, [(n, fast) for n in order], chunksize=1))
    else:
        done = dict(_build_part((n, fast)) for n in names)
    info = {n: done[n] for n in names}
    pj = os.path.join(OUT, "parts.json")
    if only and os.path.exists(pj):
        # a partial rebuild updates the entries of the parts it built and keeps the others
        info = {**json.load(open(pj)), **info}
    with open(pj, "w") as f:
        json.dump(info, f, indent=1)
    return info


# --------------------------------------------------------------------------- assembly
def load(name: str, side: str = "common") -> trimesh.Trimesh:
    sub = side if side in ("right", "left") else "common"
    return trimesh.load(os.path.join(OUT, "stl", sub, f"{name}.stl"))


@lru_cache(maxsize=1)
def servo_mesh() -> trimesh.Trimesh:
    """The STS3215 with horn and plugs (cad/sts.py): z along the shaft, 0 at the horn face, case toward -x."""
    from .sts import servo
    return to_mesh(servo(), fine=False)


def phone_mesh() -> Tuple[trimesh.Trimesh, trimesh.Trimesh]:
    Wp, Hp, Tp = P.PHONE.body
    body = cq.Workplane("XY").rect(Wp, Hp).extrude(Tp).edges("|Z").fillet(P.PHONE.corner_r).edges(">Z or <Z").fillet(1.5)
    body = body.translate((0, 0, -Tp))
    sw, sh = P.PHONE.screen
    scr = cq.Workplane("XY").rect(sw, sh).extrude(0.2).edges("|Z").fillet(6.0).translate((0, 0, -0.05))
    return to_mesh(body, fine=False), to_mesh(scr, fine=False)


@dataclass
class Placed:
    mesh: trimesh.Trimesh
    color: Tuple[float, float, float]
    name: str
    group: str
    side: str = ""            # "left" / "right" for hand parts (names are shared by both hands)


def hand_items(side: str, hk: HandKin, pose: HandPose, palm_w: np.ndarray) -> List[Placed]:
    from .render import PALETTE
    out = []
    M = (lambda m: m) if side == "right" else (lambda m: m)  # files for the left side are already mirrored
    for nm in ("palm_dorsal", "palm_palmar"):
        m = load(nm, side).copy()
        m.apply_transform(palm_w)
        out.append(Placed(m, PALETTE["bone"] if nm == "palm_dorsal" else PALETTE["skin"], nm, "hand"))
    for nm in ("wrist_lug_radial", "wrist_lug_ulnar"):
        m = load(nm, side).copy()
        m.apply_transform(palm_w)
        out.append(Placed(m, PALETTE["dark"], nm, "hand"))
    for nm, col in (("sheath_stop_bar", PALETTE["accent"]),):
        m = load(nm).copy()
        if side == "left":
            m = mirror_mesh(m)
        m.apply_transform(palm_w)
        out.append(Placed(m, col, nm, "hand"))
    for digit in ("thumb", "index", "middle", "ring", "little"):
        q = pose.get(digit)
        F = hk.digit_frames(digit, q, palm_w)
        if digit == "thumb":
            names = ["thumb_cmc_yoke", "thumb_metacarpal", "thumb_proximal", "thumb_distal"]
        else:
            names = [f"{digit}_yoke", f"{digit}_proximal", f"{digit}_middle", f"{digit}_distal"]
        for k, nm in enumerate(names):
            m = load(nm, side).copy()
            Tk = F[k] if side == "right" else F[k] @ MIRROR       # left meshes are pre-mirrored
            m.apply_transform(Tk)
            out.append(Placed(m, PALETTE["dark"] if k == 0 else PALETTE["bone"], nm, "hand"))
        for nm, col in ((f"{digit}_pad", PALETTE["tpu"]), (f"{digit}_nail", PALETTE["accent"] if digit in ("thumb", "index") else PALETTE["skin"])):
            m = load(nm, side).copy()
            m.apply_transform(F[3] if side == "right" else F[3] @ MIRROR)
            out.append(Placed(m, col, nm, "hand"))
        if digit == "thumb":
            m = load("thenar_cover", side).copy()
            m.apply_transform(F[1] if side == "right" else F[1] @ MIRROR)
            out.append(Placed(m, PALETTE["tpu"], "thenar_cover", "hand"))
    for it in out:
        it.side = side
    return out


def forearm_items(side: str, F: np.ndarray, wrist_dev: float) -> List[Placed]:
    from .render import PALETTE
    out = []
    Mx = np.eye(4) if side == "right" else MIRROR

    def put(m, T, col, nm, g="arm"):
        m = m.copy()
        if side == "left":
            m = mirror_mesh(m)
        m.apply_transform(T)
        out.append(Placed(m, col, nm, g))
    for nm in ("forearm_tray_front", "forearm_tray_rear"):
        put(load(nm, "right"), F, PALETTE["bone"], nm)
    for nm in ("forearm_cover_front", "forearm_cover_rear"):
        put(load(nm, "right"), F, (0.85, 0.86, 0.9), nm)
    put(load("forearm_wrist_fork", "right"), F, PALETTE["dark"], "forearm_wrist_fork")
    hk = HandKin(side)
    put(load("wrist_ring", "right"), F @ (Mx @ rz(-wrist_dev) @ Mx), PALETTE["dark"], "wrist_ring")
    for name, (row, col) in P.CAPSTANS.items():
        x, y = A.slot_center(row, col)
        put(servo_mesh(), F @ tr(*A.shaft_xy(row, col), A.CAPSTAN_Z0), PALETTE["servo"], f"servo_{name}", "purchased")
        sx, sy = A.shaft_xy(row, col)
        if name == "wrist_b":
            put(load("pushrod_horn"), F @ tr(sx, sy, A.CAPSTAN_Z0) @ rz(DEV_HORN_PHASE if sy > 0 else -DEV_HORN_PHASE),
                PALETTE["dark"], "pushrod_horn")
        else:
            put(load("capstan"), F @ tr(sx, sy, A.CAPSTAN_Z0), PALETTE["accent"], "capstan")
    put(load("forearm_deck", "right"), F, PALETTE["orange"], "forearm_deck")
    return out


def workcell() -> List[Placed]:
    from .render import PALETTE
    sc = SC.build_scene()
    items: List[Placed] = []
    # phone + bumper
    body, scr = phone_mesh()
    Ph = sc.phone_world()
    for m, col, nm in ((body, PALETTE["phone"], "phone"), (scr, PALETTE["screen"], "screen")):
        m = m.copy()
        m.apply_transform(Ph)
        items.append(Placed(m, col, nm, "phone"))
    bm = load("phone_bumper").copy()
    bm.apply_transform(Ph)
    items.append(Placed(bm, PALETTE["tpu"], "phone_bumper", "phone"))
    # charging cable: dock on the board under the phone, head + sleeve resting in it
    from ..model import charger as CH
    dk = load("charger_dock").copy()
    dk.apply_translation((float(CH.DOCK_HEAD[0, 3]), float(CH.DOCK_HEAD[1, 3]), 0.0))
    items.append(Placed(dk, PALETTE["bone"], "charger_dock", "charging"))
    sl = load("charger_sleeve").copy()
    sl.apply_transform(CH.DOCK_HEAD)
    items.append(Placed(sl, PALETTE["tpu"], "charger_sleeve", "charging"))
    head = trimesh.creation.cylinder(radius=CH.HEAD_D / 2, height=CH.HEAD_L)
    head.apply_translation((0, 0, -CH.HEAD_L / 2))
    head.apply_transform(CH.DOCK_HEAD)
    items.append(Placed(head, PALETTE["metal"], "magnetic_cable_head", "charging"))
    # left (holding) arm
    grip = SC.solve_grip(sc)
    lpose = HandPose(wrist=sc.left_wrist, thumb=SC.LEFT_THUMB_REST,
                     **{k: tuple(v.q) for k, v in grip.items()})
    hl = sc.left()
    items += hand_items("left", hl, lpose, hl.palm_world(lpose))
    items += forearm_items("left", sc.left_mount_now(), lpose.wrist[1])
    # right (operating) arm: index pointing at the screen centre
    from ..model.kinematics import solve_pad_ik
    lo, hi = SC.right_index_limits()
    r = solve_pad_ik(lambda q: SC.right_index_fk(sc, q), np.array([0, 0, 30, 0, 0, 30, 40.0]), lo, hi,
                     sc.screen_point(0.0, 10.0, 6.0), sc.screen_normal(), max_normal_deg=50,
                     extra=lambda q: SC.right_clearance(sc, q),
                     seeds=[np.array(s, float) for s in [(10, 10, 20, 0, 0, 40, 60), (0, 0, 60, 0, 0, 20, 30)]])
    q = r.q
    Fr = SC.right_mount_q(sc, q[0], q[1])
    hr = HandKin("right", Fr)
    rpose = HandPose(wrist=(q[2], q[3]), index=(q[4], q[5], q[6]), **SC.FIST_POSE)
    items += hand_items("right", hr, rpose, hr.palm_world(rpose))
    items += forearm_items("right", Fr, rpose.wrist[1])
    items += stand_items(sc, q)
    items += head_items(sc)
    return items


def stand_items(sc, q) -> List[Placed]:
    from .render import PALETTE
    out = []

    def put(nm, T, col, mesh=None):
        m = (mesh if mesh is not None else load(nm)).copy()
        m.apply_transform(T)
        out.append(Placed(m, col, nm, "stand"))
    def shoulder(cfg, col_name, col_h, q_yaw, q_pitch, wedge):
        hx, hy, hz, yaw, pitch, roll = cfg
        bT = tr(hx, hy, 0.0)
        put("stand_base", bT, PALETTE["bone"])
        put(col_name, bT @ tr(0, 0, 12.0), PALETTE["bone"])
        hT = bT @ tr(0, 0, 12.0 + col_h) @ rz(yaw)
        put("shoulder_yaw_housing", hT, PALETTE["dark"])
        put("servo_shoulder_yaw", hT @ A.yaw_servo_T(), PALETTE["servo"], servo_mesh())
        tT = hT @ tr(0, 0, A.SH_HOUSING_H) @ rz(q_yaw)
        put("shoulder_turret", tT, PALETTE["accent"])
        put("servo_shoulder_pitch", tT @ A.pitch_servo_T(), PALETTE["servo"], servo_mesh())
        pT = tT @ tr(0, 0, A.TURRET_AXIS_H) @ ry(-(pitch + q_pitch))
        put("shoulder_saddle", pT, PALETTE["dark"])
        put(wedge, pT @ tr(0, 0, SC.SADDLE_TOP), PALETTE["orange"])
    shoulder(sc.left_cfg, "stand_column_left", LEFT_COLUMN_H, sc.left_shoulder[0], sc.left_shoulder[1], "roll_wedge_left")
    shoulder(sc.right_cfg, "stand_column_r", RIGHT_COLUMN_H, q[0], q[1], "roll_wedge")
    return out


def head_items(sc) -> List[Placed]:
    from .render import PALETTE
    out = []
    eye = sc.eye_world()
    tgt = sc.screen_point(0, 0)
    x = tgt - eye
    x /= np.linalg.norm(x)
    y = np.cross([0, 0, 1.0], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    for nm, col in (("eye_housing_front", PALETTE["dark"]), ("eye_housing_back", PALETTE["dark"]), ("neck_yoke", PALETTE["bone"])):
        m = load(nm).copy()
        m.apply_transform(T)
        out.append(Placed(m, col, nm, "head"))
    # tilt servo (SCS0009, ID 31) in the yoke's +y bracket: body along z below the axis, shaft toward -y
    L9, W9, H9 = P.SCS0009.body
    sv = trimesh.creation.box((W9, H9, L9))
    sv.apply_translation((20.0, P.EYES.ipd / 2 + 25.0 + A.TILT_GAP + H9 / 2, -(L9 / 2 - A.TILT_SHAFT_END)))
    sv.apply_transform(T)
    out.append(Placed(sv, PALETTE["dark"], "SCS0009 head tilt", "purchased"))
    # neck base and mast hang vertically below the tilt yoke
    nb = apply(T, (20.0, 0.0, -38.0))
    m = load("neck_base").copy()
    m.apply_transform(tr(*nb) @ rz(math.degrees(math.atan2(x[1], x[0]))))
    out.append(Placed(m, PALETTE["bone"], "neck_base", "head"))
    top = nb[2] - 75.0
    mast = trimesh.creation.cylinder(radius=10.0, height=top - 8.0, sections=32)
    mast.apply_translation((nb[0], nb[1], 8.0 + (top - 8.0) / 2))
    out.append(Placed(mast, PALETTE["metal"], "mast_tube_20mm", "purchased"))
    m = load("mast_base").copy()
    m.apply_translation((nb[0], nb[1], 0.0))
    out.append(Placed(m, PALETTE["bone"], "mast_base", "head"))
    return out


def renders(items: List[Placed]):
    from .render import PALETTE, render
    img = os.path.join(OUT, "img")
    os.makedirs(img, exist_ok=True)
    table = trimesh.creation.box((900, 700, 4))
    table.apply_translation((0, 60, -2))
    full = [(p.mesh, p.color) for p in items] + [(table, (0.78, 0.70, 0.60))]
    render(full, os.path.join(img, "workcell.png"), view=(65, 32), zoom=1.25, size=(1800, 1200),
           title="PhoneHand workcell: left hand holds, right index operates, stereo eyes watch")
    sc = SC.build_scene()
    ph = sc.screen_point(0, 0)
    near = [(p.mesh, p.color) for p in items if p.group in ("hand", "phone") and
            np.linalg.norm(p.mesh.centroid - ph) < 260]
    render(near, os.path.join(img, "hands_phone.png"), view=(90, 52), zoom=1.45, size=(1800, 1200),
           title="Hands on the phone (left: holding grip, right: index tapping)")
    render(near, os.path.join(img, "hands_phone_side.png"), view=(160, 20), zoom=1.45, size=(1800, 1200),
           title="Side view: hook grip - fingertips hook the far edge, near edge on the thumb CMC yoke")
    render(full, os.path.join(img, "workcell_back.png"), view=(-120, 35), zoom=1.2, size=(1800, 1200))


def finger_detail():
    from .render import PALETTE, render
    img = os.path.join(OUT, "img")
    f = P.FINGERS["index"]
    items = []
    off = [0, 12, 24, 36]
    for k, nm in enumerate(("index_yoke", "index_proximal", "index_middle", "index_distal")):
        m = load(nm, "right").copy()
        x0 = [0, 0, f.segments[0].L, f.segments[0].L + f.segments[1].L][k]
        m.apply_translation((x0 + off[k], 0, 0))
        items.append((m, PALETTE["dark"] if k == 0 else PALETTE["bone"]))
    for nm, col in (("index_pad", PALETTE["tpu"]), ("index_nail", PALETTE["accent"])):
        m = load(nm, "right").copy()
        m.apply_translation((f.segments[0].L + f.segments[1].L + 36, 0, 0))
        items.append((m, col))
    render(items, os.path.join(img, "index_exploded.png"), view=(-70, 35), zoom=1.2, size=(1800, 900),
           title="Index finger exploded: yoke / proximal / middle / distal + magnetic-skin pad + fiducial nail")
    render(items, os.path.join(img, "index_exploded_palmar.png"), view=(-70, -40), zoom=1.2, size=(1800, 900),
           title="Palmar side: tendon grooves, crimp counterbores, skin-sensor board pocket")


def export_glb(items: List[Placed]):
    scene = trimesh.Scene()
    for i, p in enumerate(items):
        m = p.mesh.copy()
        if len(m.faces) > 6000:
            # viewing copy only (the printable geometry is in stl/ and step/): decimate to keep the file small
            try:
                m = m.simplify_quadric_decimation(face_count=max(6000, len(m.faces) // 6))
            except Exception:
                pass
        m.visual.face_colors = np.array([*(np.array(p.color) * 255).astype(int), 255])
        scene.add_geometry(m, node_name=f"{p.name}_{i}")
    scene.export(os.path.join(OUT, "phonehand_workcell.glb"))


def write_bom(info: Dict[str, dict]):
    rows = []
    for nm, d in info.items():
        per = {"hand": 2, "arm": 2, "tooling": 2}.get(d["group"], 1)    # tooling: a pad mold per hand (mirrored)
        rows.append(["cast" if d["material"].startswith("SILICONE") else "printed", nm, d["material"], d["qty"] * per, d["mass_g_est"], d["settings"], d["orient"],
                     " / ".join(d["files"].values())])
    from .bom import PURCHASED
    for r in PURCHASED:
        rows.append(["purchased", *r])
    with open(os.path.join(OUT, "BOM.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type", "item", "material/spec", "qty (system)", "mass_g_each / unit", "settings / supplier", "notes", "files"])
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-parts", action="store_true")
    a = ap.parse_args()
    if not a.no_parts:
        info = build_parts(fast=a.fast, only=a.only)
    else:
        info = json.load(open(os.path.join(OUT, "parts.json")))
    if a.only:
        return
    write_bom(info)
    items = workcell()
    export_glb(items)
    renders(items)
    finger_detail()
    from .drawings import make_drawings
    make_drawings(info)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
