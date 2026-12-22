"""Build the desk edition: STEP + STL of every printed part, the assembled desk (GLB), BOM, base-plate DXF.

    python -m phonehand.desk.build                # everything into phonehand/out/desk/
    python -m phonehand.desk.build --fast         # coarse meshes, no STEP (quick look)
    python -m phonehand.desk.render               # pictures (needs pyvista) -> out/desk/img/
    python -m phonehand.desk.analysis             # reach / torque / collision checks -> out/desk/analysis.json
    python -m phonehand.cad.drawings_1to1 --root phonehand/out/desk    # 1:1 drawings of every printed part
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cadquery as cq
import numpy as np
import trimesh

from ..cad import arm_parts as AP
from ..cad.build import DENSITY, phone_mesh, to_mesh
from ..model import charger as CH
from ..model import params as P
from . import cad as C
from . import kin as K
from . import params as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "desk")

# name: (material, qty per arm-set, used on, print settings, orientation)
PRINT = {
    "desk_base_foot": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "flange down"),
    "desk_shoulder": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "turntable down; tree supports in the horn recess"),
    "desk_shoulder_lid": ("PETG", 2, "both arms", "0.2 mm, 3 walls, 30%", "outer face down"),
    "desk_upper_arm": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "on its side (horn cheek down); the link body stands 4.5 mm off the bed: tree supports under it"),
    "desk_upper_arm_lid": ("PETG", 2, "both arms", "0.2 mm, 3 walls, 30%", "outer face down"),
    "desk_forearm": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "on its side (horn cheek down); the link body stands 4.5 mm off the bed: tree supports under it"),
    "desk_forearm_lid": ("PETG", 2, "both arms", "0.2 mm, 3 walls, 30%", "outer face down"),
    "desk_wrist": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "on its side, supports under the far cheek"),
    "desk_wrist_lid": ("PETG", 2, "both arms", "0.2 mm, 3 walls, 30%", "flat"),
    "desk_joint_cap": ("PLA", 12, "both arms (3 joints x 2 sides)", "0.12 mm, 3 walls, 20%; matte black PLA", "disc face down"),
    "desk_clamp_rail": ("PETG", 1, "holder arm", "0.16 mm, 5 walls, 40% gyroid", "rail face down"),
    "desk_clamp_jaw": ("PETG", 2, "holder arm", "0.16 mm, 5 walls, 40% gyroid", "on its side"),
    "desk_clamp_pad": ("TPU-85A", 2, "holder arm", "0.12 mm, 100%", "flat"),
    "desk_tool_body": ("PETG", 1, "operator arm", "0.16 mm, 4 walls, 30% gyroid", "hub down"),
    "desk_finger": ("PETG", 1, "operator arm", "0.12 mm, 4 walls, 100%", "upright (tube axis vertical)"),
    "desk_grip_jaw": ("PA12-CF", 2, "operator arm", "0.12 mm, 4 walls, 100%", "rack teeth up"),
    "desk_grip_pinion": ("PA12-CF", 1, "operator arm", "0.12 mm, 100%", "flat"),
    "desk_riser": ("PETG", 1, "operator arm", "0.2 mm, 4 walls, 30% gyroid", "flat"),
    "desk_tool_lid": ("PETG", 1, "operator arm", "0.2 mm, 4 walls, 40%", "plate down"),
    "desk_dock": ("PETG", 1, "desk", "0.2 mm, 3 walls, 25%", "base down"),
    "desk_sleeve": ("TPU-95A", 1, "cable head", "0.12 mm, 100%", "standing on the tube end (flag upright), no supports"),
    "desk_mast_base": ("PETG", 1, "desk", "0.2 mm, 4 walls, 30%", "base down"),
    "desk_mast_head": ("PETG", 1, "desk", "0.2 mm, 4 walls, 30%", "sleeve up, supports under the arm"),
}
FILL = 0.5

# purchased parts: (item, spec, qty, unit mass / note, supplier hint)
PURCHASED = [
    ("Bus servo", "Feetech STS3215 12 V (30 kg.cm), with 25T horn and screws", 10, "55 g", "Feetech / LeRobot SO-101 kits"),
    ("Mini servo", "Feetech SCS0009 (gripper)", 1, "13 g", "Feetech"),
    ("Servo bus board", "Feetech FE-URT-1 or Waveshare Bus Servo Adapter (A), USB", 1, "", ""),
    ("Power supply", "12 V 5 A DC adapter, 5.5 x 2.1 mm", 1, "", ""),
    ("Servo cables", "3-pin bus cables 200 mm (5 per arm) + 400 mm (2)", 12, "", ""),
    ("Bearing", "F684ZZ flanged, 4 x 9 x 4 mm", 6, "", "idler side of J2..J4, per arm 3"),
    ("Shoulder screw", "M4 x 6 shoulder (or M4 x 12 socket head as axle)", 6, "", ""),
    ("Heat-set insert", "M4 x 4 short (CAD hole 5.6 mm)", 6, "", "idler in each link wall"),
    ("Screw", "M2 x 8 pan (lids, servo cases, gripper lid)", 84, "", ""),
    ("Screw", "M2 x 6 pan (horn through the fork cheek: 7.6 mm from seat to case; J5 hub)", 32, "", ""),
    ("Screw", "M4 x 16 socket head (holder foot, dock, mast base through the plate)", 12, "", "with nut"),
    ("Screw", "M4 x 45 socket head (riser through the plate)", 4, "", "with nut"),
    ("Screw", "M4 x 10 socket head (operator foot into the riser inserts)", 4, "", ""),
    ("Screw", "M4 x 20 socket head (mast tube clamps, eye tilt axis)", 4, "", ""),
    ("Nut", "M4 nylon-insert lock nut (under the plate, eye tilt axis)", 18, "", ""),
    ("Heat-set insert", "M4 x 8 (riser top, CAD hole 5.6 mm)", 4, "", ""),
    ("Steel rod", "4 mm x 112 mm, ground (clamp guide rods)", 2, "", "cut from 4 mm drill rod"),
    ("Spring", D.CLAMP.spring, 4, "", ""),
    ("Stylus nib", "conductive rubber stylus tip 8 mm (replaceable)", 2, "", "spare included"),
    ("Force sensor", P.FSR_MODEL, 1, "", "behind the nib carrier"),
    ("Base plate", "laser-cut 6 mm acrylic or aluminium, base_plate.dxf", 1, "", ""),
    ("Rubber feet", "12 mm, M5", 4, "", ""),
    ("Mast tube", f"aluminium 20 x 1.5 mm, {D.DESK.eyes_h - 60:.0f} mm long", 1, "", ""),
    ("Stereo eyes", "the hand edition's eye_housing (2 x 38 mm UVC boards) - see docs/ASSEMBLY.md", 1, "", ""),
    ("Charging cable", "magnetic USB-C cable with round 9 mm head (+ printed desk_sleeve)", 1, "", ""),
    ("Steel disc", "10 x 1 mm (dock seat)", 1, "", ""),
    ("TPU phone bumper", "the hand edition's phone_bumper (ArUco ears)", 1, "", ""),
]


def build_parts(fast: bool = False) -> Dict[str, dict]:
    for sub in ("stl", "step"):
        shutil.rmtree(os.path.join(OUT, sub), ignore_errors=True)
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    info = {}
    for name, wp in C.parts().items():
        t0 = time.time()
        sols = wp.solids().vals()
        mesh = to_mesh(wp, fine=not fast)
        mesh.export(os.path.join(OUT, "stl", f"{name}.stl"))
        if not fast:
            cq.exporters.export(wp, os.path.join(OUT, "step", f"{name}.step"))
        mat, qty, used, settings, orient = PRINT[name]
        vol = sum(s.Volume() for s in sols)
        bb = mesh.bounds
        info[name] = {"material": mat, "qty": qty, "group": used, "chiral": False, "solids": len(sols),
                      "valid": all(s.isValid() for s in sols), "watertight": bool(mesh.is_watertight),
                      "volume_mm3": round(vol, 1), "bbox_mm": [round(float(x), 1) for x in (bb[1] - bb[0])],
                      "mass_g_est": round(vol / 1000 * DENSITY[mat] * (1.0 if "100%" in settings else FILL), 1),
                      "settings": settings, "orient": orient, "files": {"common": f"stl/{name}.stl"},
                      "build_s": round(time.time() - t0, 1)}
        print(f"  {name:22s} valid={info[name]['valid']} wt={mesh.is_watertight} bbox={info[name]['bbox_mm']}", flush=True)
    with open(os.path.join(OUT, "parts.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def write_bom(info: Dict[str, dict]) -> None:
    with open(os.path.join(OUT, "BOM.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type", "item", "material / spec", "qty (whole desk)", "mass_g_each / note", "settings / supplier", "orientation / where", "file"])
        for nm, d in info.items():
            w.writerow(["printed", nm, d["material"], d["qty"], d["mass_g_est"], d["settings"], d["orient"], d["files"]["common"]])
        for item, spec, qty, note, sup in PURCHASED:
            w.writerow(["purchased", item, spec, qty, note, sup, "", ""])


def write_dxf() -> None:
    wp, _ = C.base_plate_sketch()
    cq.exporters.export(wp, os.path.join(OUT, "base_plate.dxf"), exportType="DXF")


# ----------------------------------------------------------------------------- assembly
@dataclass
class Item:
    mesh: trimesh.Trimesh
    T: np.ndarray
    color: Tuple[float, float, float]
    name: str
    group: str            # holder | operator | desk | phone | cable


_CACHE: Dict[str, trimesh.Trimesh] = {}


def part_mesh(name: str) -> trimesh.Trimesh:
    if name not in _CACHE:
        p = os.path.join(OUT, "stl", f"{name}.stl")
        _CACHE[name] = trimesh.load(p) if os.path.exists(p) else to_mesh(C.parts()[name], fine=False)
    return _CACHE[name]


def _cq_mesh(key: str, fn) -> trimesh.Trimesh:
    if key not in _CACHE:
        _CACHE[key] = to_mesh(fn(), fine=False)
    return _CACHE[key]


def servo_mesh(spec=D.SERVO, horn: bool = True) -> trimesh.Trimesh:
    """Servo in its axis frame: shaft along +y, origin on the shaft axis at mid case, case along x behind."""
    key = "servo_" + spec.model + ("" if horn else "_case")
    if key not in _CACHE:
        L, W, H = spec.body
        off = D.SHAFT_OFF if spec is D.SERVO else 5.9
        b = trimesh.creation.box((L, H, W))
        b.apply_translation((-off, 0, 0))
        hz = trimesh.creation.cylinder(radius=(D.HORN_D / 2 if spec is D.SERVO else 5.0), height=3.0, sections=40)
        hz.apply_transform(K.rotx(-math.pi / 2))
        hz.apply_translation((0, H / 2 + D.HORN_FACE - 1.5, 0))
        _CACHE[key] = trimesh.util.concatenate([b, hz]) if horn else b
    return _CACHE[key]


def _cyl(p0, p1, r, sections=24) -> trimesh.Trimesh:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return trimesh.creation.cylinder(radius=r, segment=np.array([p0, p1]), sections=sections)


R_SERVO_J5 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])   # servo x->z, y->x, z->y
R_PHONE = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])      # phone x->fl y, y->fl z, z->fl x


def arm_items(which: str, q: Sequence[float], B: np.ndarray, with_payload: bool = True,
              grip_gap: Optional[float] = None) -> List[Item]:
    """grip_gap: gap between the gripper jaws (mm); None = fully open.  Pinching the 9 mm flag closes them to ~8."""
    A = D.ARM
    F = [B @ T for T in K.fk(q)]
    W, G, DK = D.WHITE, D.GREY, D.DARK
    sv = (0.10, 0.10, 0.12)
    it = [Item(part_mesh("desk_base_foot"), B, W, "base_foot", which),
          Item(servo_mesh(), B @ K.tr(0, 0, A.foot_top - D.HORN_FACE - D.SH / 2) @ K.rotx(math.pi / 2), sv, "servo_J1", which),
          Item(part_mesh("desk_shoulder"), F[0], W, "shoulder", which),
          Item(part_mesh("desk_shoulder_lid"), F[0], W, "shoulder_lid", which)]
    zt = A.foot_top + A.turntable_t
    Tt = F[0] @ K.tr(0, 0, zt) @ K.roty(-math.pi / 2)
    it.append(Item(servo_mesh(), Tt @ K.tr(A.H2 - zt), sv, "servo_J2", which))
    for nm, Tl, L in (("upper_arm", F[1], A.L2), ("forearm", F[2], A.L3)):
        it.append(Item(part_mesh(f"desk_{nm}"), Tl, W, nm, which))
        it.append(Item(part_mesh(f"desk_{nm}_lid"), Tl, W, nm + "_lid", which))
        it.append(Item(servo_mesh(), Tl @ K.tr(L), sv, "servo_" + nm, which))
    it.append(Item(part_mesh("desk_wrist"), F[3], W, "wrist", which))
    it.append(Item(part_mesh("desk_wrist_lid"), F[3], W, "wrist_lid", which))
    face = A.L4 - D.HORN_FACE
    it.append(Item(servo_mesh(), F[3] @ K.tr(face - D.SH / 2) @ R_SERVO_J5, sv, "servo_J5", which))
    for Tl in (F[1], F[2], F[3]):
        it.append(Item(part_mesh("desk_joint_cap"), Tl @ K.tr(0, D.CHEEK_OUT, 0) @ K.rotx(-math.pi / 2), DK, "cap", which))
        it.append(Item(part_mesh("desk_joint_cap"), Tl @ K.tr(0, -D.CHEEK_OUT, 0) @ K.rotx(math.pi / 2), DK, "cap", which))
    Ff = F[4]
    if which == "holder":
        Cl = D.CLAMP
        it.append(Item(part_mesh("desk_clamp_rail"), Ff, W, "clamp_rail", which))
        xm = sum(Cl.rail_x) / 2
        for s in (1, -1):
            Tj = Ff if s > 0 else Ff @ K.rotx(math.pi)
            it.append(Item(part_mesh("desk_clamp_jaw"), Tj, W, "clamp_jaw", which))
            yin = P.PHONE.body[0] / 2 + P.BUMPER_WALL
            it.append(Item(part_mesh("desk_clamp_pad"), Tj @ K.tr(Cl.rail_x[1] + 2, yin, 0), D.TPU, "clamp_pad", which))
            for z in (Cl.rod_z, -Cl.rod_z):
                it.append(Item(_cyl((xm, -Cl.rod_half, z), (xm, Cl.rod_half, z), Cl.rod_d / 2), Ff, G, "rod", which))
            zz = s * (Cl.rail_hh + 3)
            it.append(Item(_cyl((xm, 0, zz), (xm, Cl.rail_hw + 1 + Cl.jaw_len / 2, zz), 2.5), Ff, G, "spring", which))
            it.append(Item(_cyl((xm, 0, zz), (xm, -(Cl.rail_hw + 1 + Cl.jaw_len / 2), zz), 2.5), Ff, G, "spring", which))
        if with_payload:
            it += phone_items(Ff @ K.tr(D.SCREEN_X) @ R_PHONE)
    else:
        T_ = D.TOOL
        it.append(Item(part_mesh("desk_tool_body"), Ff, W, "tool_body", which))
        it.append(Item(part_mesh("desk_tool_lid"), Ff, W, "tool_lid", which))
        it.append(Item(part_mesh("desk_finger"), Ff @ K.tr(T_.body_x[1] - 4), W, "finger", which))
        nib = trimesh.util.concatenate([_cyl((T_.finger_x[1], 0, 0), (T_.tip_x - T_.nib_d / 2, 0, 0), T_.nib_d / 2),
                                        trimesh.creation.icosphere(subdivisions=3, radius=T_.nib_d / 2)
                                        .apply_translation((T_.tip_x - T_.nib_d / 2, 0, 0))])
        it.append(Item(nib, Ff, (0.06, 0.06, 0.07), "nib", which))
        pz = T_.pinch[2]
        sh = K.tr(0, -(T_.jaw_open - (T_.jaw_open if grip_gap is None else grip_gap)) / 2, 0)   # jaws modelled open
        it.append(Item(part_mesh("desk_grip_jaw"), Ff @ sh, W, "grip_jaw", which))
        it.append(Item(part_mesh("desk_grip_jaw"), Ff @ K.tr(0, 0, pz) @ K.rotx(math.pi) @ K.tr(0, 0, -pz) @ sh, W, "grip_jaw", which))
        it.append(Item(part_mesh("desk_grip_pinion"), Ff @ K.tr(T_.body_x[1] + 0.8, 0, pz) @ K.roty(math.pi / 2), G, "pinion", which))
        it.append(Item(servo_mesh(D.GRIP_SERVO), Ff @ K.tr(T_.body_x[1] - 2 - D.GRIP_SERVO.body[2] / 2, 0, pz) @ R_SERVO_J5, sv, "servo_grip", which))
    return it


def phone_items(Tp: np.ndarray) -> List[Item]:
    """Phone + bumper, Tp = screen-centre frame (x across, y up the phone, z out of the screen)."""
    body, scr = phone_mesh()
    return [Item(body, Tp, (0.16, 0.17, 0.19), "phone", "phone"),
            Item(scr, Tp, (0.02, 0.03, 0.05), "screen", "phone"),
            Item(_cq_mesh("bumper", AP.phone_bumper), Tp, D.TPU, "bumper", "phone")]


def port_frame(Tp: np.ndarray) -> np.ndarray:
    """Magnetic head frame seated in the port: z = into the phone (+y of the phone), origin on the port face."""
    Wp, Hp, Tt = P.PHONE.body
    R = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])     # head z -> phone +y
    return Tp @ K.tr(*CH.PORT) @ R                    # magnet face on the bumper's outer face (charger.PORT)


def cable_items(H: np.ndarray, end: Sequence[float]) -> List[Item]:
    """Head + sleeve at head frame H, cable to the plate hole at `end` (desk frame)."""
    it = [Item(part_mesh("desk_sleeve"), H, D.TPU, "sleeve", "cable"),
          Item(_cyl((0, 0, -CH.HEAD_L), (0, 0, 0), CH.HEAD_D / 2), H, (0.25, 0.25, 0.27), "head", "cable")]
    p0 = (H @ np.array([0, 0, -CH.HEAD_L, 1]))[:3]
    d0 = -H[:3, 2]
    p3 = np.asarray(end, float)
    p1 = p0 + d0 * 40.0
    p2 = p3 + np.array([0, 0, 60.0])
    pts = [((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
           for t in np.linspace(0, 1, 28)]
    segs = [_cyl(a, b, 1.9, 12) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 1e-3]
    it.append(Item(trimesh.util.concatenate(segs), np.eye(4), (0.08, 0.08, 0.09), "cable", "cable"))
    return it


def hold_pose() -> Tuple[np.ndarray, np.ndarray]:
    """Holder joint angles for the desk's hold pose, and the phone's screen frame (desk frame)."""
    t = math.radians(D.DESK.hold_tilt)
    n = np.array([math.cos(t), 0, math.sin(t)])
    yp = np.array([-math.sin(t), 0, math.cos(t)])
    c = np.array(D.DESK.hold_screen)
    B = K.base_T("holder")
    Bi = np.linalg.inv(B)
    r = K.ik((Bi @ np.r_[c, 1])[:3], Bi[:3, :3] @ n, [D.SCREEN_X, 0, 0], up_hint=Bi[:3, :3] @ yp)
    Tp = B @ K.fk(r.q)[-1] @ K.tr(D.SCREEN_X) @ R_PHONE
    return r.q, Tp


def grip_head_q(H: np.ndarray) -> K.IKResult:
    """Operator pose with the gripper's pinch point on the sleeve flag of the head at frame H: the tool axis
    runs along the head's +y (toward the head), the flange's up along the head's -z (behind the face), so the
    jaws close across the flag along the head's x."""
    g = (H @ np.r_[D.SLEEVE.pinch, 1.0])[:3]
    return operator_q(g, H[:3, 1], D.TOOL.pinch, -H[:3, 2])


def dock_frame() -> np.ndarray:
    """Head frame in the dock: face down on the steel disc, sleeve flag toward the operator arm."""
    dx, dy = D.DESK.dock
    v = np.array(D.DESK.operator_base, float) - np.array([dx, dy])
    a = math.atan2(v[1], v[0])
    # head z = -Z (face down); head -y must point toward the operator: y = -v
    return K.tr(dx, dy, D.DESK.dock_cup_top - 2.0) @ K.rotz(a - math.pi / 2) @ K.rotx(math.pi)


def operator_q(p_desk, d_desk, off, up_desk) -> K.IKResult:
    B = K.base_T("operator")
    Bi = np.linalg.inv(B)
    return K.ik((Bi @ np.r_[p_desk, 1])[:3], Bi[:3, :3] @ np.asarray(d_desk, float), off,
                up_hint=Bi[:3, :3] @ np.asarray(up_desk, float))


def eye_T() -> np.ndarray:
    """Eye housing frame (x = looking direction) on the mast, aimed at the held screen centre."""
    mx, my = D.DESK.mast
    e = np.array([mx, my, D.DESK.eyes_h])
    c = np.array(D.DESK.hold_screen)
    x = (c - e) / np.linalg.norm(c - e)
    y = np.cross([0, 0, 1.0], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = e - x * 20.0
    return T


def desk_items(scene: str = "tap", head_out: float = 6.0) -> List[Item]:
    """The whole desk. scene: 'tap' (finger on the screen), 'plug' (gripper putting the cable head on the port,
    head_out mm before it seats), 'dock' (gripper on the head in the dock cup), 'rest'."""
    it: List[Item] = []
    plate = _cq_mesh("plate", C.base_plate)
    it.append(Item(plate, np.eye(4), (0.95, 0.95, 0.96), "base_plate", "desk"))
    qh, Tp = hold_pose()
    it += arm_items("holder", qh, K.base_T("holder"))
    n, yp, xp, c = Tp[:3, 2], Tp[:3, 1], Tp[:3, 0], Tp[:3, 3]
    dx, dy = D.DESK.dock
    dock_T = K.tr(dx, dy, 0)
    it.append(Item(part_mesh("desk_dock"), dock_T, D.WHITE, "dock", "desk"))
    ox, oy = D.DESK.operator_base
    it.append(Item(part_mesh("desk_riser"), K.tr(ox, oy, 0), D.WHITE, "riser", "desk"))
    cable_end = (dx, dy + 30, 0)
    T_ = D.TOOL
    if scene == "plug":
        Hh = port_frame(Tp) @ K.tr(0, 0, -head_out)                # head_out mm before the magnet takes it
        r = grip_head_q(Hh)
        it += cable_items(Hh, cable_end)
    else:
        if scene == "tap":
            p = c + xp * 12.0 + yp * 30.0
            r = operator_q(p, -n, [T_.tip_x, 0, 0], yp)
        elif scene == "dock":
            r = grip_head_q(dock_frame() @ K.tr(0, 0, -head_out))
        else:
            r = K.IKResult(np.radians([0, 100, -125, -40, 0]), True, 0.0)
        it += cable_items(dock_frame() @ K.tr(0, 0, -(head_out if scene == "dock" else 0.0)), cable_end)
    it += arm_items("operator", r.q, K.base_T("operator"), grip_gap=8.0 if scene in ("plug", "dock") else None)
    # mast + eyes
    mx, my = D.DESK.mast
    it.append(Item(part_mesh("desk_mast_base"), K.tr(mx, my, 0), D.WHITE, "mast_base", "desk"))
    it.append(Item(_cyl((mx, my, 8), (mx, my, D.DESK.eyes_h - 40), 10.0, 32), np.eye(4), (0.86, 0.87, 0.88), "mast", "desk"))
    Te = eye_T()
    it.append(Item(part_mesh("desk_mast_head"), K.tr(mx, my, D.DESK.eyes_h - 10) @ K.rotz(math.atan2(Te[1, 0], Te[0, 0])), D.WHITE, "mast_head", "desk"))
    for k, m in AP.eye_housing().items():
        it.append(Item(_cq_mesh(k, lambda m=m: m), Te, D.WHITE if "front" in k else D.DARK, k, "desk"))
    return it


def export_glb(items: List[Item], path: str) -> None:
    sc = trimesh.Scene()
    for i, p in enumerate(items):
        m = p.mesh.copy()
        m.apply_transform(p.T)
        m.visual.face_colors = np.array([*(np.array(p.color) * 255).astype(int), 255])
        sc.add_geometry(m, node_name=f"{p.group}_{p.name}_{i}")
    sc.export(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="build the desk edition into phonehand/out/desk/")
    ap.add_argument("--fast", action="store_true", help="coarse meshes, no STEP")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    info = build_parts(fast=a.fast)
    write_bom(info)
    write_dxf()
    _CACHE.clear()
    for sc in ("tap", "plug"):
        export_glb(desk_items(sc), os.path.join(OUT, f"desk_{sc}.glb"))
    print("done ->", OUT)


if __name__ == "__main__":
    main()
