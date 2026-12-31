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
from ..cad import sts as STS
from ..cad.build import DENSITY, phone_mesh, to_mesh
from ..model import charger as CH
from ..model import params as P
from . import cad as C
from . import hand as HD
from . import kin as K
from . import params as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "desk")

# name: (material, qty per arm-set, used on, print settings, orientation)
PRINT = {
    "desk_base_foot": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "flange down"),
    "desk_base_pad": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 60%", "flat, tunnel down"),
    "desk_shoulder": ("PETG", 2, "both arms", "0.2 mm, 4 walls, 30% gyroid", "turntable down; supports under the disc (it stands on the 1 mm horn boss)"),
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
    # operator hand (desk/hand.py): palm shells, index finger and thumb at human size
    "desk_palm_dorsal": ("PETG", 1, "operator hand", "0.16 mm, 4 walls, 25% gyroid", "split face down (1620 mm2 on the bed), tree supports in the pockets"),
    "desk_palm_palmar": ("PETG", 1, "operator hand", "0.16 mm, 4 walls, 25% gyroid", "split face down (1656 mm2 on the bed), tree supports under the CMC fork"),
    "desk_index_yoke": ("PA12-CF", 1, "operator hand", "0.12 mm, 4 walls, 100%", "flat side down (y), no supports"),
    "desk_index_proximal": ("PETG", 1, "operator hand", "0.12 mm, 4 walls, 40%", "on its side (lateral face down), tree supports under the fork discs"),
    "desk_index_middle": ("PETG", 1, "operator hand", "0.12 mm, 4 walls, 40%", "on its side, tree supports under the fork discs"),
    "desk_index_distal": ("PETG", 1, "operator hand", "0.12 mm, 4 walls, 100%", "on its side"),
    "desk_index_pad": ("SILICONE-MAG", 1, "operator hand", "cast, not printed: magnetic silicone in the pad mold (docs/TOUCH.md), 100%", "-"),
    "desk_index_nail": ("PLA", 1, "operator hand", "0.08 mm, 100%", "flat face down"),
    "desk_index_pad_mold": ("PLA", 1, "tooling", "0.12 mm, 3 walls, 30%; sand the cavity, mold release", "open top up"),
    "desk_thumb": ("PETG", 1, "operator hand", "0.12 mm, 4 walls, 40%", "on its side, tree supports under the fork discs"),
    "desk_thumb_distal": ("PETG", 1, "operator hand", "0.12 mm, 4 walls, 100%", "on its side"),
    "desk_thumb_pad": ("SILICONE-MAG", 1, "operator hand", "cast, not printed: magnetic silicone in the pad mold (docs/TOUCH.md), 100%", "-"),
    "desk_thumb_nail": ("PLA", 1, "operator hand", "0.08 mm, 100%", "flat face down"),
    "desk_thumb_pad_mold": ("PLA", 1, "tooling", "0.12 mm, 3 walls, 30%; sand the cavity, mold release", "open top up"),
    "desk_wrist_hub": ("PA12-CF", 1, "operator hand", "0.12 mm, 4 walls, 100%", "flat, horn boss up"),
    "desk_spool": ("PA12-CF", 2, "operator hand", "0.08 mm, 100%", "SLS/MJF PA12 if you can (no support). FDM: hub down, with support under both flanges (the lower overhangs the hub by 1.0 mm, the upper the groove core by 2.25 mm), which sits in the 1.3 mm groove the line runs in - sand the groove floor smooth; warm to 130-140 C in an oven (PA12 melts at ~178 C) and press onto the servo spline (forms the teeth)"),
    "desk_riser": ("PETG", 1, "operator arm", "0.2 mm, 4 walls, 30% gyroid", "flat"),
    "desk_dock": ("PETG", 1, "desk", "0.2 mm, 3 walls, 25%", "base down"),
    "desk_sleeve": ("TPU-95A", 1, "cable head", "0.12 mm, 100%", "standing on the tube end (flag upright), no supports"),
    "desk_mast_base": ("PETG", 1, "desk", "0.2 mm, 4 walls, 30%", "base down"),
    "desk_mast_head": ("PETG", 1, "desk", "0.2 mm, 4 walls, 30%", "sleeve up, supports under the arm"),
}
FILL = 0.5

# purchased parts: (item, spec, qty, unit mass / note, supplier hint)
PURCHASED = [
    ("Bus servo", "Feetech STS3215 12 V (30 kg.cm), with its metal output horn (4 x M3) and centre screw; the rear horn stays off", 10, "55 g", "Feetech / LeRobot SO-101 kits"),
    ("Mini servo", "Feetech SCS0009 (index finger: MCP loop, PIP loop), 6 V; the spool is held on its spline by an M2 x 8 pan screw (check the shaft's tapped depth; M2 x 6 if it is under 4 mm)", 2, "13 g", "Feetech"),
    ("Buck converter", "6.0 V 2 A (SCS0009 from the 12 V supply), with a bus power-injection splice", 1, "", "docs/WIRING.md"),
    ("Tendon", "UHMWPE braided line 0.50 mm (PE #4)", 1, "1 m", "two loops, ~0.2 m each, plus spare for re-rigging; pre-stretch it (2 kg, 24 h) before cutting"),
    ("Crimp sleeve", "copper crimp stop for 0.5 mm line, OD <= 2.0 x 2.5 mm", 8, "", "loop anchors in the phalanges 2, DIP coupling cables 4, spares 2 (the loop ends are knotted through the spools' chord holes)"),
    ("Dowel pin", "ISO 2338 3m6, cut to length: MCP x 1, PIP x 1, DIP x 1, yoke hinge x 2, thumb CMC x 1, thumb IP x 1", 7, "", ""),
    ("Lock dowel", "1.5 mm x 6 steel (thumb CMC x 2, thumb IP x 2)", 4, "", ""),
    ("Lock pin", "2 mm x 20 steel (index yoke: abduction locked)", 1, "", ""),
    ("Screw", "M2 x 6 pan (palm shells: 3 mm clamp + 3 mm insert) + M2 x 3 heat-set inserts", 6, "", ""),
    ("Screw", "M2 x 6 pan (palm boss onto the wrist hub, radial: dorsal, palmar and 30 deg) + M2 x 3 heat-set inserts", 3, "", ""),
    ("Screw", "M2 x 8 pan + M2 nut (cable sleeve: pinch screw across the 7 mm split tube)", 1, "", ""),
    ("Touch sensor", "fingertip touch board: 2 x Melexis MLX90393 on 8 x 4.4 x 0.8 mm (docs/TOUCH.md)", 2, "", "index + thumb"),
    ("Microcontroller", "Waveshare ESP32-S3-Zero (in the palm cavity): reads both touch boards on its two I2C controllers "
     "(index on I2C0, thumb on I2C1: both boards use addresses 0x0C/0x0D, so no TCA9548A), USB to the PC", 1, "",
     "palm-cavity fit not yet checked in CAD (a 12 g lump in the mass model)"),
    ("Fingertip wire", "AWG32 silicone wire, 5 colours (VDD, GND, SDA, SCL, skin electrode), ~0.35 m per fingertip", 10, "", "index x 5 + thumb x 5"),
    ("Servo feed", "AWG24 silicone pair, 6 V from the buck converter to the two SCS0009 in the palm, ~1.2 m along the arm", 1, "", "with the servo bus cable"),
    ("USB cable", "thin flexible USB-C (ESP32-S3-Zero to the PC), 1.5 m, routed along the arm past J5", 1, "", ""),
    ("Touch switch", "Panasonic AQY212EH PhotoMOS (fingertip skin <-> ground)", 2, "", ""),
    ("Pad materials", "Ecoflex 00-50, NdFeB powder MQFP-B, conductive carbon black (docs/TOUCH.md)", 1, "", ""),
    ("Servo bus board", "Feetech FE-URT-1 or Waveshare Bus Servo Adapter (A), USB", 1, "", ""),
    ("Power supply", "12 V 5 A DC adapter, 5.5 x 2.1 mm", 1, "", ""),
    ("Servo cables", "3-pin bus cables 200 mm (5 per arm) + 400 mm (2)", 12, "", ""),
    ("Bearing", "F684ZZ flanged, 4 x 9 x 4 mm", 6, "", "idler side of J2..J4, per arm 3"),
    ("Shoulder screw", "shoulder 4 mm x 5 mm, thread M3 x 5..6, head 7 x 3 mm or smaller (axle of the bearing side)", 6, "", "J2..J4 of both arms"),
    ("Heat-set insert", "M3 x 4 (CAD hole 4.0 mm)", 6, "", "bearing side of each link wall, 0.4 mm below the surface"),
    ("Screw", "M2 x 8 pan (the 8 lids)", 32, "", ""),
    ("Screw", "M2 x 6 pan, self-tapping for plastic (PA2.0; servo cases: J1 4, J2-J4 2 each, J5 4 per arm)", 28, "", "often supplied with the servos"),
    ("Screw", "M3 x 8 countersunk, ISO 7046 / 10642 (fork cheeks onto the J2-J4 horns)", 24, "", ""),
    ("Screw", "M3 x 6 pan or socket head, head <= 6 mm (clamp rail and wrist hub onto the J5 horns)", 8, "", "not longer: 1.8 mm of room behind the horn"),
    ("Screw", "M3 x 8 pan or socket head, head <= 6 mm (J1 turntables onto their horns)", 8, "", ""),
    ("Screw", "M2 x 8 pan (the two spools onto the SCS0009 shafts, in place of the stock horn screws)", 2, "", ""),
    ("Screw", "M4 x 16 socket head (holder foot, dock, mast base through the plate)", 12, "", "with nut"),
    ("Screw", "M4 x 45 socket head (riser through the plate)", 4, "", "with nut"),
    ("Screw", "M4 x 10 socket head (operator foot into the riser inserts)", 4, "", ""),
    ("Screw", "M4 x 20 socket head (mast tube clamps, eye tilt axis)", 4, "", ""),
    ("Nut", "M4 nylon-insert lock nut (under the plate, eye tilt axis)", 18, "", ""),
    ("Heat-set insert", "M4 x 8 (riser top, CAD hole 5.6 mm)", 4, "", ""),
    ("Steel rod", "4 mm x 112 mm, ground (clamp guide rods)", 2, "", "cut from 4 mm drill rod"),
    ("Spring", D.CLAMP.spring, 4, "", ""),
    ("Base plate", "laser-cut 6 mm acrylic or aluminium, base_plate.dxf", 1, "", ""),
    ("Rubber feet", "12 mm, M5", 4, "", ""),
    ("Mast tube", f"aluminium 20 x 1.5 mm, {D.DESK.eyes_h - 60:.0f} mm long", 1, "", ""),
    ("Stereo eyes", "the hand edition's eye_housing (2 x 38 mm UVC boards) - see docs/ASSEMBLY.md", 1, "", ""),
    ("Charging cable", "magnetic USB-C cable with round 9 mm head (+ printed desk_sleeve)", 1, "", ""),
    ("Steel disc", "9.5 x 1 mm (dock seat: passes the 9.8 mm cup into its 10.2 mm pocket; a drop of CA)", 1, "", ""),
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
            kind = "cast" if d["material"].startswith("SILICONE") else "printed"
            w.writerow([kind, nm, d["material"], d["qty"], d["mass_g_est"], d["settings"], d["orient"], d["files"]["common"]])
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
        if spec is D.SERVO:                      # real shape, y = 0 in the link's middle plane (horn face at HORN_Y)
            m = to_mesh(STS.servo(horn=horn), fine=False)
            m.apply_transform(K.tr(0, D.HORN_Y, 0) @ K.rotx(-math.pi / 2))
            _CACHE[key] = m
            return m
        L, W, H = spec.body
        b = trimesh.creation.box((L, H, W))
        b.apply_translation((-5.9, 0, 0))
        hz = trimesh.creation.cylinder(radius=5.0, height=3.0, sections=40)
        hz.apply_transform(K.rotx(-math.pi / 2))
        hz.apply_translation((0, H / 2 + 3.5, 0))
        _CACHE[key] = trimesh.util.concatenate([b, hz]) if horn else b
    return _CACHE[key]


def _cyl(p0, p1, r, sections=24) -> trimesh.Trimesh:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return trimesh.creation.cylinder(radius=r, segment=np.array([p0, p1]), sections=sections)


R_SERVO_J5 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])   # servo x->z, y->x, z->y
R_PHONE = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])      # phone x->fl y, y->fl z, z->fl x


def arm_items(which: str, q: Sequence[float], B: np.ndarray, with_payload: bool = True,
              hand_pose: str = "tap") -> List[Item]:
    """hand_pose: the operator hand's pose (desk/hand.py POSES)."""
    A = D.ARM
    F = [B @ T for T in K.fk(q)]
    W, G, DK = D.WHITE, D.GREY, D.DARK
    sv = (0.10, 0.10, 0.12)
    it = [Item(part_mesh("desk_base_foot"), B, W, "base_foot", which),
          Item(servo_mesh(), B @ K.tr(0, 0, A.foot_top - D.BOSS - D.HORN_Y) @ K.rotx(math.pi / 2), sv, "servo_J1", which),
          Item(part_mesh("desk_base_pad"), B, G, "base_pad", which),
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
    it.append(Item(servo_mesh(), F[3] @ K.tr(A.L4 - D.BOSS - D.HORN_Y) @ R_SERVO_J5, sv, "servo_J5", which))
    for Tl in (F[1], F[2], F[3]):
        it.append(Item(part_mesh("desk_joint_cap"), Tl @ K.tr(0, D.CHEEK_OUT, 0) @ K.rotx(-math.pi / 2), DK, "cap", which))
        it.append(Item(part_mesh("desk_joint_cap"), Tl @ K.tr(0, -D.IDLER_OUT, 0) @ K.rotx(math.pi / 2), DK, "cap", which))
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
        it += hand_items(Ff, hand_pose)
    return it


# ----------------------------------------------------------------------------- operator hand
SKIN_PAD = (0.20, 0.21, 0.24)          # magnetic silicone pads (dark grey)
NAIL = (0.86, 0.84, 0.80)


def hand_items(Ff: np.ndarray, pose: str = "tap") -> List[Item]:
    """The operator's human hand (desk/hand.py) on the flange frame Ff, in the named hand pose."""
    W, DK = D.WHITE, D.DARK
    sv = (0.10, 0.10, 0.12)
    Pm = Ff @ HD.palm_in_flange()
    mcp, pip = HD.POSES[pose]
    Fi = HD.index_frames(mcp, pip)
    Ft = HD.thumb_frames()
    it = [Item(part_mesh("desk_wrist_hub"), Pm, DK, "wrist_hub", "operator"),
          Item(part_mesh("desk_palm_dorsal"), Pm, W, "palm_dorsal", "operator"),
          Item(part_mesh("desk_palm_palmar"), Pm, W, "palm_palmar", "operator"),
          Item(part_mesh("desk_index_yoke"), Pm @ Fi[0], DK, "index_yoke", "operator")]
    for k, nm in ((1, "index_proximal"), (2, "index_middle"), (3, "index_distal")):
        it.append(Item(part_mesh("desk_" + nm), Pm @ Fi[k], W, nm, "operator"))
    it.append(Item(part_mesh("desk_index_pad"), Pm @ Fi[3], SKIN_PAD, "index_pad", "operator"))
    it.append(Item(part_mesh("desk_index_nail"), Pm @ Fi[3], NAIL, "index_nail", "operator"))
    it.append(Item(part_mesh("desk_thumb"), Pm @ Ft[1], W, "thumb", "operator"))
    it.append(Item(part_mesh("desk_thumb_distal"), Pm @ Ft[3], W, "thumb_distal", "operator"))
    it.append(Item(part_mesh("desk_thumb_pad"), Pm @ Ft[3], SKIN_PAD, "thumb_pad", "operator"))
    it.append(Item(part_mesh("desk_thumb_nail"), Pm @ Ft[3], NAIL, "thumb_nail", "operator"))
    Hh = P.SCS0009.body[2]
    Fx = HD.finger_frame()
    ang = HD.servo_angles(mcp, pip)
    for d in HD.DRIVES:
        Ts = Pm @ d.frame
        flip = K.roty(math.pi) if d.forward else np.eye(4)
        it.append(Item(servo_mesh(P.SCS0009, horn=False), Ts @ K.tr(0, -Hh / 2, 0) @ flip, sv, "servo_" + d.name, "operator"))
        it.append(Item(part_mesh("desk_spool"), Ts @ K.roty(-math.radians(ang[d.name])), D.GREY, "spool", "operator"))
        # the loop's two strands, spool -> joint groove (drawn straight; the PIP loop to the MCP pass groove)
        r_j = INDEX_R_PASS if d.name == "index_pip" else d.r_joint
        for sgn in (1, -1):
            a = (Pm @ Fx @ np.array([d.x_spool, d.groove_y, sgn * HD.SPOOL_R, 1]))[:3]
            b = (Pm @ Fx @ np.array([0.0, d.groove_y, sgn * r_j, 1]))[:3]
            it.append(Item(_cyl(a, b, 0.3, 8), np.eye(4), (0.92, 0.92, 0.90), "tendon", "operator"))
    return it


INDEX_R_PASS = HD.INDEX.r_pass
HAND_NAMES = ("wrist_hub", "palm_dorsal", "palm_palmar", "index_yoke", "index_proximal", "index_middle", "index_distal", "index_pad",
              "index_nail", "thumb", "thumb_distal", "thumb_pad", "thumb_nail", "servo_index_mcp", "servo_index_pip",
              "spool", "tendon")


def hand_mass_com(pose: str = "tap") -> Tuple[float, np.ndarray]:
    """Mass (g) of the operator hand and its centre of mass in the flange frame: printed parts from their
    meshes (density x the infill share their settings give), the two SCS0009, the touch MCU and wiring."""
    fill = {"palm_dorsal": 0.45, "palm_palmar": 0.45, "index_proximal": 0.6, "index_middle": 0.6, "thumb": 0.6}
    dens = {"index_pad": DENSITY["SILICONE-MAG"], "thumb_pad": DENSITY["SILICONE-MAG"], "index_nail": DENSITY["PLA"],
            "thumb_nail": DENSITY["PLA"], "index_yoke": DENSITY["PA12-CF"], "spool": DENSITY["PA12-CF"],
            "wrist_hub": DENSITY["PA12-CF"]}
    m_tot, mc = 0.0, np.zeros(3)
    for it in hand_items(np.eye(4), pose):
        if it.name == "tendon":
            continue
        if it.name.startswith("servo_"):
            m, c = P.SCS0009.mass, (it.T @ np.r_[it.mesh.centroid, 1.0])[:3]
        else:
            mm = it.mesh.copy()
            mm.apply_transform(it.T)
            m = abs(mm.volume) / 1000.0 * dens.get(it.name, DENSITY["PETG"]) * fill.get(it.name, 1.0)
            c = mm.center_mass if mm.is_watertight else mm.centroid
        m_tot += m
        mc += m * np.asarray(c)
    extra, at = 12.0, np.array([30.0, -15.0, 0.0])         # ESP32-S3-Zero + PhotoMOS + wires + pins + screws (in the palm)
    m_tot += extra
    mc += extra * at
    return m_tot, mc / m_tot


def _tip_meshes(pose: str) -> Tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Outer surfaces of the index and thumb fingertips (distal + pad) in the palm frame."""
    from ..cad import hand_parts as Hp
    key_i = "tipmesh_index"
    if key_i not in _CACHE:
        _CACHE[key_i] = to_mesh(Hp.body_tip(HD.INDEX.segments[2]), fine=True)
        _CACHE["tipmesh_thumb"] = to_mesh(Hp.body_tip(HD.THUMB.segments[2]), fine=True)
    mcp, pip = HD.POSES[pose]
    mi = _CACHE[key_i].copy()
    mi.apply_transform(HD.index_frames(mcp, pip)[3])
    mt = _CACHE["tipmesh_thumb"].copy()
    mt.apply_transform(HD.thumb_frames()[3])
    return mi, mt


_HAND_GEOM: Dict[str, object] = {}


TAP_ANGLE = 70.0       # deg: the finger meets the glass on the tip pulp, this far from the pad normal toward the tip


def tap_frame() -> np.ndarray:
    """Touch frame in the flange frame, in the tap pose: origin = the pulp point that meets the glass, z = the
    finger surface's outward normal there (into the glass), x = the distal phalanx's axis seen in the glass
    plane.  The contact point is the fingertip mesh's furthest point along that normal: with the normal
    TAP_ANGLE from the pad normal toward the tip it lies on the tip pulp, 20 deg short of the fingertip's apex,
    where a person presses a small button with a pointed index (the finger ~70 deg to the glass).

    Why this pose: the arm (SO-101 size, 251 mm from shoulder to wrist) is far shorter than a person's, and a
    human-size hand held flat to the screen (pad normal across the forearm) puts the wrist 260-440 mm from the
    shoulder: out of reach.  Pressing along the forearm, as here, reaches every point of the screen exactly
    (desk.analysis tap grid)."""
    if "tap" not in _HAND_GEOM:
        mi, _ = _tip_meshes("tap")
        F3 = HD.index_frames(*HD.POSES["tap"])[3]
        a = math.radians(TAP_ANGLE)
        u = F3[:3, :3] @ np.array([math.sin(a), 0.0, -math.cos(a)])
        v = mi.vertices
        c = v[int(np.argmax(v @ u))]
        ax = F3[:3, 0] - u * (F3[:3, 0] @ u)
        ax /= np.linalg.norm(ax)
        G = np.eye(4)
        G[:3, 0], G[:3, 1], G[:3, 2], G[:3, 3] = ax, np.cross(u, ax), u, c
        _HAND_GEOM["tap"] = HD.palm_in_flange() @ G
    return _HAND_GEOM["tap"]


def tap_point() -> np.ndarray:
    """Where the index pulp meets the glass (flange frame)."""
    return tap_frame()[:3, 3]


def tap_q(p_desk: np.ndarray, n_desk: np.ndarray, up_desk: np.ndarray, hover: float = 0.0,
          return_angle: bool = False):
    """Operator pose with the index pulp on the screen point p (screen normal n, screen 'up' up_desk), hovering
    `hover` mm off the glass.  The finger may meet the glass from any direction in the glass plane (psi = the
    turn of the finger's axis from screen-up about the normal); the 5-axis arm reaches an exact touch only
    for isolated psi: both families (finger down / up the screen) are searched, the hand-above one first."""
    G = tap_frame()
    Gi = np.linalg.inv(G)
    n = np.asarray(n_desk, float)
    up = np.asarray(up_desk, float)
    side = np.cross(n, up)
    o = np.asarray(p_desk, float) + n * hover

    def at(psi):
        W = np.eye(4)
        x = math.cos(psi) * up + math.sin(psi) * side
        W[:3, 0], W[:3, 1], W[:3, 2], W[:3, 3] = x, np.cross(-n, x), -n, o
        Fn = W @ Gi
        return operator_q(o, Fn[:3, 0], G[:3, 3], Fn[:3, 2])

    def refine(r, psi, spans=(2.0, 0.4, 0.08)):
        for span in spans:
            for d in np.radians(np.linspace(-span, span, 9)):
                rr = at(psi + d)
                if (not rr.ok, rr.tilt_err) < (not r.ok, r.tilt_err):
                    r, psi_new = rr, psi + d
                    psi = psi_new
        return r, psi

    # two families of exact touches: the finger pointing down the screen (hand above the touch point, as a
    # person reaches over a phone held in front: preferred) and pointing up it (hand below: the screen's top)
    cands = []
    for lo, hi in ((90.0, 270.0), (-90.0, 90.0)):
        best = None
        for psi in np.radians(np.arange(lo, hi + 1e-6, 2.0)):
            r = at(psi)
            if best is None or (not r.ok, r.tilt_err) < (not best[0].ok, best[0].tilt_err):
                best = (r, psi)
        cands.append(refine(*best))
    exact = [c for c in cands if c[0].ok and c[0].tilt_err < 0.3]
    r, psi = exact[0] if exact else min(cands, key=lambda c: (not c[0].ok, c[0].tilt_err))
    psi = (psi + math.pi) % (2 * math.pi) - math.pi
    return (r, math.degrees(psi)) if return_angle else r


def pinch_frame() -> np.ndarray:
    """Pinch frame in the flange frame, from the fingertip meshes in the pinch pose: origin midway between the
    closest points of the two fingertips, z = thumb -> index, x = in the flag plane away from the palm."""
    if "pinch" not in _HAND_GEOM:
        mi, mt = _tip_meshes("pinch")
        cm = trimesh.collision.CollisionManager()
        cm.add_object("thumb", mt)
        dist, data = cm.min_distance_single(mi, return_data=True)
        pt, pi = data.point("thumb"), data.point("__external")
        z = (pi - pt) / np.linalg.norm(pi - pt)
        mid = 0.5 * (pi + pt)
        d = mid - np.array([50.0, 0.0, 0.0])
        x = d - z * (d @ z)
        x /= np.linalg.norm(x)
        G = np.eye(4)
        G[:3, 0], G[:3, 1], G[:3, 2], G[:3, 3] = x, np.cross(z, x), z, mid
        _HAND_GEOM["pinch"] = HD.palm_in_flange() @ G
        _HAND_GEOM["pinch_gap"] = float(dist)
    return _HAND_GEOM["pinch"]


def pinch_gap() -> float:
    pinch_frame()
    return float(_HAND_GEOM["pinch_gap"])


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


def _grip_try(H: np.ndarray, side: float, phi: float, rho: float) -> K.IKResult:
    G = pinch_frame()
    Fl = _flag_frame(H @ K.rotz(rho), side, phi)
    Fn = Fl @ np.linalg.inv(G)
    return operator_q(Fl[:3, 3], Fn[:3, 0], G[:3, 3], Fn[:3, 2])


def _grip_key(r: K.IKResult) -> Tuple[bool, float]:
    return (not r.ok, round(r.tilt_err, 3))


def grip_head_q(H: np.ndarray, grasp: Optional[Tuple[float, float]] = None, rho: Optional[float] = None,
                return_frame: bool = False):
    """Operator pose that pinches the sleeve flag of the head at frame H between the index and thumb pads.

    The hand's pinch frame (pinch_frame) goes on the flag's pinch point with its axis along the flag normal;
    the grasp = (side, phi): which flag face the index presses and the turn of the hand about the flag
    normal.  The round magnetic head seats at any turn about its own axis (rho), in the port and in the dock,
    so rho is free at every place; the grasp is fixed once the head is pinched (default: GRASP, which is
    chosen for the port and the dock together, see choose_grasp).  A 5-axis arm reaches a 6-D grasp only
    for some rho: rho is searched (2 deg grid, then refined) for the least tilt error (0 = exact)."""
    side, phi = GRASP if grasp is None else grasp
    rhos = np.radians(np.arange(0.0, 360.0, 4.0)) if rho is None else [rho]
    best = None
    for rh in rhos:
        r = _grip_try(H, side, phi, rh)
        if best is None or _grip_key(r) < _grip_key(best[0]):
            best = (r, rh)
    r, rh = best
    if rho is None:
        for span in (4.0, 0.8, 0.16):
            for d in np.radians(np.linspace(-span, span, 9)):
                rr = _grip_try(H, side, phi, rh + d)
                if _grip_key(rr) < _grip_key(r):
                    r, rh_new = rr, rh + d
                    rh = rh_new
    if return_frame:
        return r, {"side": side, "phi_deg": round(math.degrees(phi), 2), "rho_deg": round(math.degrees(rh) % 360.0, 2)}
    return r


# grasp of the flag held from the dock to the port and back: index on the +x face (side +1) or -x face,
# hand turned phi about the flag normal; set by choose_grasp() (desk.analysis checks it)
GRASP: Tuple[float, float] = (1.0, 0.0)


def choose_grasp(step: float = 10.0) -> Tuple[float, float]:
    """The grasp for which the port (head 12 mm out and seated) and the dock are all reached with the least
    worst tilt error, among those whose hand pose is clear of the phone, the holder and the desk."""
    qh, Tp = hold_pose()
    Hs = [port_frame(Tp) @ K.tr(0, 0, -12.0), port_frame(Tp), dock_frame()]
    res = []
    for side in (1.0, -1.0):
        for phi in np.radians(np.arange(-180.0, 180.0, step)):
            worst = 0.0
            for H in Hs:
                r = grip_head_q(H, (side, phi))
                worst = max(worst, 1e3 if not r.ok else r.tilt_err)
                if worst > 5.0:
                    break
            res.append((worst, side, phi))
    res.sort()
    return res


def _flag_frame(H: np.ndarray, side: float, phi: float) -> np.ndarray:
    """Frame on the flag's pinch point: z = side * head x (flag normal), x = cos(phi) head y + sin(phi) head z."""
    R = np.eye(4)
    z = side * np.array([1.0, 0, 0])
    x = np.array([0.0, math.cos(phi), math.sin(phi)])
    R[:3, 0], R[:3, 1], R[:3, 2] = x, np.cross(z, x), z
    return H @ K.tr(*D.SLEEVE.pinch) @ R


def dock_frame() -> np.ndarray:
    """Head frame in the dock: the seat frame (desk.cad.dock_seat_T) on the dock foot; the head turns freely
    about its axis there (grip_head_q picks the turn)."""
    dx, dy = D.DESK.dock
    return K.tr(dx, dy, 0) @ C.dock_seat_T()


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


REST_Q = (-60.0, 130.0, -110.0, -60.0, 0.0)  # operator parked: folded up and turned aside, clear of the desk and of
                                             # the eyes' view of the screen (desk.analysis)
PEEL_DEG = 25.0           # unplugging: the head is tipped this far about its magnet face's edge (peel_frame)


def peel_frame(H: np.ndarray, rho: float, deg: float = PEEL_DEG) -> np.ndarray:
    """Head frame tipped `deg` about the edge of its magnet face, the way a person takes a magnetic plug off:
    the index pad pushes the flag along its normal toward the thumb side (the index is on the head's +x face,
    turned by rho, with GRASP side +1), and the head turns about the face edge on the thumb side.  The push
    needs no friction (it goes into the index pad), and the magnet lets go at a fraction of the straight pull.
    (Tipping it the other way, pushed by the rigid thumb, folds the elbow past its limit: desk.analysis.)"""
    a = CH.HEAD_FACE_D / 2
    s = -GRASP[0]
    Hr = H @ K.rotz(rho)
    return Hr @ K.tr(s * a, 0, 0) @ K.roty(-s * math.radians(deg)) @ K.tr(-s * a, 0, 0)


def desk_items(scene: str = "tap", head_out: float = 6.0, hand_pose: Optional[str] = None) -> List[Item]:
    """The whole desk. scene: 'tap' (finger on the screen), 'plug' (hand putting the cable head on the port,
    head_out mm before it seats), 'peel' (the head tipped PEEL_DEG off the port), 'dock' (hand on the head in
    the dock), 'rest'.  hand_pose: the hand's pose instead of the scene's own (e.g. 'open' at the port)."""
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
    cable_end = (C.CABLE_HOLE[0], C.CABLE_HOLE[1], 0)
    if scene == "plug":
        Hh = port_frame(Tp) @ K.tr(0, 0, -head_out)                # head_out mm before the magnet takes it
        r, g = grip_head_q(Hh, return_frame=True)
        it += cable_items(Hh @ K.rotz(math.radians(g["rho_deg"])), cable_end)
    elif scene == "peel":
        rho = math.radians(grip_head_q(port_frame(Tp), return_frame=True)[1]["rho_deg"])
        Hp = peel_frame(port_frame(Tp), rho) @ K.tr(0, 0, -head_out)
        r = grip_head_q(Hp, rho=0.0)
        it += cable_items(Hp, cable_end)
    else:
        if scene == "tap":
            p = c + xp * 8.0 - yp * 30.0                      # lower half: the hand reaches over from above
            r = tap_q(p, n, yp)
        Hd = dock_frame() @ K.tr(0, 0, -(head_out if scene == "dock" else 0.0))
        rho = grip_head_q(dock_frame(), return_frame=True)[1]["rho_deg"]   # the head rests in the dock at this turn
        if scene == "dock":
            r = grip_head_q(Hd, rho=math.radians(rho))
        elif scene != "tap":
            r = K.IKResult(np.radians(REST_Q), True, 0.0)
        it += cable_items(Hd @ K.rotz(math.radians(rho)), cable_end)
    if hand_pose is None:
        hand_pose = "pinch" if scene in ("plug", "dock", "peel") else ("rest" if scene == "rest" else "tap")
    it += arm_items("operator", r.q, K.base_T("operator"), hand_pose=hand_pose)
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
