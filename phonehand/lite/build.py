"""Build the low-cost edition: STL / STEP, parts list, 1:1 A4 template, collision check, pictures -> out/lite/.

    python -m phonehand.lite.build            # everything
    python -m phonehand.lite.build --check    # collision check only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cadquery as cq
import numpy as np
import trimesh

from ..cad.build import to_mesh
from ..cad.lib import box, cyl_y, cyl_z
from . import cad as C
from . import kin as K
from . import params as L

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "lite")
WHITE, GREY, DARK, METAL, WOOD, COPPER = ((.93, .93, .91), (.62, .65, .69), (.09, .09, .1), (.55, .56, .58),
                                          (.72, .58, .42), (.72, .43, .25))
PETG_G_CM3 = 1.27

# (item, spec, qty, unit price in RMB, where the price comes from)
SO = "SO-ARM100 官方清单的淘宝价"
EST = "估计，下单前比价"
BOM = [
    ("ESP32-S3 摄像头开发板", "ESP32-S3-WROOM-1 N16R8（16 MB 闪存 + 8 MB PSRAM），配 OV5640 500 万像素镜头（手动调焦，不要自动对焦款）", 1, 90, EST),
    ("总线舵机", "飞特 STS3215，7.4 V 版，减速比 1:345（C001），带舵盘和螺丝", 2, 98, SO),
    ("总线舵机驱动板", "微雪 Bus Servo Adapter (A) 或同类（TTL 半双工，带串口针脚）", 1, 27, SO),
    ("抬笔小舵机", "MG90S 或 SG90（9 g）", 1, 10, EST),
    ("无线充电发射模块", "Qi 5 W 裸板，5 V 输入，线圈直径 ≤ 50 mm，带异物检测", 1, 25, EST),
    ("MOS 管开关模块", "3.3 V 能触发、5 V 3 A 以上，输出端是独立的 OUT+ / OUT−", 1, 4, EST),
    ("热敏电阻", "10 kΩ B3950 珠状，另配 10 kΩ 电阻 ×2、1000 µF 电容 ×1", 1, 2, EST),
    ("5 V 电源", "5 V 8 A，三脚插头带接地，正规品牌", 1, 40, EST),
    ("保险丝和电源线", "插片保险丝座 ×2，配 5 A、3 A 保险丝各 1；AWG18 红黑硅胶线各 1 m；3 位以上接线端子 ×2", 1, 10, EST),
    ("导电触控笔", "整支金属、软导电笔头，笔杆 Ø8 mm，截成 68 mm", 1, 8, EST),
    ("弹簧", "线径 0.4，外径 9，自由长 35 mm，12 圈", 1, 1, EST),
    ("2020 铝型材", "350 mm，配 4 个 M3 T 形螺母", 1, 10, EST),
    ("底板", "A4 或更大的木板，厚 ≥ 15 mm", 1, 10, EST),
    ("螺丝、扎带、杜邦线、防滑硅胶条、泡棉胶带", "M3×8 ×24，M3×20 ×4，M4×16 木螺丝 ×12", 1, 15, EST),
    ("PETG 耗材", "约 400 g（含支撑）", 1, 25, EST),
]


class Item:
    def __init__(self, name, mesh, color, T=None):
        self.name, self.mesh, self.color = name, mesh.copy(), color
        if T is not None:
            self.mesh.apply_transform(T)


_M: Dict[str, trimesh.Trimesh] = {}


def mesh(name: str) -> trimesh.Trimesh:
    if name not in _M:
        _M[name] = to_mesh(C.PARTS[name][0](), fine=False)
    return _M[name]


def _wp(key: str, w: cq.Workplane) -> trimesh.Trimesh:
    if key not in _M:
        _M[key] = to_mesh(w, fine=False)
    return _M[key]


def rz(deg: float, x=0.0, y=0.0) -> np.ndarray:
    a = math.radians(deg)
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:2, 3] = (x, y)
    return T


def tr(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def sts(up: bool) -> cq.Workplane:
    """STS3215 on its shaft axis, z = 0 at the horn's outer face, case long side toward -x (params.SV_*)."""
    s = 1 if up else -1
    z = lambda a, b: tuple(sorted((-s * a, -s * b)))                            # noqa: E731  depth below the horn
    x0, x1, hw = -L.SHAFT_OFF - C.SL / 2, -L.SHAFT_OFF + C.SL / 2, C.SW / 2
    w = box(x0, x1, -hw, hw, *z(L.SV_LO, L.SV_BACK_LO)).union(box(x0, -10.4, -hw, hw, *z(L.SV_HI, 10)))
    w = w.union(box(-30.0, -20.0, -9.2, 9.2, *z(30, L.SV_REAR))).union(box(-L.SV_CONN[1], -L.SV_CONN[0], -9, 9, *z(30, 44)))   # + plugs
    w = w.union(cyl_z(L.HORN_R, *z(0, L.HORN_T))).union(cyl_z(4.5, *z(0, 6))).union(cyl_z(2.8, *z(-1.6, 1)))
    return w.union(cyl_z(L.HORN_R, *z(L.SV_IDLER - 2, L.SV_IDLER))).union(cyl_z(4.5, *z(30, L.SV_IDLER)))


def micro_servo() -> cq.Workplane:
    """MG90S class, link 2 frame, ears on the bracket face."""
    x1 = C.X_MS + C.MS_SHAFT
    cx = x1 - C.MS_L / 2
    y = C.Y_EAR
    z0, z1 = C.Z_MS - C.MS_W / 2, C.Z_MS + C.MS_W / 2
    w = box(x1 - C.MS_L, x1, y - 6.7, y + 15.9, z0, z1)
    w = w.union(box(cx - C.MS_EAR_L / 2, cx + C.MS_EAR_L / 2, y - 2.5, y, z0, z1))
    return w.union(cyl_y(5.9, y - 10.7, y - 6.7, C.X_MS, C.Z_MS)).union(cyl_y(2.4, y - 14, y - 10, C.X_MS, C.Z_MS))


def lever(tip_z: float) -> trimesh.Trimesh:
    """Servo horn: its end is under the collar's tab."""
    dz = tip_z + (52.0 - L.PEN_LOW_Z) - 1.0 - C.Z_MS                             # tab underside less the horn's radius
    a = math.degrees(math.asin(max(-1.0, min(1.0, dz / L.PEN_ARM))))
    w = box(0, L.PEN_ARM, C.Y_EAR - 14, C.Y_EAR - 12, -1.0, 1.0)
    return to_mesh(w.rotate((0, 0, 0), (0, 1, 0), -a).translate((C.X_MS, 0, C.Z_MS)), fine=False)


BUMP_EDGE = 8.0                              # camera bump: from here to 20 % of the length further down


def phone(w: float, ln: float, t: float, bump: float = 3.0) -> List[Tuple[str, trimesh.Trimesh, tuple]]:
    r = 9.0
    body = box(-w / 2, w / 2, 0, ln, L.DECK_Z, L.DECK_Z + t - .05).edges("|Z").fillet(r)
    if bump > 0:
        body = body.union(box(-w / 2 + 3, w / 2 - 3, ln * 0.8 - BUMP_EDGE, ln - BUMP_EDGE, L.DECK_Z - bump, L.DECK_Z + 1).edges("|Z").fillet(6))
    scr = box(-w / 2 + 2, w / 2 - 2, 2, ln - 2, L.DECK_Z + t - .05, L.DECK_Z + t).edges("|Z").fillet(r - 2)
    return [("phone", to_mesh(body, False), DARK), ("screen", to_mesh(scr, False), (.75, .85, .97))]


def wedge_y(bump: float) -> float:
    """Where on the ramp (from its low end) the edge of a bump this high rests."""
    return (L.DECK_Z - bump - L.DECK_LOW_Z - C.RAMP[0]) / (C.RAMP[1] - C.RAMP[0]) * C.RAMP[2]


def assembly(tip=L.PARK, tip_z: float = L.PEN_UP_Z, ph=(75.0, 160.0, 9.0), bump: float = 3.0) -> List[Item]:
    q1, q2 = K.ik(*tip)
    T1, T2 = rz(q1, L.SX, L.SY), None
    T2 = T1 @ rz(q2, L.L1, 0)
    it = [Item(n, mesh(n), WHITE) for n in ("shoulder_tower", "boom", "mast_foot")]
    it += [Item("deck", mesh("deck"), GREY), Item("camera_tray", mesh("camera_tray"), GREY),
           Item("shoulder_pad", mesh("shoulder_pad"), GREY)]
    yc = min(max(ph[1] / 2, L.COIL_Y[0]), L.COIL_Y[1])
    it.append(Item("coil_carriage", mesh("coil_carriage"), GREY, tr(0, yc, 4.0)))
    it.append(Item("coil", _wp("coil", cyl_z(L.COIL_D / 2, 0, 3).cut(cyl_z(10, -1, 5))), COPPER, tr(0, yc, 4.0 + C.COIL_FLOOR)))
    it.append(Item("bump_wedge", mesh("bump_wedge"), GREY, tr(0, ph[1] - BUMP_EDGE - wedge_y(bump), L.DECK_LOW_Z)))
    it.append(Item("shoulder_servo", _wp("sts_up", sts(True)), DARK, tr(L.SX, L.SY, L.Z_SHOULDER) @ rz(90)))
    it.append(Item("link1", mesh("link1"), WHITE, T1))
    it.append(Item("elbow_lid", mesh("elbow_lid"), GREY, T1))
    it.append(Item("elbow_servo", _wp("sts_down", sts(False)), DARK, T1 @ tr(L.L1, 0, L.Z_ELBOW)))
    it.append(Item("link2", mesh("link2"), WHITE, T2))
    it.append(Item("lift_servo", _wp("micro", micro_servo()), (.15, .3, .62), T2))
    it.append(Item("lever", lever(tip_z), WHITE, T2))
    it.append(Item("pen_collar", mesh("pen_collar"), GREY, T2 @ tr(L.L2, 0, tip_z + 52.0 - L.PEN_LOW_Z)))
    pen = cyl_z(L.PEN_D / 2, 6, L.PEN_L).union(cyl_z(3.0, 0, 6))
    it.append(Item("pen", _wp("pen", pen), METAL, T2 @ tr(L.L2, 0, tip_z)))
    x, y = L.MAST
    it.append(Item("mast", _wp("mast", box(-10, 10, -10, 10, 3, 3 + L.MAST_L)), METAL, tr(x, y, 0)))
    it.append(Item("esp32", _wp("esp", box(-14, 14, -31, 31, -1.6, 0).union(box(-4.2, 4.2, -4.2, 4.2, -9, -1.6))),
                   (.08, .22, .14), tr(0, L.CAM[1], C.Z_BOOM - 14)))
    it += [Item(n, m, c) for n, m, c in phone(*ph, bump=bump)]
    return it


# touching by design: the two parts share a face or a screw joint
MATES = [{"shoulder_servo", "link1"}, {"elbow_servo", "link2"}, {"elbow_servo", "link1"}, {"elbow_servo", "elbow_lid"},
         {"link1", "elbow_lid"}, {"shoulder_servo", "shoulder_tower"}, {"shoulder_servo", "shoulder_pad"},
         {"shoulder_tower", "shoulder_pad"}, {"deck", "coil_carriage"}, {"coil", "coil_carriage"}, {"deck", "bump_wedge"},
         {"mast", "mast_foot"}, {"mast", "boom"}, {"boom", "camera_tray"}, {"esp32", "camera_tray"}, {"link2", "lift_servo"},
         {"lift_servo", "lever"}, {"lever", "pen_collar"}, {"pen", "pen_collar"}, {"pen", "link2"}, {"phone", "screen"},
         {"phone", "deck"}, {"phone", "bump_wedge"}, {"pen", "screen"}, {"pen", "phone"}]


MOVING = {"link1", "elbow_lid", "elbow_servo", "link2", "lift_servo", "lever", "pen_collar", "pen"}


def _hits(items: Sequence[Item], tol: float = 0.5, moving_only: bool = False) -> List[Tuple[str, str, float]]:
    """Overlapping pairs (common volume in mm3 above tol), measured with exact mesh booleans."""
    out = []
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if moving_only and (a.name in MOVING) == (b.name in MOVING):
                continue
            lo = np.maximum(a.mesh.bounds[0], b.mesh.bounds[0])
            hi = np.minimum(a.mesh.bounds[1], b.mesh.bounds[1])
            if np.any(hi - lo <= 0.01):
                continue
            v = trimesh.boolean.intersection([a.mesh, b.mesh], engine="manifold")
            v = 0.0 if v.is_empty else abs(float(v.volume))
            if v > tol:
                out.append((a.name, b.name, round(v, 1)))
    return out


def collisions() -> dict:
    """Every pair of parts over the whole screen area of the widest, longest, thickest and thinnest phone, and
    parked.  Mated pairs are checked too, but only for the volume they share (reported, small by design)."""
    res = {"poses": 0, "unexpected": [], "mated_mm3": {}}
    big, thin = (L.PHONE_W[1], L.PHONE_L[1], L.PHONE_T[1]), (L.PHONE_W[0], L.PHONE_L[0], L.PHONE_T[0])
    poses = [(L.PARK, L.PEN_UP_Z, big)]
    for ph in (big, thin):
        for x in (-ph[0] / 2 + 2, 0.0, ph[0] / 2 - 2):
            for y in (2.0, ph[1] * .3, ph[1] * .5, ph[1] * .75, ph[1] - 2):
                poses.append(((x, y), L.PEN_UP_Z, ph))
                poses.append(((x, y), L.DECK_Z + ph[2] + 0.01, ph))
    for tip, tz, ph in poses:
        for a, b, v in _hits(assembly(tip, tz, ph)):
            if {a, b} in MATES:
                k = f"{a}+{b}"
                res["mated_mm3"][k] = max(v, res["mated_mm3"].get(k, 0.0))
            else:
                res["unexpected"].append([a, b, v, [round(c, 1) for c in tip], round(tz, 1), list(ph)])
        res["poses"] += 1
    # on the way: the pen travels in a curve between points (joint motion), also past the phone's end
    pts = [(-43.0, 2.0), (43.0, 2.0), (43.0, 178.0), (-43.0, 178.0), (0.0, 178.0), L.PARK]
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            qa, qb = np.array(K.ik(*a)), np.array(K.ik(*b))
            for f in (0.17, 0.33, 0.5, 0.67, 0.83):
                tip = K.fk(*(qa + (qb - qa) * f))
                for x, y, v in _hits(assembly(tip, L.PEN_UP_Z, big), moving_only=True):
                    if {x, y} not in MATES:
                        res["unexpected"].append([x, y, v, [round(c, 1) for c in tip], "travel"])
                res["poses"] += 1
    # the longest phones with the highest camera bump: ramp against the mast
    for ln in (165.0, 180.0):
        its = assembly(L.PARK, L.PEN_UP_Z, (80.0, ln, 10.0), bump=5.0)
        res["unexpected"] += [[a, b, v, "bump"] for a, b, v in _hits(its) if {a, b} not in MATES]
        res["poses"] += 1
    return res


def export() -> dict:
    info = {}
    for sub in ("stl", "step"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    for n, (fn, cn, how) in C.PARTS.items():
        w = fn()
        m = to_mesh(w, fine=True)
        m.export(os.path.join(OUT, "stl", n + ".stl"))
        cq.exporters.export(w, os.path.join(OUT, "step", n + ".step"))
        s = w.solids().vals()
        info[n] = {"cn": cn, "material": "PETG", "qty": 1, "group": "lite", "chiral": False, "orient": how,
                   "settings": "0.2 mm 层高, 4 层壁, 30% 填充", "files": {"common": f"stl/{n}.stl"},
                   "volume_mm3": round(float(m.volume), 1), "solids": len(s), "valid": all(x.isValid() for x in s),
                   "watertight": bool(m.is_watertight), "bbox_mm": [round(float(v), 1) for v in np.ptp(m.bounds, axis=0)],
                   "mass_g_est": round(float(m.volume) / 1000 * PETG_G_CM3, 1)}
    json.dump(info, open(os.path.join(OUT, "parts.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "BOM.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["名称", "规格", "数量", "单价(元)", "小计(元)", "价格来源"])
        for n, sp, q, p, src in BOM:
            wr.writerow([n, sp, q, p, q * p, src])
        wr.writerow(["合计", "", "", "", sum(q * p for _, _, q, p, _ in BOM), ""])
    return info


def tag_image(i: int, px: int = 240) -> np.ndarray:
    import cv2
    return cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, px)


def template() -> str:
    """A4 page, 1:1: tags, outlines and screw holes; glued on the board it is drilling jig and camera reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    x0, y0, w, h = L.PAGE
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(y0, y0 + h)
    ax.axis("off")
    ln = dict(fill=False, ec="0.55", lw=0.6)
    ax.add_patch(Rectangle((-L.DECK_HW, -L.STOP_T), 2 * L.DECK_HW, L.DECK_L + L.STOP_T, **ln))
    cy = L.SY - L.SHAFT_OFF
    hl = C.SL / 2 + C.CL + C.W + 13
    ax.add_patch(Rectangle((L.SX - 15.4, cy - hl), 30.8, 2 * hl, **ln))
    ax.add_patch(Rectangle((-30, L.MAST[1] - 16), 60, 40, **ln))
    holes = [(sx * (L.DECK_HW - 5), y) for sx in (-1, 1) for y in (12.0, L.DECK_L - 14)]
    ys = (cy - C.SL / 2 - C.CL - C.W - 6.5, cy + C.SL / 2 + C.CL + C.W + 6.5)
    holes += [(L.SX + sx, y) for sx in (-9, 9) for y in ys]
    holes += [(sx, L.MAST[1] + yy) for sx in (-23, 23) for yy in (-8, 16)]
    for x, y in holes:
        ax.add_patch(Circle((x, y), 1.5, fill=False, ec="k", lw=0.6))
        ax.plot([x - 4, x + 4], [y, y], "k", lw=0.4)
        ax.plot([x, x], [y - 4, y + 4], "k", lw=0.4)
    ax.plot([0, 0], [-L.STOP_T, L.DECK_L], color="0.7", lw=0.4, ls="--")
    s = L.TAG_MM / 2
    for i, (x, y) in L.TAGS.items():
        ax.imshow(tag_image(i), extent=(x - s, x + s, y - s, y + s), cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        ax.text(x, y - s - 4.5, str(i), ha="center", fontsize=6, color="0.4")
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(y0, y0 + h)
    ax.set_aspect("equal")
    # head tag to cut out, and the ruler that proves the scale
    hx, hy = 40.0, -34.0
    ax.imshow(tag_image(L.HEAD_TAG), extent=(hx - s, hx + s, hy - s, hy + s), cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.add_patch(Rectangle((hx - 8.5, hy - 8.5), 17, 17, fill=False, ec="0.5", lw=0.5, ls=":"))
    ax.text(hx + 11, hy, "沿虚线剪下，贴在\n小臂笔座顶面正中", fontsize=7, va="center")
    ax.plot([-60, 0], [-32, -32], "k", lw=0.8)
    for i in range(0, 61, 10):
        ax.plot([-60 + i] * 2, [-32, -29], "k", lw=0.6)
    ax.text(-30, -38, "这条线应正好 60 mm：打印时选“实际大小 / 100%”", ha="center", fontsize=7)
    ax.text(20, 196, "PhoneHand 低成本版 底板模板（A4，1:1）：整张贴在木板上，在十字处钻孔", ha="center", fontsize=8)
    ax.text(0, 60, "手机托台", ha="center", fontsize=8, color="0.5")
    ax.text(L.SX, cy, "肩部舵机座", ha="center", fontsize=8, color="0.5", rotation=90, va="center")
    ax.text(0, L.MAST[1] + 3, "立柱底座", ha="center", fontsize=8, color="0.5")
    p = os.path.join(OUT, "template_A4_1to1.pdf")
    fig.savefig(p)
    fig.savefig(p[:-4] + ".png", dpi=150)
    plt.close(fig)
    return p


def wiring() -> str:
    """Wiring diagram; the pin numbers come from firmware/include/pins.h."""
    import re

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "firmware", "include", "pins.h"), encoding="utf-8").read()
    pin = {k: int(v) for k, v in re.findall(r"#define PIN_(\w+) (\d+)", src)}
    fig, ax = plt.subplots(figsize=(13, 7.6))
    ax.set_xlim(0, 130)
    ax.set_ylim(-2, 76)
    ax.axis("off")

    def block(x, y, w, h, title, sub="", fc="#eef2f7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec="#33415c", lw=1.4))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=12, weight="medium")
        if sub:
            ax.text(x + w / 2, y + h / 2 - 1.8, sub, ha="center", va="center", fontsize=9.5, color="#445")

    def wire(pts, col, text="", at=None, ls="-", ha="center"):
        ax.plot(*zip(*pts), color=col, lw=2, ls=ls, solid_joinstyle="round", zorder=0)
        if text:
            ax.text(*at, text, fontsize=9.5, color=col, ha=ha, va="bottom")
    red, blk, blue, grn = "#c62828", "#222222", "#1565c0", "#2e7d32"
    block(4, 60, 24, 12, "5 V 电源", "8 A，带接地插头", "#fdecea")
    block(40, 24, 26, 28, "ESP32-S3 摄像头板", "看屏幕、发动作\n管充电安全\nWi-Fi 连电脑", "#e8f1fd")
    block(92, 57, 32, 14, "总线舵机驱动板", "一根线串两个舵机\n肩 = 1 号，肘 = 2 号")
    block(92, 38, 32, 10, "抬笔小舵机", "MG90S / SG90")
    block(92, 20, 13, 12, "MOS 开关", "")
    block(112, 20, 15, 12, "无线充模块", "")
    wire([(105, 27), (112, 27)], red, "OUT+", (108.5, 27.2))
    wire([(105, 22.5), (112, 22.5)], blk, "OUT−", (108.5, 19.6))
    ax.text(127.4, 16.2, "无线充模块只接这两根线，它的负极绝不能接公共地，否则关不掉", ha="right", fontsize=9.5, color=red)
    block(92, 3, 32, 10, "热敏电阻 10 kΩ", "贴着手机背面，另一头接地")
    block(4, 5, 26, 12, "金属触控笔", "细软线接地")
    # 5 V rail
    wire([(28, 70), (92, 70)], red, "5 V", (70, 70.4))
    wire([(88, 70), (88, 45), (92, 45)], red)
    wire([(28, 64), (78, 64), (78, 25.5), (92, 25.5)], red, "5 V", (70, 64.4))
    wire([(53, 64), (53, 52)], red, "5V 脚", (53.8, 57), ha="left")
    for y, t in ((70, "保险 5 A"), (64, "保险 3 A")):
        ax.add_patch(FancyBboxPatch((35, y - 1.5), 11, 3, boxstyle="round,pad=0.1", fc="white", ec=red, lw=1.6))
        ax.text(40.5, y, t, ha="center", va="center", fontsize=9.5, color=red)
    # ground
    wire([(16, 60), (16, 17)], blk)
    wire([(16, 36), (40, 36)], blk, "公共地 GND", (28, 36.6))
    ax.text(28, 35.2, "接到这里的有：控制板、舵机\n驱动板、抬笔小舵机、MOS\n输入侧、热敏电阻、金属笔。\n无线充模块不接。", fontsize=8.5, color=blk, ha="center", va="top")
    # signals
    wire([(66, 49), (83, 49), (83, 61), (92, 61)], blue, f"TX = {pin['BUS_TX']}\nRX = {pin['BUS_RX']}", (66.8, 49.6), ha="left")
    wire([(66, 41), (92, 41)], blue, f"{pin['PEN']}", (70, 41.3))
    wire([(66, 28), (92, 28)], grn, f"{pin['CHARGE']}", (70, 28.3))
    wire([(53, 24), (53, 8), (92, 8)], grn, f"{pin['NTC']}", (54, 8.5), ha="left")
    ax.text(65, 74.5, "低成本版接线图", ha="center", fontsize=15)
    ax.text(54, 14, f"另加两个 10 kΩ 电阻：\n{pin['CHARGE']} 脚对地；{pin['NTC']} 脚对 3V3", fontsize=9.5, color=grn)
    ax.text(4, -1.6, "5 V 和 GND 主线用 AWG18 粗线，杜邦线只接信号；保险丝尽量靠近电源；电源进线处并一个 1000 µF 电容。\n通电前先核对你手上那块板的引脚图；电源和 USB 线不要同时插。", fontsize=9.5, color="#555")
    p = os.path.join(OUT, "img", "wiring.png")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def picture(path: str, items: List[Item], cam, focus, size=(2000, 1500), angle=30.0, tex: Optional[np.ndarray] = None):
    import pyvista as pv
    pv.OFF_SCREEN = True
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background("#eeece8", top="#cfd6de")
    x0, y0, w, h = L.PAGE
    p.add_mesh(pv.Box(bounds=(x0 - 25, x0 + w + 15, y0 - 5, y0 + h + 5, -9.5, -0.4)), color=WOOD, pbr=True, roughness=.8)
    page = pv.Plane(center=(x0 + w / 2, y0 + h / 2, -0.2), direction=(0, 0, 1), i_size=w, j_size=h, i_resolution=1, j_resolution=1)
    png = os.path.join(OUT, "template_A4_1to1.png")
    if os.path.exists(png):
        p.add_mesh(page, texture=pv.read_texture(png), ambient=.35, diffuse=.7)
    p.add_mesh(pv.Box(bounds=(-520, 560, -420, 620, -40, -9.6)), color=(.42, .36, .31), pbr=True, roughness=.9)
    for i in items:
        if i.name == "screen" and tex is not None:
            b = i.mesh.bounds
            pl = pv.Plane(center=((b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2, b[1][2] + .1), direction=(0, 0, 1),
                          i_size=b[1][0] - b[0][0], j_size=b[1][1] - b[0][1], i_resolution=1, j_resolution=1)
            p.add_mesh(pl, texture=pv.Texture(np.ascontiguousarray(tex)), ambient=.6, diffuse=.45)
            continue
        m = pv.wrap(i.mesh).compute_normals(split_vertices=True, feature_angle=35)
        p.add_mesh(m, color=i.color, pbr=True, metallic=.5 if i.color in (METAL, COPPER) else 0., roughness=.4, smooth_shading=True)
    for pos, k in (((600, -700, 900), 1.6), ((-800, -300, 600), .8), ((-100, 900, 700), .7)):
        lt = pv.Light(position=pos, focal_point=(30, 90, 40), intensity=k, light_type="scene light")
        p.add_light(lt)
    p.add_light(pv.Light(light_type="headlight", intensity=.25))
    try:
        p.enable_ssao(radius=8, bias=.5, kernel_size=64)
    except Exception:                                                # noqa: BLE001
        pass
    p.enable_anti_aliasing("ssaa")
    p.camera.position, p.camera.focal_point, p.camera.up, p.camera.view_angle = cam, focus, (0, 0, 1), angle
    p.screenshot(path)
    p.close()


def pictures() -> List[str]:
    from ..sim.phone_ui import Phone
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    tex = Phone().render(0.5)
    a = os.path.join(OUT, "img", "overview.png")
    b = os.path.join(OUT, "img", "tap.png")
    ph = (75.0, 160.0, 9.0)
    picture(a, assembly((5.0, 105.0), L.PEN_UP_Z, ph), (480, -640, 480), (28, 88, 128), tex=tex)
    picture(b, assembly((14.0, 128.0), L.DECK_Z + 9.0, ph), (-190, -170, 190), (30, 100, 48), tex=tex)
    return [a, b]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="collision check only")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.check:
        info = export()
        print(f"{len(info)} parts, {sum(i['mass_g_est'] for i in info.values()):.0f} g;",
              "all valid" if all(i["valid"] and i["watertight"] and i["solids"] == 1 for i in info.values()) else "PROBLEM")
        print("BOM total:", sum(q * p for _, _, q, p, _ in BOM), "RMB")
        template()
        wiring()
        pictures()
    c = collisions()
    json.dump(c, open(os.path.join(OUT, "collisions.json"), "w"), indent=1)
    print("collision check:", c["poses"], "poses,", len(c["unexpected"]), "unexpected overlaps")
    for u in c["unexpected"][:12]:
        print("  ", u)


if __name__ == "__main__":
    main()
