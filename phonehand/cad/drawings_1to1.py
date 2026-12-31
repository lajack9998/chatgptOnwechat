"""1:1 工程图：每个打印件一张 A3 图纸（第三角投影），从 STEP 精确模型计算隐藏线 -> out/drawings_1to1.pdf

    python -m phonehand.cad.drawings_1to1            # 全部零件（4 进程并行，约几分钟）
    python -m phonehand.cad.drawings_1to1 capstan --out capstan.pdf    # 只出某几个零件（必须另给 --out）
    python -m phonehand.cad.drawings_1to1 --root phonehand/out/desk    # 桌面双臂版（out/desk/step + parts.json）

每张图：主视图 / 俯视图 / 右视图（可见线实线、隐藏线虚线，按真实比例），轴测图（示意，不按比例），
外形尺寸，孔表（每个孔的编号、直径、深度、相对该视图基准角的坐标），标题栏（名称、材料、数量、质量、
比例、打印设置），以及一根 100 mm 校验比例尺。能放下的零件都是 1:1；放不下的按 1:2（图上写明）。
打印时选“实际大小 / 100%”，不要选“适合页面”，打印后用比例尺量一下是否正好 100 mm。
左手镜像件不单独出图（图上注明“另有左手镜像件”）；单独设计的左手件（如 roll_wedge_left）有自己的图。
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
# --root picks another build folder (e.g. out/desk); the pool workers read it from the environment
OUT = os.environ.get("PHONEHAND_DRAW_ROOT") or OUT
PAPER = (420.0, 297.0)                 # A3 landscape, mm
STRIP = 138.0                          # right-hand column: iso view, hole table, title block
MARGIN = 10.0
GAP = 24.0                             # between views (room for dimensions)

_CJK = [p for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    "C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc") if os.path.exists(p)]
if _CJK:
    font_manager.fontManager.addfont(_CJK[0])
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=_CJK[0]).get_name()
plt.rcParams["axes.unicode_minus"] = False

MM = 72.0 / 25.4                       # points per mm

# ----------------------------------------------------------------------------- names
_TOK = [("forearm_cover_front", "前臂外壳（前）"), ("forearm_cover_rear", "前臂外壳（后）"),
        ("forearm_tray_front", "前臂底板（前）"), ("forearm_tray_rear", "前臂底板（后）"),
        ("forearm_deck", "前臂舵机架"), ("forearm_wrist_fork", "前臂腕叉"), ("wrist_ring", "腕部十字环"),
        ("wrist_lug_radial", "腕耳（桡侧）"), ("wrist_lug_ulnar", "腕耳（尺侧）"), ("palm_dorsal", "手掌（手背半）"),
        ("palm_palmar", "手掌（掌心半）"), ("thenar_cover", "大鱼际外壳"), ("thumb_cmc_yoke", "拇指腕掌关节叉座"),
        ("thumb_metacarpal", "拇指掌骨"), ("shoulder_saddle", "肩部鞍座"), ("shoulder_turret", "肩部转塔"),
        ("shoulder_yaw_housing", "肩部偏航壳体"), ("pinion_pitch", "俯仰小齿轮"), ("pinion_yaw", "偏航小齿轮"),
        ("pitch_spacer_plain", "俯仰垫圈（平）"), ("pitch_spacer_sector", "俯仰垫圈（扇形）"), ("yaw_retainer", "偏航挡圈"),
        ("roll_wedge", "横滚楔块"), ("stand_base", "底座"), ("stand_column", "立柱"), ("mast_base", "眼睛立杆底座"),
        ("neck_base", "颈部底座"), ("neck_yoke", "颈部叉架"), ("eye_housing_front", "眼睛外壳（前）"),
        ("eye_housing_back", "眼睛外壳（后）"), ("phone_bumper", "手机防滑保护壳"), ("charger_dock", "充电线座"),
        ("charger_sleeve", "磁吸线头套"), ("capstan", "肌腱绞盘"), ("pushrod_horn", "推杆舵盘"),
        ("sheath_stop_bar", "护套挡条"), ("abd_servo_strap", "外展舵机压条"),
        # desk edition (phonehand/desk)
        ("desk_base_foot", "底座脚（J1 舵机座）"), ("desk_base_pad", "J1 舵机垫块"), ("desk_shoulder_lid", "肩塔后盖"), ("desk_shoulder", "肩塔转台（J2 舵机座）"),
        ("desk_upper_arm_lid", "大臂底盖"), ("desk_upper_arm", "大臂（J3 舵机座）"), ("desk_forearm_lid", "小臂底盖"),
        ("desk_forearm", "小臂（J4 舵机座）"), ("desk_wrist_lid", "手腕底盖"), ("desk_wrist", "手腕（J5 舵机座）"),
        ("desk_joint_cap", "关节圆盖（深色）"), ("desk_clamp_rail", "手机夹主体"), ("desk_clamp_jaw", "手机夹爪"),
        ("desk_clamp_pad", "手机夹软垫"), ("desk_palm_dorsal", "手掌（手背壳）"), ("desk_palm_palmar", "手掌（掌心壳，含拇指根叉）"),
        ("desk_index_yoke", "食指指根叉"), ("desk_index_proximal", "食指近节"), ("desk_index_middle", "食指中节"),
        ("desk_index_distal", "食指远节（指尖芯）"), ("desk_index_pad", "食指指肚（磁性硅胶，浇注）"), ("desk_index_nail", "食指指甲"),
        ("desk_index_pad_mold", "食指指肚浇注模"), ("desk_thumb", "拇指（掌骨 + 近节一体）"), ("desk_thumb_distal", "拇指远节（指尖芯）"),
        ("desk_thumb_pad", "拇指指肚（磁性硅胶，浇注）"), ("desk_thumb_nail", "拇指指甲"), ("desk_thumb_pad_mold", "拇指指肚浇注模"),
        ("desk_spool", "肌腱卷筒"), ("desk_wrist_hub", "手腕连接盘（装在 J5 舵盘上）"), ("desk_dock", "充电线座（吊挂式）"), ("desk_riser", "操作臂垫高座"), ("desk_sleeve", "磁吸线头夹片（桌面版）"),
        ("desk_mast_base", "眼睛立杆底座"), ("desk_mast_head", "眼睛立杆顶座")]
_FINGER = {"index": "食指", "middle": "中指", "ring": "无名指", "little": "小指", "thumb": "拇指"}
_SEG = {"proximal": "近节", "middle": "中节", "distal": "远节", "nail": "指甲", "pad": "指腹（磁性硅胶，浇注）", "pad_mold": "指腹浇注模", "yoke": "掌指关节叉座"}


def cn_name(name: str) -> str:
    try:                                   # a build may name its own parts ("cn" in parts.json)
        with open(os.path.join(OUT, "parts.json"), encoding="utf-8") as f:
            return json.load(f)[name]["cn"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    side = "（左臂）" if name.endswith("_left") else "（右臂）" if name.endswith("_r") else ""
    base = name[:-5] if name.endswith("_left") else name[:-2] if name.endswith("_r") else name
    for k, v in _TOK:                      # exact names first (desk_thumb vs desk_thumb_distal, ..._pad vs ..._pad_mold)
        if base == k:
            return v + side
    for k, v in sorted(_TOK, key=lambda kv: -len(kv[0])):
        if name.startswith(k):
            return v + side
    f, _, seg = name.partition("_")
    if f in _FINGER and seg in _SEG:
        return _FINGER[f] + _SEG[seg]
    return name


# ----------------------------------------------------------------------------- geometry
def _hlr(shape, n, x, hidden=True):
    import cadquery as cq
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    a = HLRBRep_Algo()
    a.Add(shape.wrapped)
    a.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*x))))
    a.Update()
    a.Hide()
    h = HLRBRep_HLRToShape(a)

    def pts(comp):
        out = []
        if comp is None or comp.IsNull():
            return out
        for e in cq.Shape.cast(comp).Edges():
            k = 2 if e.geomType() == "LINE" else max(6, int(e.Length() / 0.25))
            out.append(np.array([p.toTuple() for p in e.positions(np.linspace(0, 1, k))])[:, :2])
        return out
    vis = pts(h.VCompound()) + pts(h.OutLineVCompound()) + pts(h.Rg1LineVCompound())
    hid = (pts(h.HCompound()) + pts(h.OutLineHCompound())) if hidden else []
    return vis, hid


def _holes(shape) -> List[dict]:
    """Cylindrical holes (concave cylinders whose faces together go round >= 300 deg), merged per axis."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cylinder
    groups: List[dict] = []
    for f in shape.Faces():
        ad = BRepAdaptor_Surface(f.wrapped)
        if ad.GetType() != GeomAbs_Cylinder:
            continue
        cyl = ad.Cylinder()
        r = cyl.Radius()
        ax = cyl.Axis()
        loc = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
        d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
        u0, u1, v0, v1 = BRepTools.UVBounds_s(f.wrapped)
        sgn = 1.0 if (d @ np.array([1e-3, 1e-2, 1.0])) >= 0 else -1.0
        # a hole's surface faces its axis: the face is reversed against the cylinder's natural (outward) normal
        from OCP.TopAbs import TopAbs_REVERSED
        inward = (f.wrapped.Orientation() == TopAbs_REVERSED) != (not cyl.Position().Direct())
        if not inward:                                       # convex: a boss or a pin, not a hole
            continue
        if r > 15.0:
            continue
        a0, a1 = sorted((sgn * (float(loc @ d) + v0), sgn * (float(loc @ d) + v1)))
        d = sgn * d
        foot = loc - (loc @ d) * d                           # the axis line's point closest to the origin
        for g in groups:
            if abs(g["r"] - r) < 0.01 and abs(abs(g["d"] @ d) - 1) < 1e-4 and np.linalg.norm(g["foot"] - foot) < 0.02 \
                    and a0 <= g["a1"] + 0.05 and a1 >= g["a0"] - 0.05:
                g["span"] += (u1 - u0)
                g["a0"], g["a1"] = min(g["a0"], a0), max(g["a1"], a1)
                break
        else:
            groups.append({"r": r, "d": d, "foot": foot,
                           "span": u1 - u0, "a0": a0, "a1": a1})
    out = []
    for g in groups:
        if g["span"] < np.radians(300):
            continue
        mid = g["foot"] + g["d"] * (0.5 * (g["a0"] + g["a1"]))
        out.append({"dia": 2 * g["r"], "depth": g["a1"] - g["a0"], "d": g["d"], "p": mid})
    return out


def _basis(ext):
    """Front view looks along the part's thinnest axis, with its longest axis horizontal."""
    order = np.argsort(-np.asarray(ext))
    ea, eb = np.eye(3)[order[0]], np.eye(3)[order[1]]
    ec = np.cross(ea, eb)
    return ea, eb, ec


def compute(name: str) -> dict:
    import cadquery as cq
    shape = cq.importers.importStep(os.path.join(OUT, "step", f"{name}.step")).val()
    bb = shape.BoundingBox()
    ext = (bb.xlen, bb.ylen, bb.zlen)
    ea, eb, ec = _basis(ext)
    views = {"front": (ec, ea), "top": (eb, ea), "right": (ea, -ec)}
    res = {"name": name, "ext": ext, "views": {}, "holes": []}
    for k, (n, x) in views.items():
        vis, hid = _hlr(shape, n, x)
        y = np.cross(n, x)
        res["views"][k] = {"vis": vis, "hid": hid, "n": n, "x": x, "y": y}
    iso_n = (ea + eb + ec) / np.sqrt(3)
    iso_x = np.cross(ec, iso_n)
    iso_x = iso_x / np.linalg.norm(iso_x)
    vis, _ = _hlr(shape, iso_n, iso_x, hidden=False)
    res["iso"] = vis
    try:
        res["holes"] = _holes(shape)
    except Exception as e:                       # noqa: BLE001 - drawing still useful without the table
        res["holes_err"] = str(e)
    return res


# ----------------------------------------------------------------------------- drawing
def _bbox(lines) -> Tuple[np.ndarray, np.ndarray]:
    P = np.vstack(lines)
    return P.min(0), P.max(0)


def _dim(ax, p0, p1, off, text, horizontal=True, fs=8):
    """Linear dimension between p0 and p1 (paper mm), offset `off` (mm) away from the part."""
    (x0, y0), (x1, y1) = p0, p1
    kw = dict(color="black", lw=0.35)
    if horizontal:
        yl = y0 + off
        ax.plot([x0, x0], [y0 + np.sign(off) * 1.0, yl + np.sign(off) * 1.5], **kw)
        ax.plot([x1, x1], [y1 + np.sign(off) * 1.0, yl + np.sign(off) * 1.5], **kw)
        ax.annotate("", (x0, yl), (x1, yl), arrowprops=dict(arrowstyle="<|-|>", lw=0.35, mutation_scale=6, color="k"))
        ax.text((x0 + x1) / 2, yl + 0.8, text, ha="center", va="bottom", fontsize=fs)
    else:
        xl = x0 + off
        ax.plot([x0 + np.sign(off) * 1.0, xl + np.sign(off) * 1.5], [y0, y0], **kw)
        ax.plot([x1 + np.sign(off) * 1.0, xl + np.sign(off) * 1.5], [y1, y1], **kw)
        ax.annotate("", (xl, y0), (xl, y1), arrowprops=dict(arrowstyle="<|-|>", lw=0.35, mutation_scale=6, color="k"))
        ax.text(xl - 0.8, (y0 + y1) / 2, text, ha="right", va="center", rotation=90, fontsize=fs)


def _sizes(res):
    bbs = {k: _bbox(v["vis"] + v["hid"]) for k, v in res["views"].items()}
    W = bbs["front"][1][0] - bbs["front"][0][0]
    H = bbs["front"][1][1] - bbs["front"][0][1]
    D = bbs["right"][1][0] - bbs["right"][0][0]
    return bbs, W, H, D


def _fits(res, s, aw, ah, gap):
    _, W, H, D = _sizes(res)
    return s * (W + D) + 3 * gap <= aw and s * (H + D) + 3 * gap <= ah


def _place(res, s, x0, y0, aw, ah, gap):
    """Lower-left paper corner of each view (third-angle), the whole set centred in the box."""
    bbs, W, H, D = _sizes(res)
    used_w, used_h = s * (W + D) + gap, s * (H + D) + gap
    ox = x0 + gap + (aw - 2 * gap - used_w) / 2
    oy = y0 + gap + (ah - 2 * gap - used_h) / 2
    org = {"front": np.array([ox, oy]), "top": np.array([ox, oy + s * H + gap]), "right": np.array([ox + s * W + gap, oy])}
    return {k: (org[k], bbs[k][0]) for k in org}


AREA = (MARGIN + 3, MARGIN + 12, PAPER[0] - 2 * MARGIN - STRIP - 6, PAPER[1] - 2 * MARGIN - 24)


def _layout(res) -> Tuple[float, Dict[str, np.ndarray]]:
    x0, y0, aw, ah = AREA
    for s in (1.0, 0.5, 0.2, 0.1):
        for gap in (GAP, 17.0):
            if _fits(res, s, aw, ah, gap):
                return s, _place(res, s, x0, y0, aw, ah, gap)
    return s, _place(res, s, x0, y0, aw, ah, GAP)


def _plan(res):
    """(true-scale set, enlarged set or None): each is (scale, placement, gap)."""
    x0, y0, aw, ah = AREA
    s, org = _layout(res)
    if s < 1.0:
        return (s, org, GAP), None
    _, W, H, D = _sizes(res)
    g1 = 12.0
    w1, h1 = W + D + 3 * g1, H + D + 3 * g1
    for k in (10.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0):
        if _fits(res, k, aw, ah - h1, GAP):
            true = (1.0, _place(res, 1.0, x0, y0, w1, h1, g1), g1)
            big = (k, _place(res, k, x0, y0 + h1, aw, ah - h1, GAP), GAP)
            return true, big
    return (s, org, GAP), None


NAMES = {"front": "主视图", "top": "俯视图", "right": "右视图"}


def _tag_holes(res):
    """Name every hole after the first view it is seen end-on in (front, top, right); returns table rows."""
    rows = []
    letters = iter([chr(c) for c in range(65, 91) if chr(c) not in "IO"] + [f"A{i}" for i in range(1, 99)])
    for k, v in res["views"].items():
        lo = _bbox(v["vis"] + v["hid"])[0]
        for h in res.get("holes", []):
            if h.get("tag") or abs(abs(h["d"] @ v["n"]) - 1) > 1e-3:
                continue
            h["tag"], h["view"] = next(letters), k
            h["c2"] = np.array([h["p"] @ v["x"], h["p"] @ v["y"]])
            rows.append((h["tag"], h, NAMES[k], tuple(h["c2"] - lo)))
    return rows


def _draw_set(ax, res, s, org, dims=True, tags=True, label=""):
    for k, v in res["views"].items():
        o, lo = org[k]
        T = lambda P: (P - lo) * s + o                          # noqa: E731
        lw_v = (0.35 if s >= 1 else 0.25) * MM
        for P in v["hid"]:
            Q = T(P)
            ax.plot(Q[:, 0], Q[:, 1], color=(0.4, 0.4, 0.4), lw=0.15 * MM, ls=(0, (3, 1.5)))
        for P in v["vis"]:
            Q = T(P)
            ax.plot(Q[:, 0], Q[:, 1], color="black", lw=lw_v, solid_capstyle="round")
        hi = _bbox(v["vis"] + v["hid"])[1]
        p0, p1 = T(lo), T(hi)
        ax.text(p0[0], p1[1] + 2.5, NAMES[k] + label, fontsize=8.5 if dims else 6.5, ha="left", va="bottom")
        if not dims:
            continue
        ax.plot([p0[0] - 4, p0[0]], [p0[1], p0[1]], color=(0.8, 0.1, 0.1), lw=0.6)
        ax.plot([p0[0], p0[0]], [p0[1] - 4, p0[1]], color=(0.8, 0.1, 0.1), lw=0.6)
        if k == "front":
            _dim(ax, (p0[0], p0[1]), (p1[0], p0[1]), -9, f"{hi[0] - lo[0]:.1f}")
            _dim(ax, (p0[0], p0[1]), (p0[0], p1[1]), -9, f"{hi[1] - lo[1]:.1f}", horizontal=False)
        elif k == "top":
            _dim(ax, (p0[0], p0[1]), (p0[0], p1[1]), -9, f"{hi[1] - lo[1]:.1f}", horizontal=False)
        else:
            _dim(ax, (p0[0], p0[1]), (p1[0], p0[1]), -9, f"{hi[0] - lo[0]:.1f}")
        if not tags:
            continue
        for h in res.get("holes", []):
            if h.get("view") != k:
                continue
            c = T(h["c2"])
            rr = h["dia"] / 2 * s
            ax.plot([c[0] - rr - 1.5, c[0] + rr + 1.5], [c[1], c[1]], color=(0.8, 0.1, 0.1), lw=0.25, ls="-.")
            ax.plot([c[0], c[0]], [c[1] - rr - 1.5, c[1] + rr + 1.5], color=(0.8, 0.1, 0.1), lw=0.25, ls="-.")
            ax.text(c[0] + rr * 0.72 + 0.4, c[1] + rr * 0.72 + 0.2, h["tag"], fontsize=6.5, color=(0.8, 0.1, 0.1),
                    bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.8))


def sheet(pdf: PdfPages, res: dict, info: dict, page: int, total: int, has_left: bool, key: List[str]) -> None:
    fig = plt.figure(figsize=(PAPER[0] / 25.4, PAPER[1] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAPER[0])
    ax.set_ylim(0, PAPER[1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(plt.Rectangle((MARGIN, MARGIN), PAPER[0] - 2 * MARGIN, PAPER[1] - 2 * MARGIN, fill=False, lw=0.7 * MM))
    sx0 = PAPER[0] - MARGIN - STRIP
    ax.plot([sx0, sx0], [MARGIN, PAPER[1] - MARGIN], color="k", lw=0.35 * MM)
    holes = res.get("holes", [])
    tags = _tag_holes(res)
    true, big = _plan(res)
    s = true[0]
    if big is None:
        _draw_set(ax, res, true[0], true[1], dims=True, tags=True,
                  label="" if s == 1.0 else f"（{'1:' + str(int(round(1 / s)))}）")
    else:
        k = big[0]
        _draw_set(ax, res, k, big[1], dims=True, tags=True, label=f"（放大 {k:g}:1，尺寸为实际 mm）")
        _draw_set(ax, res, 1.0, true[1], dims=False, tags=False, label=" 1:1")
        o = true[1]["front"][0]
        ax.text(AREA[0] + 2, AREA[1] + 1, "↑ 左下角这组是 1:1 实物大小，打印后可以把零件直接放上去比对", fontsize=6.5,
                color=(0.2, 0.2, 0.5))
    # iso view (not to scale) at the top of the strip
    iso = res["iso"]
    ilo, ihi = _bbox(iso)
    box = (sx0 + 6, PAPER[1] - MARGIN - 78, STRIP - 12, 70)
    k_iso = min(box[2] / (ihi[0] - ilo[0]), box[3] / (ihi[1] - ilo[1]))
    cx = box[0] + (box[2] - k_iso * (ihi[0] - ilo[0])) / 2
    cy = box[1] + (box[3] - k_iso * (ihi[1] - ilo[1])) / 2
    for P in iso:
        Q = (P - ilo) * k_iso + np.array([cx, cy])
        ax.plot(Q[:, 0], Q[:, 1], color="black", lw=0.25 * MM)
    ax.text(sx0 + 4, PAPER[1] - MARGIN - 4, "轴测图（示意，不按比例）", fontsize=8, va="top")
    # hole table
    y = PAPER[1] - MARGIN - 84
    ax.text(sx0 + 4, y, "孔表（坐标 = 到该视图红色基准角的距离，mm）", fontsize=7.5, va="top")
    y -= 5
    cols = (4, 13, 30, 50, 70, 92)
    for xx, t in zip(cols, ("编号", "视图", "直径", "深度", "X", "Y")):
        ax.text(sx0 + xx, y, t, fontsize=6.8, va="top", weight="bold")
    y -= 3.9
    shown = 0
    for tag, hdat, vname, (hx, hy) in tags:
        if shown >= 30:
            ax.text(sx0 + 4, y, f"… 另有 {len(tags) - shown} 个孔，坐标见 STEP 模型", fontsize=6.3, va="top")
            y -= 3.5
            break
        for xx, t in zip(cols, (tag, vname, f"Ø{hdat['dia']:.2f}", f"{hdat['depth']:.1f}", f"{hx:.1f}", f"{hy:.1f}")):
            ax.text(sx0 + xx, y, t, fontsize=5.8, va="top")
        y -= 2.85
        shown += 1
    oblique = [h for h in holes if not h.get("tag")]
    if oblique:
        ax.text(sx0 + 4, y, f"斜孔 {len(oblique)} 个：孔轴中点 (x, y, z) 与轴向（零件坐标系，同 STEP）", fontsize=6.0, va="top")
        y -= 3.2
        for h in oblique[:10]:
            ax.text(sx0 + 4, y, f"Ø{h['dia']:.2f} 深 {h['depth']:.1f}  ({h['p'][0]:.1f}, {h['p'][1]:.1f}, {h['p'][2]:.1f})  "
                    f"轴 ({h['d'][0]:.2f}, {h['d'][1]:.2f}, {h['d'][2]:.2f})", fontsize=5.4, va="top")
            y -= 2.7
        if len(oblique) > 10:
            ax.text(sx0 + 4, y, f"… 另有 {len(oblique) - 10} 个斜孔见 STEP", fontsize=5.4, va="top")
            y -= 2.7
    if not holes:
        ax.text(sx0 + 4, y, "（无圆孔）", fontsize=6.5, va="top")
        y -= 3.6
    import textwrap
    for line in key[:7]:
        for j, part in enumerate(textwrap.wrap(line, 78)):
            if y < MARGIN + 80:
                break
            ax.text(sx0 + 4, y, ("· " if j == 0 else "  ") + part, fontsize=5.4, va="top")
            y -= 2.6
    # title block
    tb_h = 74
    tb_y = MARGIN
    ax.add_patch(plt.Rectangle((sx0, tb_y), STRIP, tb_h, fill=False, lw=0.5 * MM))
    scale_txt = ("1:1" if s == 1.0 else f"1:{int(round(1 / s))}") + (f" + 放大 {big[0]:g}:1" if big else "")
    rows = [("名称", cn_name(res["name"]), 12), ("零件号", res["name"], 8),
            ("材料", info.get("material", "-"), 8),
            ("数量", f"{info.get('qty', 1)} / " + {"hand": "每只手", "arm": "每条手臂", "tooling": "每只手（浇注工装）"}.get(info.get("group", ""), "整机共") +
             ("（另有左手镜像件）" if has_left else ""), 7.5),
            ("质量", f"约 {info.get('mass_g_est', '-')} g", 8),
            ("比例", scale_txt + ("（打印选 100%）" if s == 1.0 else "（零件大于图幅）"), 7.5),
            ("投影", "第三角投影；单位 mm", 7.5),
            ("公差", "未注 ±0.2；孔径按孔表（已含打印补偿）", 7),
            ("打印", info.get("settings", "-"), 6.5),
            ("摆放", info.get("orient", "-")[:44], 6.5),
            ("图号", f"PH-{page:03d}　第 {page}/{total} 张　{datetime.date.today().isoformat()}", 7)]
    rh = tb_h / len(rows)
    for i, (k, v, fs) in enumerate(rows):
        yy = tb_y + tb_h - (i + 1) * rh
        ax.plot([sx0, sx0 + STRIP], [yy, yy], color="k", lw=0.25)
        ax.text(sx0 + 2, yy + rh / 2, k, fontsize=7, va="center", color=(0.3, 0.3, 0.3))
        ax.text(sx0 + 18, yy + rh / 2, v, fontsize=fs, va="center")
    ax.plot([sx0 + 16, sx0 + 16], [tb_y, tb_y + tb_h], color="k", lw=0.25)
    # 100 mm check bar
    bx, by = MARGIN + 6, MARGIN + 5
    for i in range(10):
        ax.add_patch(plt.Rectangle((bx + 10 * i, by), 10, 2, color="black" if i % 2 == 0 else "white", ec="black", lw=0.3))
    ax.text(bx + 102, by + 1, "100 mm 校验比例尺（打印后应正好 100 mm）", fontsize=6.5, va="center")
    ax.text(MARGIN + 3, PAPER[1] - MARGIN - 3, f"PhoneHand  {cn_name(res['name'])}  ({res['name']})",
            fontsize=12, va="top", weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def cover(pdf: PdfPages, items: List[Tuple[str, dict]], scales: Dict[str, str]) -> None:
    fig = plt.figure(figsize=(PAPER[0] / 25.4, PAPER[1] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAPER[0])
    ax.set_ylim(0, PAPER[1])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((MARGIN, MARGIN), PAPER[0] - 2 * MARGIN, PAPER[1] - 2 * MARGIN, fill=False, lw=2))
    desk = os.path.basename(os.path.normpath(OUT)) == "desk"
    ax.text(20, 280, "PhoneHand 打印件 1:1 工程图" + ("（桌面双臂版）" if desk else ""), fontsize=22, weight="bold", va="top")
    note = ("每个打印件一张 A3（第三角投影）。打印请选“实际大小 / 100%”，并用每页左下角的 100 mm 比例尺核对。"
            + ("两只臂的零件相同，数量见 out/desk/BOM.csv；底板（激光切割）见 out/desk/base_plate.dxf。尺寸以 out/desk/step/*.step 为准。" if desk else
               "标“另有左手镜像件”的零件，左手件为镜像（切片软件里镜像，或用 out/stl/left/）；单独出图的左手件（如 roll_wedge_left）不是镜像。尺寸以 out/step/*.step 为准。"))
    ax.text(20, 266, note, fontsize=8.5, va="top", wrap=True)
    cols = 3
    per = (len(items) + cols - 1) // cols
    for i, (name, info) in enumerate(items):
        c, r = divmod(i, per)
        x, yy = 20 + c * 130, 250 - r * 9.6
        ax.text(x, yy, f"PH-{i + 2:03d}  {cn_name(name)}", fontsize=7.6, va="top")
        ax.text(x + 70, yy, f"{info.get('material', '')}  {scales[name]}", fontsize=6.8, va="top", color=(0.3, 0.3, 0.3))
    pdf.savefig(fig)
    plt.close(fig)


def main(only: Optional[List[str]] = None, out: Optional[str] = None) -> str:
    with open(os.path.join(OUT, "parts.json")) as f:
        parts = json.load(f)
    steps = {os.path.splitext(p)[0] for p in os.listdir(os.path.join(OUT, "step"))}
    # every printed part in the BOM; "<name>_left" STEP files of chiral parts are mirrors and get no sheet of their
    # own, but distinct left-hand parts (e.g. roll_wedge_left, stand_column_left) are parts.json entries of their own
    names = sorted(n for n in steps if n in parts)
    want = list(only) if only else list(parts)
    missing = sorted(n for n in want if n not in steps)
    if missing:
        # a stale or partial out/step must not give a PDF that silently lacks sheets
        raise SystemExit(f"no STEP file for: {', '.join(missing)} - run the build (python -m phonehand.cad.build"
                         f" or python -m phonehand.desk.build) first")
    if only:
        names = [n for n in names if n in only]
    with Pool(min(4, os.cpu_count() or 1), maxtasksperchild=4) as pool:
        results = pool.map(compute, names, chunksize=1)
    try:
        from .drawings import key_dims
    except Exception:                                # noqa: BLE001
        key_dims = lambda n: []                      # noqa: E731
    path = out or os.path.join(OUT, "drawings_1to1.pdf")
    scales = {}
    for r in results:
        s, _ = _layout(r)
        scales[r["name"]] = "1:1" if s == 1.0 else f"1:{int(round(1 / s))}"
    items = [(r["name"], parts.get(r["name"], {})) for r in results]
    with PdfPages(path) as pdf:
        cover(pdf, items, scales)
        for i, r in enumerate(results):
            nm = r["name"]
            sheet(pdf, r, parts.get(nm, {}), i + 2, len(results) + 1, bool(parts.get(nm, {}).get("chiral")), key_dims(nm))
    print(f"{len(results)} sheets -> {path}; scales: " +
          ", ".join(f"{k}={v}" for k, v in scales.items() if v != "1:1"))
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="1:1 engineering drawings (A3, third-angle) for every printed part "
                                             "-> out/drawings_1to1.pdf (needs out/step: run `python -m phonehand.cad.build` first)")
    ap.add_argument("parts", nargs="*", help="only these parts (names as in out/parts.json)")
    ap.add_argument("--out", help="output PDF (default <root>/drawings_1to1.pdf)")
    ap.add_argument("--root", help="build folder with step/ and parts.json (default phonehand/out; the desk "
                                   "edition is phonehand/out/desk)")
    a = ap.parse_args()
    if a.root:
        os.environ["PHONEHAND_DRAW_ROOT"] = os.path.abspath(a.root)
        OUT = os.path.abspath(a.root)
    if not os.path.isdir(os.path.join(OUT, "step")):
        ap.error("out/step/ is missing: run `python -m phonehand.cad.build` first")
    known = set(json.load(open(os.path.join(OUT, "parts.json"))))
    bad = [n for n in a.parts if n not in known]
    if bad:
        ap.error(f"unknown part(s): {', '.join(bad)}")
    if a.parts and not a.out:
        ap.error("a partial set needs --out, so it does not overwrite the full out/drawings_1to1.pdf")
    main(a.parts or None, a.out)
