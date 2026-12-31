"""2D engineering drawing sheets (third-angle projection) for every printed part -> out/drawings.pdf."""
from __future__ import annotations

import datetime
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.backends.backend_pdf import PdfPages

from ..model import params as P
from . import hand_parts as H

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


def key_dims(name: str) -> List[str]:
    d: List[str] = []
    for f in P.FINGERS.values():
        for k, nm in enumerate(("proximal", "middle", "distal")):
            if name == f"{f.name}_{nm}":
                s = f.segments[k]
                j = f.joints[k]
                d.append(f"Joint-to-{'tip' if k == 2 else 'joint'} L = {s.L:.1f} mm")
                d.append(f"Section {s.w0}x{s.h0} -> {s.w1}x{s.h1} mm (w x h)")
                d.append(f"Proximal tongue R{j.R} x {j.t} wide, pin hole {P.PIN_HOLE_RUN} (running)")
                if k < 2:
                    jd = f.joints[k + 1]
                    d.append(f"Distal fork R{jd.R}, gap {jd.t + 2 * P.JOINT_GAP:.1f}, pin hole {P.PIN_HOLE_PRESS} (press)")
                d.append(f"Hard stops: flex {j.hard_hi:.0f} deg / ext {j.hard_lo:.0f} deg; software {j.lo}..{j.hi}")
                d.append(f"Tendon holes {P.TENDON_HOLE}; crimp counterbores 2.8 x 2.0")
                if k == 0:
                    d.append(f"DIP coupling grooves on PIP fork r={f.dip_coupling[0]} (ratio {f.coupling_ratio})")
        if name == f"{f.name}_yoke":
            d.append(f"Abduction hinge {f.abd_offset} mm behind the MCP flexion axis; pins 3 mm (run {P.PIN_HOLE_RUN})")
            d.append(f"MCP fork R{f.joints[0].R}, slot {f.joints[0].t + 2 * P.JOINT_GAP:.1f}, press hole {P.PIN_HOLE_PRESS}")
            d.append("Abduction " + (f"actuated {f.abd_lo}..{f.abd_hi} deg (1.5 mm pushrod)" if f.abd_actuated else "locked (2 mm pin)"))
    if name.startswith("thumb_"):
        T = P.THUMB
        d.append(f"Thumb segments {', '.join(f'{s.L:.1f}' for s in T.segments)} mm; CMC tongue R{T.cmc_R}, loop r={T.cmc_r_pulley}")
    if name.startswith("palm"):
        d.append(f"Split plane z = -4.5 (palm frame); M2x8 from the palmar side into M2 inserts")
        d.append("Hinge pin holes 2.9 (press) along each yoke's abduction axis")
    if name == "capstan":
        d.append(f"Drum r = {P.FOREARM.capstan_r} mm, two grooves (flexor / extensor), M3 grub clamps")
        d.append(f"Stands on the STS3215 metal horn (D{P.FOREARM.horn_d}): 4 x M3 x 16 countersunk on PCD {P.FOREARM.horn_pcd:g}, bore 6.2 over the horn screw")
    if name.startswith("pinion") or name.startswith("shoulder"):
        S = P.SHOULDER
        d.append(f"Gears: module {S.gear_module:g}, 20 deg pressure angle, {S.pinion_teeth}T : {3 * S.pinion_teeth}T (3:1), "
                 f"centre distance {S.gear_module * 4 * S.pinion_teeth / 2:.1f} mm, backlash 0.25 (printed gears)")
    if name == "wrist_ring":
        d.append(f"Hollow cardan OD{P.WRIST.ring_od} ID{P.WRIST.ring_id} x 10; 4 x D{P.WRIST.pin_d} press holes (3.9)")
    return d


def silhouette(m: trimesh.Trimesh, axes):
    """Exact silhouette in view coordinates: union of all projected triangles (shapely)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    tri = m.vertices[m.faces][:, :, list(axes)]
    area = 0.5 * np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    tri = tri[area > 1e-4]
    polys = [Polygon(t) for t in tri]
    return unary_union(polys).buffer(0)


def _views(m: trimesh.Trimesh):
    return [((0, 1), "TOP (view along -Z)"), ((0, 2), "FRONT (view along +Y)"), ((1, 2), "SIDE (view along -X)")]


def sheet(pdf: PdfPages, name: str, mesh: trimesh.Trimesh, info: dict, page: int, total: int):
    fig = plt.figure(figsize=(16.54, 11.69))  # A3 landscape
    fig.patch.set_facecolor("white")
    ax_border = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax_border.set_xlim(0, 1)
    ax_border.set_ylim(0, 1)
    ax_border.axis("off")
    ax_border.add_patch(plt.Rectangle((0.005, 0.005), 0.99, 0.99, fill=False, lw=1.5))
    bb = mesh.bounds
    ext = bb[1] - bb[0]
    slots = [[0.05, 0.47, 0.42, 0.47], [0.05, 0.05, 0.42, 0.38], [0.50, 0.05, 0.25, 0.38]]
    for (axes, label), rect in zip(_views(mesh), slots):
        ax = fig.add_axes(rect)
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=9, loc="left")
        try:
            poly = silhouette(mesh, axes)
            geoms = getattr(poly, "geoms", [poly])
            for g in geoms:
                c = np.array(g.exterior.coords)
                ax.fill(c[:, 0], c[:, 1], color=(0.90, 0.93, 0.97), lw=0)
                ax.plot(c[:, 0], c[:, 1], "k-", lw=0.8)
                for ring in g.interiors:
                    c = np.array(ring.coords)
                    ax.fill(c[:, 0], c[:, 1], color="white", lw=0)
                    ax.plot(c[:, 0], c[:, 1], "k-", lw=0.6)
        except Exception as e:  # pragma: no cover
            v = mesh.vertices[:, list(axes)]
            ax.plot(v[:, 0], v[:, 1], "k,")
        a0, a1 = axes
        lo, hi = bb[0], bb[1]
        pad = 0.08 * max(ext[a0], ext[a1]) + 4
        ax.set_xlim(lo[a0] - pad, hi[a0] + pad)
        ax.set_ylim(lo[a1] - pad, hi[a1] + pad)
        # overall dimension lines
        y0 = lo[a1] - pad * 0.55
        ax.annotate("", (lo[a0], y0), (hi[a0], y0), arrowprops=dict(arrowstyle="<->", lw=0.7))
        ax.text((lo[a0] + hi[a0]) / 2, y0, f"{ext[a0]:.1f}", ha="center", va="bottom", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=0.5))
        x0 = lo[a0] - pad * 0.55
        ax.annotate("", (x0, lo[a1]), (x0, hi[a1]), arrowprops=dict(arrowstyle="<->", lw=0.7))
        ax.text(x0, (lo[a1] + hi[a1]) / 2, f"{ext[a1]:.1f}", ha="center", va="center", rotation=90, fontsize=8,
                bbox=dict(fc="white", ec="none", pad=0.5))
        ax.axhline(0, color=(0.6, 0.2, 0.2), lw=0.4, ls="-.")
        ax.axvline(0, color=(0.6, 0.2, 0.2), lw=0.4, ls="-.")
        ax.tick_params(labelsize=6)
        ax.grid(True, lw=0.2, alpha=0.4)
    # notes + title block
    tx = fig.add_axes([0.78, 0.05, 0.20, 0.88])
    tx.axis("off")
    lines = [f"PART: {name}", "", f"Material: {info['material']}", f"Qty per {info['group']}: {info['qty']}",
             f"Chiral: {'yes (L = mirror)' if info['chiral'] else 'no'}",
             f"Bounding box: {' x '.join(str(x) for x in info['bbox_mm'])} mm",
             f"Volume: {info['volume_mm3'] / 1000:.2f} cm3", f"Mass est.: {info['mass_g_est']} g", "",
             "Print:", f"  {info['settings']}", f"  {info['orient']}", "", "Key dimensions:"]
    lines += ["  " + s for s in key_dims(name)]
    lines += ["", "General tolerances: ISO 2768-m on printed", "features; holes listed are as-modelled.",
              f"Pins D{P.PIN_D}: press {P.PIN_HOLE_PRESS} / run {P.PIN_HOLE_RUN}",
              f"Tendon channels D{P.TENDON_HOLE}, sheath stops D{P.SHEATH_OD + 0.05}",
              "Units: mm.  Origin = part frame (dash-dot).", "Third-angle projection."]
    y = 1.0
    for s in lines:
        tx.text(0.0, y, s, fontsize=8.2, va="top", family="DejaVu Sans Mono", wrap=True)
        y -= 0.026 if s else 0.014
    tb = fig.add_axes([0.50, 0.47, 0.27, 0.12])
    tb.axis("off")
    tb.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1.0))
    tb.text(0.03, 0.75, "PhoneHand  -  AI phone-operating bionic arm", fontsize=10, weight="bold")
    tb.text(0.03, 0.50, f"Drawing: PH-{page:03d}   {name}", fontsize=9)
    tb.text(0.03, 0.27, f"Sheet {page}/{total}   Scale: fit   Date: {datetime.date.today()}", fontsize=8)
    tb.text(0.03, 0.06, "Generated from phonehand/model/params.py (parametric)", fontsize=7, color="gray")
    pdf.savefig(fig)
    plt.close(fig)


def make_drawings(info: Dict[str, dict]):
    path = os.path.join(OUT, "drawings.pdf")
    names = list(info.keys())
    with PdfPages(path) as pdf:
        # cover sheet with renders
        fig = plt.figure(figsize=(16.54, 11.69))
        fig.suptitle("PhoneHand - drawing set (all dimensions mm)", fontsize=18, weight="bold", y=0.97)
        imgs = ["workcell.png", "hands_phone.png", "index_exploded.png", "hands_phone_side.png"]
        for i, im in enumerate(imgs):
            p = os.path.join(OUT, "img", im)
            if os.path.exists(p):
                ax = fig.add_subplot(2, 2, i + 1)
                ax.imshow(plt.imread(p))
                ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)
        for i, nm in enumerate(names, start=1):
            f = info[nm]["files"]
            rel = f.get("right") or f.get("common")
            mesh = trimesh.load(os.path.join(OUT, rel))
            sheet(pdf, nm, mesh, info[nm], i, len(names))
    print("drawings ->", path)
