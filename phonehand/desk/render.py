"""Presentation renders of the desk edition (pyvista PBR; pictures for people, not engineering data).

    pip install pyvista
    python -m phonehand.desk.build --fast      # STL first (or the full build)
    python -m phonehand.desk.render            # -> out/desk/img/*.png

Views are fixed here (camera position, focal point), so a re-render gives the same pictures.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence

import numpy as np

from . import build as Bd
from . import params as D

IMG = os.path.join(Bd.OUT, "img")


def _screen(p, T, img) -> None:
    """The phone's own screen picture as a texture on the display (screen frame: x across, y up, z out)."""
    import pyvista as pv
    from ..model import params as P
    sw, sh = P.PHONE.screen
    pl = pv.Plane(center=(0, 0, 0.08), direction=(0, 0, 1), i_size=sw, j_size=sh, i_resolution=1, j_resolution=1)
    pl = pl.transform(np.asarray(T, float), inplace=False)
    tex = pv.Texture(np.ascontiguousarray(np.asarray(img, np.uint8)))
    p.add_mesh(pl, texture=tex, ambient=0.55, diffuse=0.5, specular=0.25)


def render(items: List["Bd.Item"], path: str, cam: Sequence[float], focus: Sequence[float], up=(0, 0, 1),
           size=(2400, 1600), view_angle: float = 30.0, hide_groups: Sequence[str] = (), dark: bool = False,
           screen_img: Optional[np.ndarray] = None) -> None:
    import pyvista as pv
    pv.OFF_SCREEN = True
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    if dark:
        p.set_background("#15171b", top="#2a2e35")
    else:
        p.set_background("#efece6", top="#c9d1db")
    for itm in items:
        if itm.group in hide_groups:
            continue
        if itm.name == "screen" and screen_img is not None:
            _screen(p, itm.T, screen_img)
            continue
        m = itm.mesh.copy()
        m.apply_transform(itm.T)
        c = itm.color
        white = min(c) > 0.85
        darkp = max(c) < 0.2
        metal = abs(c[0] - 0.55) < 0.05
        mm = pv.wrap(m).compute_normals(split_vertices=True, feature_angle=35)
        p.add_mesh(mm, color=c, pbr=True, metallic=0.45 if metal else (0.05 if darkp else 0.0),
                   roughness=0.32 if white else (0.38 if darkp else 0.4), smooth_shading=True)
    # desk top (warm wood-like) under the plate
    # a table top, not an endless floor: SSAO on a huge plane at grazing angles bands the horizon
    floor = pv.Box(bounds=(-700, 700, -480, 480, -36.5, -6.5))
    p.add_mesh(floor, color=(0.62, 0.50, 0.40) if not dark else (0.2, 0.17, 0.15), pbr=True, roughness=0.85)
    key = pv.Light(position=(700, -900, 1300), focal_point=(0, 0, 150), intensity=1.5, light_type="scene light")
    key.positional = True
    key.cone_angle = 70
    fill = pv.Light(position=(-900, -500, 700), intensity=0.7, light_type="scene light")
    rim = pv.Light(position=(-200, 1100, 900), intensity=0.7, light_type="scene light")
    for l in (key, fill, rim):
        p.add_light(l)
    p.add_light(pv.Light(light_type="headlight", intensity=0.3))
    try:
        p.enable_ssao(radius=6, bias=0.5, kernel_size=64)
    except Exception:                                 # noqa: BLE001
        pass
    p.enable_anti_aliasing("ssaa")
    p.camera.position = tuple(cam)
    p.camera.focal_point = tuple(focus)
    p.camera.up = tuple(up)
    p.camera.view_angle = view_angle
    p.screenshot(path)
    p.close()


VIEWS = {
    # name: (scene, camera position, focal point, view angle)
    "desk_overview.png": ("tap", (760, -1050, 760), (10, 20, 200), 30),
    "desk_hold_closeup.png": ("tap", (110, -360, 300), (-70, 0, 150), 30),
    "desk_tap_closeup.png": ("tap", (200, -320, 330), (-15, -15, 185), 30),
    "desk_plug_closeup.png": ("plug", (170, -260, 130), (40, 25, 105), 30),
    "desk_dock_closeup.png": ("dock", (340, -340, 260), (105, -70, 145), 30),
    "desk_front.png": ("tap", (0, -900, 280), (0, 0, 180), 30),
}


def main(only: Optional[List[str]] = None) -> None:
    os.makedirs(IMG, exist_ok=True)
    cache = {}
    try:
        from ..sim.phone_ui import Phone
        ui = Phone().render(1.0)
    except Exception:                                 # noqa: BLE001 - a black screen then
        ui = None
    for name, (scene, cam, foc, va) in VIEWS.items():
        if only and name not in only:
            continue
        if scene not in cache:
            cache[scene] = Bd.desk_items(scene)
        render(cache[scene], os.path.join(IMG, name), cam, foc, view_angle=va, screen_img=ui)
        print(name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
