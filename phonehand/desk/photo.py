"""Photo-real renders of the desk edition with Blender Cycles (path tracing): physically based materials, area
lights and soft shadows, FDM layer lines on the printed parts, rounded edges, a wooden desk in a room, lens
depth of field.  These are still renders of the CAD model, not photographs of a built robot.

    pip install bpy                        # Blender as a Python module (about 400 MB)
    python -m phonehand.desk.photo         # -> out/desk/photo/*.png  (CPU: 35-60 min per picture)
    python -m phonehand.desk.photo --quick # small, noisy test pictures

Geometry comes from desk.build.desk_items (the same CAD meshes as the analysis), so a picture shows the
designed parts (as built when it was rendered) in the analysed poses.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import build as Bd
from . import params as D

PHOTO = os.path.join(Bd.OUT, "photo")
MM = 0.001

# name: (scene, camera (mm), focus point (mm), lens focal length (mm, 36 mm film), f-number)
SHOTS = {
    "photo_overview.png": ("tap", (760, -1050, 760), (10, 20, 200), 45, 11.0),
    "photo_hold.png": ("tap", (110, -360, 300), (-70, 0, 150), 45, 5.6),
    "photo_tap.png": ("tap", (200, -320, 330), (-15, -15, 185), 45, 5.6),
    "photo_plug.png": ("plug", (170, -260, 130), (40, 25, 105), 45, 5.6),
    "photo_dock.png": ("dock", (340, -340, 260), (105, -70, 145), 45, 5.6),
    "photo_front.png": ("tap", (0, -900, 280), (0, 0, 180), 45, 11.0),
}


# ----------------------------------------------------------------------------- materials
def _principled(name: str, base, rough: float, metal: float = 0.0, coat: float = 0.0, aniso: float = 0.0,
                layer_lines: bool = False, bevel_mm: float = 0.0, bump_noise: float = 0.0):
    import bpy
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if coat:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if aniso:
        bsdf.inputs["Anisotropic"].default_value = aniso
    normal = None
    if bevel_mm:
        bev = nt.nodes.new("ShaderNodeBevel")
        bev.inputs["Radius"].default_value = bevel_mm * MM
        bev.samples = 6
        normal = bev.outputs["Normal"]
    if layer_lines or bump_noise:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        bump = nt.nodes.new("ShaderNodeBump")
        if layer_lines:                                     # 0.2 mm FDM layers along the part's own z
            wave = nt.nodes.new("ShaderNodeTexWave")
            wave.wave_type = "BANDS"
            wave.bands_direction = "Z"
            wave.wave_profile = "SIN"
            wave.inputs["Scale"].default_value = 0.314 / (0.2 * MM)
            wave.inputs["Distortion"].default_value = 0.4
            wave.inputs["Detail"].default_value = 1.0
            nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
            nt.links.new(wave.outputs["Color"], bump.inputs["Height"])
            bump.inputs["Strength"].default_value = 0.12
            bump.inputs["Distance"].default_value = 0.04 * MM
        else:
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 1.0 / (bump_noise * MM)
            nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            bump.inputs["Strength"].default_value = 0.15
            bump.inputs["Distance"].default_value = 0.05 * MM
        if normal is not None:
            nt.links.new(normal, bump.inputs["Normal"])
        normal = bump.outputs["Normal"]
    if normal is not None:
        nt.links.new(normal, bsdf.inputs["Normal"])
    return m


def _wood(name: str = "oak_desk"):
    import bpy
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.2, 28.0, 1.0)          # grain along x
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Distortion"].default_value = 1.5
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.30, 0.17, 0.08, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.58, 0.38, 0.20, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.38
    bsdf.inputs["Coat Weight"].default_value = 0.35              # oiled / lacquered top
    bsdf.inputs["Coat Roughness"].default_value = 0.18
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _screen_material(img: Optional[np.ndarray]):
    import bpy
    m = bpy.data.materials.new("screen")
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1)
    bsdf.inputs["Roughness"].default_value = 0.03
    bsdf.inputs["Coat Weight"].default_value = 1.0                  # cover glass
    bsdf.inputs["Coat Roughness"].default_value = 0.02
    if img is not None:
        h, w = img.shape[:2]
        bimg = bpy.data.images.new("ui", w, h, alpha=False)
        rgba = np.concatenate([np.asarray(img, np.float32)[::-1, :, :3] / 255.0, np.ones((h, w, 1), np.float32)], 2)
        bimg.pixels.foreach_set(rgba.ravel())
        bimg.pack()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bimg
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 2.2
    return m


def materials(ui) -> Dict[str, object]:
    return {
        "petg_white": _principled("PETG white", (0.80, 0.80, 0.78), 0.42, layer_lines=True, bevel_mm=0.6),
        "cap_black": _principled("cap satin black", (0.025, 0.025, 0.03), 0.32, bevel_mm=0.8),
        "tpu": _principled("TPU black", (0.03, 0.03, 0.035), 0.78, bevel_mm=0.5),
        "servo": _principled("servo case", (0.02, 0.02, 0.022), 0.48, bevel_mm=0.6, bump_noise=0.3),
        "steel": _principled("ground steel", (0.78, 0.78, 0.80), 0.18, metal=1.0, aniso=0.6),
        "alu_tube": _principled("anodised aluminium", (0.90, 0.91, 0.92), 0.26, metal=1.0, aniso=0.7, bevel_mm=0.3),
        "alu_plate": _principled("bead-blasted aluminium", (0.86, 0.87, 0.88), 0.46, metal=1.0, bevel_mm=0.8,
                                 bump_noise=0.05),
        "phone_body": _principled("phone frame", (0.07, 0.075, 0.085), 0.30, metal=0.85, bevel_mm=0.4),
        "rubber": _principled("rubber", (0.015, 0.015, 0.016), 0.85),
        "skin_pad": _principled("magnetic silicone pad, carbon skin", (0.045, 0.045, 0.05), 0.62, bevel_mm=0.3),
        "nail": _principled("nail plate PLA", (0.86, 0.84, 0.80), 0.34, bevel_mm=0.2),
        "tendon": _principled("UHMWPE braid", (0.92, 0.92, 0.90), 0.7),
        "cable": _principled("cable jacket", (0.02, 0.02, 0.022), 0.55),
        "magnet_head": _principled("magnetic head", (0.55, 0.56, 0.58), 0.25, metal=1.0, bevel_mm=0.3),
        "screen": _screen_material(ui),
        "wood": _wood(),
        "wall": _principled("wall paint", (0.78, 0.77, 0.74), 0.9, bump_noise=2.0),
    }


def material_for(it) -> str:
    n, c = it.name.split("#")[0], it.color
    if n == "screen":
        return "screen"
    if n == "base_plate":
        return "alu_plate"
    if n == "mast":
        return "alu_tube"
    if n in ("rod", "spring"):
        return "steel"
    if n == "phone":
        return "phone_body"
    if n in ("index_pad", "thumb_pad"):
        return "skin_pad"
    if n in ("index_nail", "thumb_nail"):
        return "nail"
    if n == "tendon":
        return "tendon"
    if n == "spool":
        return "cap_black"
    if n == "cable":
        return "cable"
    if n == "head":
        return "magnet_head"
    if n.startswith("servo"):
        return "servo"
    if n == "cap":
        return "cap_black"
    if n in ("bumper", "clamp_pad", "sleeve"):
        return "tpu"
    if max(c) < 0.15:
        return "cap_black"
    if abs(c[0] - 0.55) < 0.05:
        return "steel"
    return "petg_white"


# ----------------------------------------------------------------------------- scene
def _add_mesh(name: str, V: np.ndarray, F: np.ndarray, T: np.ndarray, mat, smooth_angle: float = 35.0):
    import bpy
    from mathutils import Matrix
    me = bpy.data.meshes.new(name)
    me.from_pydata((np.asarray(V, float) * MM).tolist(), [], np.asarray(F, int).tolist())
    me.update()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    M = np.array(T, float).copy()
    M[:3, 3] *= MM
    ob.matrix_world = Matrix(M.tolist())
    bpy.context.collection.objects.link(ob)
    # smooth curved surfaces, keep CAD edges sharp
    me.shade_smooth()
    try:
        me.set_sharp_from_angle(angle=math.radians(smooth_angle))
    except AttributeError:                                       # older Blender
        pass
    return ob


def _screen_plane(T: np.ndarray, mat):
    from ..model import params as P
    sw, sh = P.PHONE.screen
    V = np.array([[-sw / 2, -sh / 2, 0.12], [sw / 2, -sh / 2, 0.12], [sw / 2, sh / 2, 0.12], [-sw / 2, sh / 2, 0.12]])
    ob = _add_mesh("screen", V, [[0, 1, 2, 3]], T, mat)
    uv = ob.data.uv_layers.new(name="UV")
    for i, (u, v) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[i].uv = (u, v)
    return ob


def build_scene(items, mats) -> None:
    import bpy
    import trimesh
    for it in items:
        key = material_for(it)
        if key == "screen":
            _screen_plane(it.T, mats["screen"])
            continue
        m = it.mesh
        _add_mesh(it.name, m.vertices, m.faces, it.T, mats[key])
    # rubber feet under the plate, desk top, wall behind
    L, W, t = D.DESK.plate
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = trimesh.creation.cylinder(radius=10, height=12, sections=40)
            _add_mesh("foot", c.vertices, c.faces, Bd.K.tr(sx * (L / 2 - 30), sy * (W / 2 - 30), -t - 6), mats["rubber"])
    top = trimesh.creation.box(extents=(1600, 900, 30))
    _add_mesh("desk_top", top.vertices, top.faces, Bd.K.tr(0, 120, -t - 12 - 15), mats["wood"], smooth_angle=1)
    wall = trimesh.creation.box(extents=(6000, 20, 3000))
    _add_mesh("wall", wall.vertices, wall.faces, Bd.K.tr(0, 600, 800), mats["wall"], smooth_angle=1)
    floor = trimesh.creation.box(extents=(6000, 6000, 20))
    _add_mesh("floor", floor.vertices, floor.faces, Bd.K.tr(0, 0, -760), mats["wall"], smooth_angle=1)


def lights() -> None:
    import bpy
    from mathutils import Vector

    def area(name, loc, target, size, power, temp_rgb):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = size
        ld.energy = power
        ld.color = temp_rgb
        ob = bpy.data.objects.new(name, ld)
        ob.location = Vector(loc)
        d = Vector(target) - Vector(loc)
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(ob)

    area("window", (-1.6, -0.9, 1.4), (0, 0, 0.15), (1.4, 1.0), 110, (1.0, 0.97, 0.92))   # big soft daylight
    area("ceiling", (0.3, -0.2, 2.2), (0, 0, 0.1), (1.2, 1.2), 35, (1.0, 0.93, 0.84))    # warm room light
    area("bounce", (1.4, -1.2, 0.6), (0, 0, 0.2), (1.0, 1.0), 18, (0.95, 0.97, 1.0))
    world = bpy.data.worlds.new("room")
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.62, 0.64, 0.68, 1)
    bg.inputs["Strength"].default_value = 0.12
    bpy.context.scene.world = world


def camera(cam_mm, focus_mm, lens: float, fstop: float):
    import bpy
    from mathutils import Vector
    cd = bpy.data.cameras.new("cam")
    cd.lens = lens
    cd.sensor_width = 36.0
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = fstop
    p, f = Vector([x * MM for x in cam_mm]), Vector([x * MM for x in focus_mm])
    cd.dof.focus_distance = (f - p).length
    cd.clip_start = 0.01
    ob = bpy.data.objects.new("cam", cd)
    ob.location = p
    ob.rotation_euler = (f - p).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob)
    bpy.context.scene.camera = ob


def setup_render(size, samples: int) -> None:
    import bpy
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    sc.cycles.max_bounces = 8
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    sc.view_settings.exposure = 0.0


def shoot(name: str, quick: bool = False, ui=None) -> str:
    import bpy
    scene, cam, foc, lens, fstop = SHOTS[name]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = materials(ui)
    build_scene(Bd.desk_items(scene), mats)
    lights()
    camera(cam, foc, lens, fstop)
    setup_render((720, 480) if quick else (2400, 1600), 24 if quick else 256)
    os.makedirs(PHOTO, exist_ok=True)
    out = os.path.join(PHOTO, name)
    bpy.context.scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    return out


def main(argv: Sequence[str]) -> None:
    quick = "--quick" in argv
    names = [a for a in argv if not a.startswith("--")] or list(SHOTS)
    try:
        from ..sim.phone_ui import Phone
        ui = Phone().render(1.0)
    except Exception:                                          # noqa: BLE001 - then a dark screen
        ui = None
    for n in names:
        print(shoot(n, quick, ui), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
