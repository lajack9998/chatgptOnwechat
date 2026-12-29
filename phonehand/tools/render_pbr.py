"""Presentation renders (PBR, pyvista) of the assembled workcell - pictures for people, not engineering data.

    pip install pyvista                    # optional, not in requirements.txt
    python -m phonehand.cad.build          # writes out/phonehand_workcell.glb
    python phonehand/tools/render_pbr.py phonehand/out/phonehand_workcell.glb <out_dir> '<views json>'

<views json> is a list of {"name": "a_full.png", "view": [camera position, focal point, view up], "zoom": 1.3,
"focus": optional, "hide": optional, "humanoid": optional}.  "humanoid": true adds a concept torso / head /
upper-arm shell made of simple capsules - an appearance concept only, not printable CAD.  The camera views
used for out/img_cn/ were chosen by eye and not recorded, so a re-render looks similar, not identical.
Then tools/annotate_cn.py adds the Chinese labels.
"""
import sys, numpy as np, trimesh, pyvista as pv
pv.OFF_SCREEN = True
glb, out = sys.argv[1], sys.argv[2]
sc = trimesh.load(glb)
mats = {  # colour -> (rgb, metallic, roughness)
    (237,232,219): ((0.93,0.92,0.89), 0.0, 0.55),   # white PLA
    (244,204,175): ((0.96,0.78,0.66), 0.0, 0.6),    # skin TPU
    (56,58,66):   ((0.12,0.12,0.14), 0.3, 0.45),    # servos
    (76,81,91):   ((0.35,0.37,0.40), 0.8, 0.35),    # metal
    (25,114,216): ((0.10,0.35,0.75), 0.0, 0.5),     # blue PLA
    (38,89,140):  ((0.02,0.02,0.04), 0.1, 0.05),    # screen glass
    (20,20,25):   ((0.05,0.05,0.06), 0.2, 0.3),
}
def shell():
    import trimesh as T
    out=[]
    def cap(a,b,r):
        a,b=np.array(a,float),np.array(b,float); h=np.linalg.norm(b-a)
        m=T.creation.capsule(height=h, radius=r, count=[32,32])
        z=np.array([0,0,1.]); v=(b-a)/h; ax=np.cross(z,v)
        R=np.eye(4)
        if np.linalg.norm(ax)>1e-6: R=T.transformations.rotation_matrix(np.arccos(z@v), ax)
        m.apply_transform(R); m.apply_translation((a+b)/2); return m
    def ell(c,r):
        m=T.creation.icosphere(subdivisions=4); m.apply_scale(r); m.apply_translation(c); return m
    W=(0.94,0.94,0.95); D=(0.18,0.19,0.22)
    out.append((ell((0,300,255),(150,85,150)),W))            # chest
    out.append((ell((0,300,120),(105,70,80)),D))              # waist / hips
    out.append((ell((0,300,45),(150,100,55)),W))             # pelvis seat
    out.append((cap((0,250,360),(0,215,410),26),D))          # neck
    out.append((ell((0,222,455),(74,80,92)),W))              # head
    out.append((ell((0,168,448),(66,22,30)),(0.03,0.03,0.04)))  # face visor (glass)
    for sx in (-1,1):
        out.append((ell((sx*170,290,345),(55,55,52)),W))     # shoulder cap
        out.append((cap((sx*180,285,330),(sx*330,215,175),36),W))  # upper arm
        out.append((ell((sx*330,215,170),(44,44,44)),D))     # elbow
    return out

def P(view, zoom, path, size=(2400,1600), focus=None, hide=False, humanoid=False):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background("#f4f2ee", top="#cfd6df")
    for name, g in sc.dump(concatenate=False) if False else []: pass
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname].copy(); g.apply_transform(T)
        if humanoid and any(k in node for k in ('mast','neck_base')): continue
        if hide:
            b = g.bounds
            if b[0][2] > 280 or (b[1][2]-b[0][2] > 120 and abs(b.mean(0)[0]) < 40): continue
        c = tuple(int(x) for x in g.visual.main_color[:3])
        rgb, met, rough = mats.get(c, (tuple(x/255 for x in c), 0.0, 0.5))
        m = pv.wrap(g)
        m = m.compute_normals(split_vertices=True, feature_angle=35)
        p.add_mesh(m, color=rgb, pbr=True, metallic=met, roughness=rough, smooth_shading=True)
    if humanoid:
        for m,c in shell():
            p.add_mesh(pv.wrap(m), color=c, pbr=True, metallic=0.1, roughness=0.35, smooth_shading=True)
    lo, hi = sc.bounds
    floor = pv.Plane(center=((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,-0.5), direction=(0,0,1), i_size=30000, j_size=30000)
    p.add_mesh(floor, color=(0.86,0.84,0.80), pbr=True, roughness=0.9)
    key = pv.Light(position=(600,-900,1400), focal_point=(0,100,150), intensity=1.4, light_type="scene light")
    key.positional=True; key.cone_angle=60; key.shadow_attenuation=0.6
    fill = pv.Light(position=(-900,-300,600), intensity=0.8, light_type="scene light")
    rim = pv.Light(position=(0,1200,900), intensity=0.6, light_type="scene light")
    for l in (key, fill, rim): p.add_light(l)
    p.add_light(pv.Light(light_type="headlight", intensity=0.35))
    p.enable_shadows(); p.enable_ssao(radius=8, bias=0.5, kernel_size=64)
    p.enable_anti_aliasing("ssaa")
    f = np.array(focus if focus is not None else (lo+hi)/2)
    az, el = np.radians(view[0]), np.radians(view[1]); d = 1100/zoom
    p.camera.focal_point = f
    p.camera.position = f + d*np.array([np.cos(el)*np.cos(az), -np.cos(el)*np.sin(az), np.sin(el)])
    p.camera.up = (0,0,1); p.camera.view_angle = 30
    p.screenshot(path); p.close()
import json
for v in json.loads(sys.argv[3]):
    P(v["view"], v["zoom"], out + "/" + v["name"], focus=v.get("focus"), hide=v.get("hide", False), humanoid=v.get("humanoid", False))
    print(v["name"], flush=True)
