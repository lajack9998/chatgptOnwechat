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
def P(view, zoom, path, size=(2400,1600), focus=None, hide=False):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    p.set_background("#f4f2ee", top="#cfd6df")
    for name, g in sc.dump(concatenate=False) if False else []: pass
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname].copy(); g.apply_transform(T)
        if hide:
            b = g.bounds
            if b[0][2] > 280 or (b[1][2]-b[0][2] > 120 and abs(b.mean(0)[0]) < 40): continue
        c = tuple(int(x) for x in g.visual.main_color[:3])
        rgb, met, rough = mats.get(c, (tuple(x/255 for x in c), 0.0, 0.5))
        m = pv.wrap(g)
        m = m.compute_normals(split_vertices=True, feature_angle=35)
        p.add_mesh(m, color=rgb, pbr=True, metallic=met, roughness=rough, smooth_shading=True)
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
    P(v["view"], v["zoom"], out + "/" + v["name"], focus=v.get("focus"), hide=v.get("hide", False))
    print(v["name"], flush=True)
