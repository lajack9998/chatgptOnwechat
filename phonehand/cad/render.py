"""Off-screen shaded renders of meshes with VTK (OSMesa/EGL), used for docs and review."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import trimesh

PALETTE = {
    "bone": (0.93, 0.91, 0.86),
    "skin": (0.96, 0.80, 0.69),
    "dark": (0.22, 0.23, 0.26),
    "tpu": (0.30, 0.32, 0.36),
    "accent": (0.10, 0.45, 0.85),
    "metal": (0.70, 0.72, 0.75),
    "phone": (0.08, 0.08, 0.10),
    "screen": (0.15, 0.35, 0.55),
    "servo": (0.12, 0.12, 0.12),
    "orange": (0.95, 0.55, 0.15),
}


def render(items: Sequence[Tuple[trimesh.Trimesh, Tuple[float, float, float]]], path: str,
           size=(1600, 1200), view: Tuple[float, float] = (35.0, 25.0), zoom: float = 1.0,
           up=(0, 0, 1), bg=(1.0, 1.0, 1.0), edges: bool = False, focal: Optional[Sequence[float]] = None,
           title: Optional[str] = None) -> str:
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    ren = vtk.vtkRenderer()
    ren.SetBackground(*bg)
    ren.SetBackground2(0.86, 0.89, 0.94)
    ren.GradientBackgroundOn()
    allpts = []
    for mesh, color in items:
        if mesh is None or len(mesh.faces) == 0:
            continue
        pts = vtk.vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
        f = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).astype(np.int64).ravel()
        cells = vtk.vtkCellArray()
        cells.SetCells(len(mesh.faces), numpy_to_vtkIdTypeArray(f, deep=True))
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetPolys(cells)
        nrm = vtk.vtkPolyDataNormals()
        nrm.SetInputData(pd)
        nrm.SetFeatureAngle(35)
        nrm.SplittingOn()
        m = vtk.vtkPolyDataMapper()
        m.SetInputConnection(nrm.GetOutputPort())
        a = vtk.vtkActor()
        a.SetMapper(m)
        p = a.GetProperty()
        p.SetColor(*color)
        p.SetSpecular(0.25)
        p.SetSpecularPower(25)
        p.SetDiffuse(0.85)
        p.SetAmbient(0.18)
        if edges:
            p.EdgeVisibilityOn()
            p.SetEdgeColor(0.3, 0.3, 0.3)
        ren.AddActor(a)
        allpts.append(mesh.bounds)
    b = np.array(allpts)
    lo, hi = b[:, 0].min(0), b[:, 1].max(0)
    c = (lo + hi) / 2 if focal is None else np.asarray(focal)
    rad = np.linalg.norm(hi - lo) / 2
    az, el = np.radians(view[0]), np.radians(view[1])
    up = np.asarray(up, float)
    # camera direction in a frame where 'up' is z
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    if not np.allclose(up, (0, 0, 1)):
        z = up / np.linalg.norm(up)
        x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        d = d[0] * x + d[1] * y + d[2] * z
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(*c)
    cam.SetPosition(*(c + d * rad * 3.2 / zoom))
    cam.SetViewUp(*up)
    cam.SetViewAngle(30)
    ren.ResetCameraClippingRange()
    light = vtk.vtkLight()
    light.SetLightTypeToCameraLight()
    light.SetPosition(0.6, 1.0, 1.0)
    light.SetIntensity(0.9)
    ren.AddLight(light)
    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetSize(*size)
    win.SetMultiSamples(8)
    win.AddRenderer(ren)
    if title:
        t = vtk.vtkTextActor()
        t.SetInput(title)
        t.GetTextProperty().SetFontSize(28)
        t.GetTextProperty().SetColor(0.15, 0.15, 0.2)
        t.SetPosition(20, size[1] - 50)
        ren.AddActor2D(t)
    win.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(win)
    w2i.Update()
    wr = vtk.vtkPNGWriter()
    wr.SetFileName(path)
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    return path
