"""The STS3215 as a solid (model/sts3215.py), for the fit checks and the pictures.

Frame: origin on the shaft axis in the horn's outer face, z = shaft (out of the servo), x = across the length with
the case's far end toward -x."""
from __future__ import annotations

import cadquery as cq

from ..model import sts3215 as S
from .lib import box, cyl_z


def servo(horn: bool = True, plugs: bool = True, rear_horn: bool = False) -> cq.Workplane:
    hb = S.W / 2
    relief = cyl_z(S.RELIEF_R, -60, 5)
    w = box(-S.FAR, S.NEAR, -hb, hb, -S.REAR_LOW, -S.FRONT_LOW)
    w = w.union(box(-S.FAR, -S.TABS_A, -hb, hb, -10, -S.TABS).cut(relief))
    w = w.union(box(-S.PLATE_A[1], -S.PLATE_A[0], -S.PLATE_HB, S.PLATE_HB, -10, -S.PLATE).cut(relief))
    w = w.union(box(-S.FAR, -S.TABS_A, -hb, hb, -S.REAR_TABS, -25).cut(relief))
    w = w.union(box(-S.REAR_PLATE_A[1], -S.REAR_PLATE_A[0], -S.REAR_PLATE_HB, S.REAR_PLATE_HB, -S.REAR_PLATE, -25))
    w = w.union(cyl_z(S.POST_D / 2, -S.POST, -25)).union(cyl_z(S.SPLINE_D / 2, -10, -S.SPLINE))
    for x, y in S.FRONT_HOLES:
        for s in (1, -1):
            w = w.cut(cyl_z(0.75, -10, 0, x=-x, y=s * y))
    if plugs:
        w = w.union(box(-S.PLUG_A[1], -S.PLUG_A[0], -S.PLUG_HB, S.PLUG_HB, -S.PLUG_BACK, -30))
    if horn:
        w = w.union(horn_solid())
    if rear_horn:
        w = w.union(cyl_z(S.HORN_D / 2, -S.REAR_HORN[1], -S.REAR_HORN[0])).union(cyl_z(4.5, -S.REAR_HORN[1], -S.REAR_LOW))
    return w


def horn_solid(screw: bool = True) -> cq.Workplane:
    h = cyl_z(S.HORN_D / 2, -S.HORN_T, 0).union(cyl_z(S.HORN_HUB[0] / 2, -S.HORN_HUB[1], 0))
    return h.union(cyl_z(S.SCREW_HEAD[0] / 2, -1.0, S.SCREW_HEAD[1])) if screw else h
