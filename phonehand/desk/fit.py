"""Does the real STS3215 (cad/sts.py, plugs and horn included) fit the desk edition's printed parts?

    python -m phonehand.desk.fit        -> out/desk/fit.json

For each of the five servos of an arm: no overlap with its housing, lid and screws; the way in (horn off, cables
plugged in) and the horn's way on are free; the wires have a free path out; what turns on the horn stands exactly
on it.  Also the shoulder screw, the bearing and the caps at J2-J4, and the length of every horn and case screw.
All overlaps are exact solid booleans (mm^3)."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from functools import lru_cache
from typing import Dict, List, Tuple

import cadquery as cq
import numpy as np

from ..cad import sts as STS
from ..cad.lib import cyl_y, place, rod
from ..model import sts3215 as SV
from . import cad as C
from . import kin as K
from . import params as D

TOL = 0.3        # mm^3
A = D.ARM
AXIS = K.tr(0, D.HORN_Y, 0) @ K.rotx(-math.pi / 2)              # servo frame -> joint frame (shaft = +y)


def vol(a: cq.Workplane, b: cq.Workplane) -> float:
    r = a.intersect(b)
    return float(sum(s.Volume() for s in r.solids().vals()))


def seats() -> Dict[str, dict]:
    """name -> servo pose, the parts around it, the direction it goes in from, what turns on its horn, wire path."""
    zt = A.foot_top + A.turntable_t
    tower = K.tr(0, 0, zt) @ K.roty(-math.pi / 2) @ K.tr(A.H2 - zt)
    wrist = K.tr(A.L4 - D.BOSS) @ K.roty(math.pi / 2)                    # servo z -> x, servo x -> -z ...
    wrist = wrist @ K.rotz(math.pi)                                      # ... turned: far end down (-z)
    a = -(SV.PLUG_A[0] + SV.PLUG_A[1]) / 2
    y1, y2 = D.HORN_Y - SV.PLUG_BACK - 1.7, C.WIRE_Y + 1.7

    def side(L, x_end, drop=False):
        """From behind the plugs along the -y wall."""
        p = [(L + a, y1, 4.0), (L + a - 6.0, y2, 4.0), (x_end, y2, 4.0)]
        return p + ([(x_end, y2, -30.0)] if drop else [])
    xj = A.L2, A.L3
    return {
        "J1": dict(T=K.tr(0, 0, A.foot_top - D.BOSS), way=(0, 0, -1), hosts=["desk_base_foot"], lids=["desk_base_pad"],
                   turns=[("desk_shoulder", np.eye(4))], wires=[(a, 0, A.foot_top - D.BOSS - SV.PLUG_BACK - 1.7), (-26, 0, 2.2), (-60, 0, 2.2)]),
        "J2": dict(T=tower @ AXIS, way=(1, 0, 0), hosts=["desk_shoulder"], lids=["desk_shoulder_lid"],
                   turns=[("desk_upper_arm", K.tr(0, 0, A.H2))],
                   wires=[(tower @ np.array([*p, 1]))[:3] for p in ((a, y1, 4.0), (a - 6, y2, 4.0), (-27.0, y2, 4.0), (-27.0, y2, -30.0))]),
        "J3": dict(T=K.tr(xj[0]) @ AXIS, way=(0, 0, -1), hosts=["desk_upper_arm"], lids=["desk_upper_arm_lid"],
                   turns=[("desk_forearm", K.tr(xj[0]))], wires=side(xj[0], 50.0) + [(36.5, -8.0, 0.0), (36.5, 0.0, -30.0)]),
        "J4": dict(T=K.tr(xj[1]) @ AXIS, way=(0, 0, -1), hosts=["desk_forearm"], lids=["desk_forearm_lid"],
                   turns=[("desk_wrist", K.tr(xj[1]))], wires=side(xj[1], 70.0)),
        "J5": dict(T=wrist, way=(0, 0, -1), hosts=["desk_wrist"], lids=["desk_wrist_lid"],
                   turns=[("desk_clamp_rail", K.tr(A.L4)), ("desk_wrist_hub", K.tr(A.L4 - 7.0))],
                   wires=[(A.L4 - D.BOSS - SV.PLUG_BACK - 1.0, 0, a), (A.L4 - D.BOSS - SV.PLUG_BACK - 1.0, 0, -60.0)]),
    }


def tube(points, r: float = 1.0) -> cq.Workplane:
    out = None
    for p, q in zip(points[:-1], points[1:]):
        s = rod(tuple(p), tuple(q), r)
        out = s if out is None else out.union(s)
    return out


@lru_cache(maxsize=1)
def arm_parts() -> Dict[str, cq.Workplane]:
    """The parts around the STS3215s (the hand's other parts have their own checks in desk/analysis.py)."""
    from .hand_cad import wrist_hub
    out = {"desk_base_foot": C.base_foot(), "desk_base_pad": C.base_pad(), "desk_joint_cap": C.joint_cap(),
           "desk_clamp_rail": C.clamp_rail(), "desk_wrist_hub": wrist_hub()}
    for d in (C.shoulder(), C.link(A.L2, "desk_upper_arm"), C.link(A.L3, "desk_forearm", xb=D.U_LEN), C.wrist()):
        out.update(d)
    return out


def _joint(j: str) -> Tuple[list, dict]:
    P, s, bad, seat = arm_parts(), seats()[j], [], {}

    def note(what: str, v: float) -> None:
        if v > TOL:
            bad.append([what, round(v, 2)])
    full, bare, horn = STS.servo(), STS.servo(horn=False), STS.horn_solid()
    sv = place(full, s["T"])
    for p in s["hosts"] + s["lids"]:
        pad = K.tr(0, 0, 0.11) if p == "desk_base_pad" else np.eye(4)          # the pad presses 0.1 mm on purpose
        note(f"{j} servo in {p}", vol(place(sv, pad), P[p]))
    for h in s["hosts"]:
        for d in (1, 2, 3, 5, 8, 12, 17, 23, 30, 38, 46):
            m = place(bare, K.tr(*(d * np.array(s["way"], float))) @ s["T"])
            note(f"{j} servo on its way into {h}, {d} mm out", vol(m, P[h]))
        for d in (1, 2, 4, 6, 9):
            note(f"{j} horn {d} mm above its seat, {h}", vol(place(horn, s["T"] @ K.tr(0, 0, d)), P[h]))
    for p, T in s["turns"]:
        q = place(P[p], T)
        note(f"{j} servo in {p}", vol(sv, q))
        touch = vol(place(horn, s["T"] @ K.tr(0, 0, 0.1)), q)
        seat[f"{j} {p}"] = round(touch / 0.1, 0)
        if touch / 0.1 < 100:
            bad.append([f"{j} {p} does not stand on the horn", touch])
        for hst in s["hosts"]:
            note(f"{p} in {hst}", vol(q, P[hst]))
    if j in ("J2", "J3", "J4"):                     # the fork slides over the round end before the horn's centre
        up = np.array([0, 0, 1.0] if j == "J2" else [1.0, 0, 0])                        # screw goes in through it
        h0, (p, T) = place(STS.horn_solid(screw=False), s["T"]), s["turns"][0]
        for d in (1, 3, 6, 10, 15, 20, 26, 33):
            q = place(P[p], K.tr(*(d * up)) @ T)
            note(f"{p} sliding on, {d} mm out, horn", vol(q, h0))
            note(f"{p} sliding on, {d} mm out, {s['hosts'][0]}", vol(q, P[s["hosts"][0]]))
    w = tube(s["wires"])
    for p in s["hosts"] + s["lids"]:
        note(f"{j} wires in {p}", vol(w, P[p]))
    note(f"{j} wires in the servo", vol(w, place(bare, s["T"])))
    return bad, seat


def run() -> dict:
    P = arm_parts()
    res: dict = {"tolerance_mm3": TOL, "bad": []}

    def note(what: str, v: float) -> None:
        if v > TOL:
            res["bad"].append([what, round(v, 2)])
    for nm, wp in P.items():
        n = len(wp.solids().vals())
        if n != 1 or not all(s.isValid() for s in wp.solids().vals()):
            res["bad"].append([f"{nm}: {n} solids", 0])
    with mp.get_context("spawn").Pool(3) as pool:                   # (a forked OpenCascade hangs)
        for bad, seat in pool.imap(_joint, ["J3", "J4", "J2", "J5", "J1"]):
            res["bad"] += bad
            res.setdefault("horn_seat_mm2", {}).update(seat)
    # bearing side of J2..J4
    yo = D.IDLER_OUT
    screw = cyl_y(2.0, -yo - 0.1, -yo + 4.9).union(cyl_y(3.5, -yo - 3.1, -yo - 0.1)).union(cyl_y(1.5, -yo + 4.9, -yo + 9.9))
    brg = cyl_y(D.BRG[1] / 2, -yo, -yo + D.BRG[2]).union(cyl_y(D.BRG[3] / 2, -D.IDLER_IN - D.BRG[4], -D.IDLER_IN)).cut(cyl_y(2.0, -60, 60))
    cap = place(P["desk_joint_cap"], K.tr(0, -yo, 0) @ K.rotx(math.pi / 2))
    for child, host, L in (("desk_upper_arm", "desk_shoulder", None), ("desk_forearm", "desk_upper_arm", A.L2), ("desk_wrist", "desk_forearm", A.L3)):
        note(f"shoulder screw in {child}", vol(screw, P[child]))
        note(f"bearing in {child}", vol(brg, P[child]))
        note(f"cap in {child}", vol(cap, P[child]))
        T = K.tr(0, 0, -A.H2) if L is None else K.tr(-L)
        h = place(P[host], T)
        note(f"bearing in {host}", vol(brg, h))
        note(f"shoulder screw in {host}", vol(screw, h))           # the M3 thread stands in the insert's hole
    note("cap on the shoulder screw", vol(cap, screw))
    # screws: (length, plastic under the head, what it enters, thickness there, room behind)
    t = SV.HORN_T
    room = SV.FRONT_LOW - SV.HORN_T
    res["screws"] = {}
    for nm, ln, grip in (("cheek M3x8 countersunk", 8.0, D.CHEEK_T + D.BOSS), ("J1 turntable M3x8", 8.0, 5.5),
                         ("clamp rail M3x6", 6.0, 3.5), ("wrist hub M3x6", 6.0, 3.5)):
        into = ln - grip
        res["screws"][nm] = {"in_horn_mm": round(min(into, t), 2), "past_horn_mm": round(max(0.0, into - t), 2), "ok": t - 0.01 <= into < t + room - 0.5}
    grip = D.LINK_HW - 1.4 - (D.HORN_Y - SV.TABS)
    res["screws"]["case M2x6 self-tapping"] = {"in_case_mm": round(6.0 - grip, 2), "ok": 3.0 <= 6.0 - grip <= 5.0}
    res["bad"] += [[k, v] for k, v in res["screws"].items() if not v["ok"]]
    res["ok"] = not res["bad"]
    return res


if __name__ == "__main__":
    from .build import OUT
    r = run()
    with open(os.path.join(OUT, "fit.json"), "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))
