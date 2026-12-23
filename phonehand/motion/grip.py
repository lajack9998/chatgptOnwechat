"""Grip squeeze of the holding (left) hand: how the tendon servos make the fingertips press the phone's edge.

The grip pose (model/scene.solve_grip) only puts the fingertips on the far edge; on its own it presses with the
pads' pre-compression (< 1 N), too little for a phone lying on a ~35 deg incline.  The force comes from the
servos: each gripping finger's two tendon loops (MCP, PIP) are driven in position mode to a goal OVERTRAVEL_DEG
of capstan rotation past the contact, with the servo's running torque limit (RAM register 48) set to the
tension that gives the commanded joint torque.  The servo then sits in its torque limit and presses with that
torque - the way Feetech-driven grippers hold an object.  If the phone is taken away, the finger closes by the
over-travel and stops there.

How hard, as a person grips (grip force is set ahead of the load one expects: Johansson & Westling 1984;
Flanagan & Wing 1993):
* HOLD - nothing touches the phone: the phone's weight (x2 for the arm's motion) with gravity tilted up to
  +-20 deg (sway, presentations);
* ENGAGED - the other hand works near the phone (the cable): plus the plug push / unplug pull (x1.4);
* BRACE - the other hand is about to touch the screen at a known point (and, for a swipe, in a known
  direction): that press (and drag) x1.4, anywhere within 5 mm of the aim point, with the phone's weight x1.25
  (the arm is braced and still during a touch) tilted up to +-20 deg.  Solved for each touch
  (a 5-contact linear programme, ~10 ms) when the touch is planned (motion/hold.LiveHold.brace).

The contact model (where the fingertips, the palm shell and the thumb's CMC yoke touch the bumpered phone,
each finger's contact Jacobian, the joint stops, the torque limits) is measured on the assembled meshes by
analysis.checks grip_checks and written to out/grip_model.json; the same code here then checks every touch on
the tap grid and every swipe (grip/* items of the analysis).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model import params as P

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "out", "grip_model.json")
OVERTRAVEL_DEG = 20.0      # capstan goal past the contact: more than the tendon stretch + pad compression at the
                           # largest tension (~2 mm on a 0.5 mm Dyneema loop at ~40 N = ~11 deg on the 10 mm capstan)
G = 9.81
MU = 0.6                   # pad (or PA12 shell) on the TPU bumper: assumed, not measured
MU_SHEATH = 0.15           # as analysis.checks (tests/test_grip.py keeps them equal)
SHEATH_BEND_DEG = 150.0    # forearm + wrist + palm (sum of analysis.checks SHEATH_BEND_DEG)
MU_GROOVE = 0.20
DYN = 2.0                  # dynamic factor on the phone weight while the holding arm moves (hold, engaged)
DYN_BRACED = 1.25          # ... during a touch: presentations are finished before it and the sway set-point is
                           # braced down (motion/hold.LiveHold.brace), so the arm is all but still
TILT_DEG = 20.0            # gravity checked tilted +-20 deg about the phone's u and v axes
EXT_FACTOR = 1.4           # safety factor on the other hand's loads (taps, drags, the cable)
TAP_N = 1.6                # design press: above the largest the 8-world run measured (tap 1.44 N, home 1.56 N)
DRAG_N = 0.5               # swipe drag along the glass
AIM_MM = 5.0               # the touch may land anywhere within this of the aim point
UNPLUG_N = 4.0             # top of the magnet break-away range (sim/charger.py: 2-4 N)
PLUG_N = 2.0               # push along the port while the magnet captures
# use of the tendon torque limit (the EEPROM cap, 1/2 stall) allowed per level: HOLD is continuous, so within the
# servo's continuous rating (1/3 stall = 0.667 of the cap); ENGAGED and BRACE last seconds (loads already x1.4)
USE_LIMIT = {"hold": P.STS3215.rated_kgcm / P.STS3215.stall_kgcm / P.TENDON_TORQUE_FRAC,
             "engaged": 1.0, "brace": 1.0}


def load_model(path: str = MODEL_PATH) -> dict:
    with open(path) as f:
        M = json.load(f)
    for k in ("g", "com", "yoke_row"):
        if M.get(k) is not None:
            M[k] = np.asarray(M[k], float)
    M["J"] = [np.asarray(J, float) for J in M["J"]]
    M["contacts"] = [(np.asarray(p, float), np.asarray(n, float)) for p, n in M["contacts"]]
    return M


def _rot(axis, deg):
    a = math.radians(deg)
    x = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _wrench(f, p_mm, base=None):
    f = np.asarray(f, float)
    w = np.concatenate([f, np.cross(np.asarray(p_mm, float) / 1000.0, f)])
    return w if base is None else base + w


def gravity_loads(M, dyn: float = DYN) -> List[Tuple[str, np.ndarray]]:
    out = []
    for nm, gv in [("", M["g"])] + [(f" tilt {a}{s:+.0f}", _rot(v, s) @ M["g"])
                                    for a, v in (("u", (1, 0, 0)), ("v", (0, 1, 0))) for s in (TILT_DEG, -TILT_DEG)]:
        out.append(("gravity" + nm, _wrench(M["m"] * G * dyn * gv, M["com"] * 1000.0)))
    return out


def _base(M, dyn: float = DYN):
    return _wrench(M["m"] * G * dyn * M["g"], M["com"] * 1000.0)


def touch_loads(M, points: Sequence[Tuple[float, float]], drag: Tuple[float, float] = (0.0, 0.0),
                press_n: float = TAP_N) -> List[Tuple[str, np.ndarray]]:
    """A press (and drag, N along the glass) at the given screen points (a swipe: its start and end), x
    EXT_FACTOR, anywhere within AIM_MM of each point; plus the gravity cases (convexity covers what lies between)."""
    f = EXT_FACTOR * np.array([drag[0], drag[1], -press_n])
    out = list(gravity_loads(M, DYN_BRACED))
    b = _base(M, DYN_BRACED)
    for u, v in points:
        for du, dv in ((-AIM_MM, -AIM_MM), (AIM_MM, -AIM_MM), (-AIM_MM, AIM_MM), (AIM_MM, AIM_MM)):
            out.append((f"touch({u:.0f},{v:.0f})", _wrench(f, (u + du, v + dv, 0.0), b)))
    return out


def cable_loads(M) -> List[Tuple[str, np.ndarray]]:
    port = (0.0, -M["Hp"] / 2, -M["Tp"] / 2)
    b = _base(M)
    return list(gravity_loads(M)) + [("unplug", _wrench((0, -EXT_FACTOR * UNPLUG_N, 0), port, b)),
                                     ("plug", _wrench((0, EXT_FACTOR * PLUG_N, 0), port, b))]


def _cone_tangents(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return [t1, -t1, t2, -t2]


def solve(M, loads, level: str = "brace", mu: float = MU, tau: Optional[np.ndarray] = None) -> dict:
    """Friction-cone statics of the grip (inscribed friction pyramids at the measured contacts).
    tau None: the commanded torques (MCP, PIP per gripping finger, shared by all `loads`) that hold every load
    with the least largest use |tau| / limit.  tau given: check that exactly these torques hold each load.
    Per load: the phone's equilibrium; each finger's MCP / PIP balance J^T F = tau, with a stop reaction where the
    joint rests on its stop (a stop at full flexion takes surplus flexion torque); the index abduction servo
    (holding position) within its capacity; the thumb's CMC-abduction moment from the yoke contact within its
    loop's capacity, or onto the end stop the thumb rests on.
    Returns ok, use, tau, and per contact the largest force (N) and the largest index abduction torque."""
    from scipy.optimize import linprog
    cols = []
    for ci, (p, n) in enumerate(M["contacts"]):
        for t in _cone_tangents(n):
            cols.append((p, n + mu * t, ci))
    nc = len(cols)
    A = np.zeros((6, nc))
    for k, (p, d, ci) in enumerate(cols):
        A[:3, k] = d
        A[3:, k] = np.cross(p / 1000.0, d)
    nf = M["nf"]
    stops = [(fi, jj, M["stops"][fi][jj]) for fi in range(nf) for jj in range(2) if M["stops"][fi][jj]]
    ns = len(stops)
    jt = []
    for fi in range(nf):
        for jj in range(2):
            row = np.zeros(nc)
            for k, (_, d, ci) in enumerate(cols):
                if ci == fi:
                    row[k] = M["J"][fi][:, 1 + jj] @ d
            jt.append((fi, jj, row))
    abd = np.zeros(nc)
    yoke = np.zeros(nc)
    for k, (_, d, ci) in enumerate(cols):
        if ci == M["abd_idx"]:
            abd[k] = M["J"][ci][:, 0] @ d
        if ci == M["yoke"]:
            yoke[k] = M["yoke_row"] @ d
    cap_abd = M["abd_cap"]["hold" if level == "hold" else "brace"]
    lims = np.array([M["lims"][fi][jj] for fi in range(nf) for jj in range(2)])

    def blocks(nh):
        nv = nh + nc + ns
        Aeq, Aub, bub = [], [], []
        for i in range(6):
            r = np.zeros(nv); r[nh:nh + nc] = A[i]; Aeq.append(r)
        for idx, (fi, jj, row) in enumerate(jt):
            r = np.zeros(nv); r[nh:nh + nc] = row
            if nh:
                r[idx] = -1.0
            for si, (sf, sj, side) in enumerate(stops):
                if (sf, sj) == (fi, jj):
                    r[nh + nc + si] = 1.0 if side == "hi" else -1.0
            Aeq.append(r)
        for sg in (1.0, -1.0):
            r = np.zeros(nv); r[nh:nh + nc] = sg * abd; Aub.append(r); bub.append(cap_abd)
        if M["yoke"] is not None:
            cap, on_lo = M["thumb_cap"]
            r = np.zeros(nv); r[nh:nh + nc] = yoke; Aub.append(r); bub.append(cap)
            if not on_lo:
                r = np.zeros(nv); r[nh:nh + nc] = -yoke; Aub.append(r); bub.append(cap)
        return Aeq, Aub, bub

    def forces(x):
        F = np.zeros((len(M["contacts"]), 3))
        for k, (_, d, ci) in enumerate(cols):
            F[ci] += x[k] * d
        return np.linalg.norm(F, axis=1)

    if tau is None:
        nh = 2 * nf + 1
        nv1 = nc + ns
        nl = len(loads)
        N = nh + nl * nv1
        Aeq, beq, Aub, bub = [], [], [], []
        for li, (_, w) in enumerate(loads):
            e, u, b = blocks(nh)
            off = nh + li * nv1
            for rr, rhs in zip(e, list(-w) + [0.0] * len(jt)):
                big = np.zeros(N); big[:nh] = rr[:nh]; big[off:off + nv1] = rr[nh:]
                Aeq.append(big); beq.append(rhs)
            for rr, rhs in zip(u, b):
                big = np.zeros(N); big[off:off + nv1] = rr[nh:]
                Aub.append(big); bub.append(rhs)
        for i in range(2 * nf):
            for sg in (1.0, -1.0):
                big = np.zeros(N); big[i] = sg; big[2 * nf] = -lims[i]
                Aub.append(big); bub.append(0.0)
        c = np.zeros(N); c[2 * nf] = 1.0
        for li in range(nl):
            c[nh + li * nv1:nh + li * nv1 + nc] = 1e-5        # tie-break: least contact force
        r = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(Aeq), b_eq=np.array(beq),
                    bounds=[(None, None)] * (2 * nf) + [(0, None)] * (1 + nl * nv1), method="highs")
        if not r.success:
            return {"ok": False, "use": float("inf"), "tau": None}
        tau = r.x[:2 * nf].copy()
    tau = np.asarray(tau, float)
    use = float(np.max(np.abs(tau) / lims))
    abd_max, fmax = 0.0, np.zeros(len(M["contacts"]))
    for name, w in loads:
        e, u, b = blocks(0)
        c = np.zeros(nc + ns); c[:nc] = 1.0
        r = linprog(c, A_ub=np.array(u), b_ub=np.array(b), A_eq=np.array(e),
                    b_eq=np.concatenate([-w, tau]), bounds=[(0, None)] * (nc + ns), method="highs")
        if not r.success:
            return {"ok": False, "use": use, "tau": tau, "failed": name}
        x = r.x[:nc]
        abd_max = max(abd_max, abs(float(abd @ x)))
        fmax = np.maximum(fmax, forces(x))
    return {"ok": True, "use": use, "tau": tau, "abd_max": abd_max, "fmax": fmax,
            "use_ok": use <= USE_LIMIT[level] + 1e-9}


def loop_tensions(M, tau: Sequence[float]) -> Dict[str, float]:
    """Servo-side tension (N) of each squeezed loop for joint torques tau (MCP, PIP per gripping finger): the PIP
    loop passes the MCP at r_pass, so it flexes the MCP too; the MCP loop supplies the rest (negative = its
    extensor side)."""
    sheath = math.exp(-MU_SHEATH * math.radians(SHEATH_BEND_DEG))
    out = {}
    for i, name in enumerate(M["fingers"]):
        f = P.FINGERS[name]
        t_mcp, t_pip = tau[2 * i], tau[2 * i + 1]
        groove = math.exp(-MU_GROOVE * math.radians(f.joints[0].hi))
        T_pip = t_pip / (sheath * groove * f.joints[1].r_tendon / 1000.0)
        T_mcp = (t_mcp - sheath * T_pip * f.r_pass / 1000.0) / (sheath * f.joints[0].r_tendon / 1000.0)
        out[f"{name}_mcp"], out[f"{name}_pip"] = T_mcp, T_pip
    return out


def servo_commands(M, tau: Sequence[float], contact_steps: Dict[int, int]) -> Dict[int, Tuple[float, int]]:
    """{servo id: (running torque limit as a fraction of stall, goal position in steps)} for the squeeze.
    contact_steps: each loop servo's position at the grip pose (from the motor map / the encoders)."""
    from .tendon import SERVO_IDS
    S = P.STS3215
    stall = S.stall_kgcm * G / 100.0
    rc = P.FOREARM.capstan_r / 1000.0
    over = int(round(OVERTRAVEL_DEG / 360.0 * S.steps_per_rev))
    out = {}
    for loop, T in loop_tensions(M, tau).items():
        sid = SERVO_IDS[loop]
        frac = min(abs(T) * rc / stall, P.TENDON_TORQUE_FRAC)
        out[sid] = (round(frac, 4), int(contact_steps[sid]) + (over if T >= 0 else -over))
    return out


def apply(bus, M, tau, contact_steps: Dict[int, int]) -> Dict[int, Tuple[float, int]]:
    """Write the squeeze to the left arm's bus: running torque limits first, then the over-travel goals.  The
    EEPROM cap written by Bus.configure_tendons stays the ceiling (servo_commands never exceeds it)."""
    cmd = servo_commands(M, tau, contact_steps)
    for sid, (frac, _) in cmd.items():
        bus.set_torque_limit(sid, frac)
    bus.sync_goal({sid: goal for sid, (_, goal) in cmd.items()})
    return cmd


@dataclass
class Squeeze:
    level: str
    load: Optional[tuple]
    tau: Optional[np.ndarray]
    use: float
    ok: bool


class GripController:
    """Chooses the squeeze for what the other hand is about to do (used by motion/hold.LiveHold)."""

    def __init__(self, M: Optional[dict] = None):
        self.M = M if M is not None else load_model()
        self._fixed = {"hold": solve(self.M, gravity_loads(self.M), "hold"),
                       "engaged": solve(self.M, cable_loads(self.M), "engaged")}

    def level(self, name: str) -> Squeeze:
        r = self._fixed[name]
        return Squeeze(name, None, r["tau"], r["use"], bool(r["ok"] and r["use_ok"]))

    def for_touch(self, load: tuple) -> Squeeze:
        """load: ("tap", u, v) / ("swipe", u0, v0, u1, v1) in screen mm, ("cable",)."""
        kind = load[0]
        if kind == "cable":
            return self.level("engaged")
        if kind == "swipe":
            u0, v0, u1, v1 = load[1:5]
            d = np.array([u1 - u0, v1 - v0], float)
            d = DRAG_N * d / max(np.linalg.norm(d), 1e-9)
            loads = touch_loads(self.M, [(u0, v0), (u1, v1)], (float(d[0]), float(d[1])))
        else:
            loads = touch_loads(self.M, [(load[1], load[2])])
        r = solve(self.M, loads, "brace")
        if not r["ok"]:
            return Squeeze("brace", load, None, float("inf"), False)
        return Squeeze("brace", load, r["tau"], r["use"], bool(r["use_ok"]))
