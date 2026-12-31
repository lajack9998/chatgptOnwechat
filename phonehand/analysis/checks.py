"""Engineering verification of the PhoneHand design.

Every check returns a dict  {"name", "status": PASS|WARN|FAIL, "value", "limit", "detail"}.
`python -m phonehand.analysis.checks` runs everything against the built parts in phonehand/out
and writes out/analysis.json and out/ANALYSIS.md.

Sources of numbers that are not computed here:
  * Feetech STS3215 (7.4 V): stall 19.5 kg.cm, 0.222 s/60 deg no-load, 4096 steps/rev, ~0.5 deg gear backlash
  * UHMWPE 0.5 mm braid: MBS 265 N; crimp/knot efficiency 0.6 (conservative)
  * friction: UHMWPE in PTFE  mu = 0.12-0.15 ; UHMWPE on PETG groove  mu = 0.20 ; TPU 85A on TPU 95A  mu >= 0.6
  * AAOS normative ROM (in params.JointSpec.human_lo / human_hi)
  * human touchscreen taps: 0.3-1.5 N, 100-200 ms contact; iOS / Android minimum target ~7-9 mm
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from ..cad_geometry import PAD_T
from ..model import params as P
from ..model.kinematics import FingerKin, HandPose, ThumbKin, MIRROR, apply

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
G = 9.81

# design constants used by the checks (documented in docs/DESIGN.md)
MU_SHEATH = 0.15
MU_GROOVE = 0.20
CRIMP_EFF = 0.6
SERVO_BACKLASH_DEG = 0.5
SERVO_SPEED_DPS = 60.0 / 0.222
TORQUE_LIMIT_FRAC = P.TENDON_TORQUE_FRAC   # firmware torque cap on tendon servos (feetech.Bus.configure_tendons)
TAP_FORCE_N = 1.5                 # design press force (human taps 0.3-1.5 N)
GRIP_DYN = 2.0                    # dynamic factor on the phone weight (hand moves / taps)
SHEATH_BEND_DEG = {"forearm": 40.0, "wrist": 75.0, "palm": 35.0}   # worst-case total bend per region


def item(name, ok, value, limit, detail="", warn=False):
    return {"name": name, "status": "PASS" if ok else ("WARN" if warn else "FAIL"),
            "value": value, "limit": limit, "detail": detail}


def load_parts() -> Dict[str, dict]:
    with open(os.path.join(OUT, "parts.json")) as f:
        return json.load(f)


def part_mesh(name: str, info: dict) -> trimesh.Trimesh:
    files = info["files"]
    rel = files.get("right") or files.get("common")
    return trimesh.load(os.path.join(OUT, rel))


# =============================================================================== 1. printability
def slicer_thin_fraction(m: trimesh.Trimesh, axis: int, layer: float = 0.2, nozzle: float = 0.4) -> Tuple[float, float]:
    """Slice like a slicer (layers normal to `axis`) and open each layer morphologically.

    Returns the volume fractions of material narrower than one extrusion line (< nozzle: a slicer
    drops it or prints it under-extruded) and narrower than two lines (< 2*nozzle = 0.8 mm: printed as
    a single wall).  The opening also rounds sharp convex corners by r, so both numbers are slight
    over-estimates.
    """
    import manifold3d as mf
    R = np.eye(4)
    if axis != 2:                       # bring `axis` to z
        R[:3, :3] = np.roll(np.eye(3), 2 - axis, axis=0)
    M = mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                            tri_verts=np.asarray(m.faces, np.uint32))).transform(R[:3, :4])
    lo, hi = M.bounding_box()[2], M.bounding_box()[5]
    J = mf.JoinType.Round
    A = l1 = l2 = 0.0
    for z in np.arange(lo + layer / 2, hi, layer):
        cs = M.slice(float(z))
        a = cs.area()
        if a <= 0:
            continue
        A += a
        l1 += (cs - cs.offset(-nozzle / 2, J).offset(nozzle / 2, J)).area()
        l2 += (cs - cs.offset(-nozzle, J).offset(nozzle, J)).area()
    return (l1 / A, l2 / A) if A > 0 else (1.0, 1.0)


# features below one 0.4 mm line must be negligible; single-wall (< 0.8 mm) features are allowed where
# they are intended (pad / nail shells, groove cheeks, fillet run-outs) but must stay a small share
DROP_MAX = 0.01
SINGLE_WALL_MAX = 0.04


def printability(parts: Dict[str, dict]) -> List[dict]:
    res = []
    bed = np.array(P.PRINT_BED)
    for name, inf in parts.items():
        m = part_mesh(name, inf)
        bb = np.sort(np.array(inf["bbox_mm"]))
        fits = bool(np.all(bb <= np.sort(bed)))
        fr = [slicer_thin_fraction(m, ax) for ax in range(3)]
        drop = max(f[0] for f in fr)
        single = max(f[1] for f in fr)
        ok = inf["valid"] and inf["solids"] == 1 and inf["watertight"] and fits and drop <= DROP_MAX \
            and single <= SINGLE_WALL_MAX
        res.append(item(f"print/{name}", ok,
                        {"watertight": inf["watertight"], "solids": inf["solids"], "fits_bed": fits,
                         "vol_frac_below_0.4mm": round(drop, 4), "vol_frac_below_0.8mm": round(single, 4),
                         "material": inf["material"]},
                        f"single valid watertight solid, fits the bed; worst slicing axis: < {DROP_MAX:.0%} of the "
                        f"volume narrower than one 0.4 mm line, < {SINGLE_WALL_MAX:.0%} narrower than 0.8 mm"))
    return res


# =============================================================================== 2. ROM fidelity
def rom_fidelity() -> List[dict]:
    res = []
    joints = []
    for f in P.FINGERS.values():
        joints += [(j.name, j.lo, j.hi, j.human_lo, j.human_hi, j.hard_lo, j.hard_hi) for j in f.joints]
        if f.abd_actuated:
            # human MCP ab/adduction (AAOS ~20 deg abduction); adduction of the border fingers ends where the
            # finger meets its neighbour (~5 deg past straight), as in a real hand without scissoring
            hlo, hhi = (-5.0, 20.0) if f.abd_hi > abs(f.abd_lo) else (-20.0, 5.0)
            joints.append((f"{f.name}_abd", f.abd_lo, f.abd_hi, hlo, hhi, None, None))
    T = P.THUMB
    joints += [(j.name, j.lo, j.hi, j.human_lo, j.human_hi, j.hard_lo, j.hard_hi) for j in T.joints]
    # joints without a modelled mechanical stop (servo/linkage travel only): None, reported as such
    joints.append(("thumb_cmc_flex", T.cmc_flex[0], T.cmc_flex[1], -15.0, 45.0, None, None))
    joints.append(("thumb_cmc_abd", T.cmc_abd[0], T.cmc_abd[1], 0.0, 60.0, None, None))
    W = P.WRIST
    joints.append(("wrist_flex", W.flex_lo, W.flex_hi, -70.0, 80.0, None, None))
    joints.append(("wrist_dev", W.dev_lo, W.dev_hi, -20.0, 30.0, None, None))
    for name, lo, hi, hlo, hhi, hard_lo, hard_hi in joints:
        ov = max(0.0, min(hi, hhi) - max(lo, hlo))
        cov = ov / (hhi - hlo)
        if hard_lo is None:
            stops = "none modelled: software limit only (servo travel)"
            stops_ok = True
        else:
            stops = [hard_lo, hard_hi]
            stops_ok = hard_lo <= lo + 1e-6 and hard_hi >= hi - 1e-6
        ok = cov >= 0.80 and stops_ok
        res.append(item(f"rom/{name}", ok, {"robot": [lo, hi], "human_AAOS": [hlo, hhi], "coverage": round(cov, 2),
                                            "hard_stops": stops},
                        ">= 80% of the human range; where a mechanical stop is modelled, it lies outside the software range",
                        warn=cov >= 0.6 and stops_ok))
    # DIP/PIP coupling vs human free-motion ratio 0.67-0.84
    for f in P.FINGERS.values():
        rp, rd = f.dip_coupling
        r = rp / rd
        res.append(item(f"rom/{f.name}_dip_coupling", 0.6 <= r <= 0.9, round(r, 3), "0.60-0.90 (human 0.67-0.84)"))
    return res


# =============================================================================== 3. tendon drive
def loops() -> List[dict]:
    """Every antagonistic loop: joint it drives, its moment arm, the joints it passes and their arms."""
    out = []
    for f in P.FINGERS.values():
        jm, jp, jd = f.joints
        out.append({"loop": f"{f.name}_mcp", "r": jm.r_tendon, "range": (jm.lo, jm.hi),
                    "passes": [], "groove_wrap_deg": 0.0})
        out.append({"loop": f"{f.name}_pip", "r": jp.r_tendon, "range": (jp.lo, jp.hi),
                    "passes": [(f"{f.name}_mcp", f.r_pass, jm.lo, jm.hi)], "groove_wrap_deg": jm.hi})
    T = P.THUMB
    jm, ji = T.joints
    out.append({"loop": "thumb_cmc_abd", "r": T.abd_r_pulley, "range": T.cmc_abd, "passes": [], "groove_wrap_deg": 0})
    out.append({"loop": "thumb_cmc_flex", "r": T.cmc_r_pulley, "range": T.cmc_flex, "passes": [], "groove_wrap_deg": 0})
    out.append({"loop": "thumb_mcp", "r": jm.r_tendon, "range": (jm.lo, jm.hi),
                "passes": [], "groove_wrap_deg": 0.0, "sheath_to": "metacarpal"})
    out.append({"loop": "thumb_ip", "r": ji.r_tendon, "range": (ji.lo, ji.hi),
                "passes": [("thumb_mcp", P.FINGERS["index"].r_pass, jm.lo, jm.hi)], "groove_wrap_deg": jm.hi,
                "sheath_to": "metacarpal"})
    return out


def tendon_checks() -> List[dict]:
    res = []
    S = P.STS3215
    rc = P.FOREARM.capstan_r
    tau_stall = S.stall_kgcm * G / 100.0                   # N.m
    tau_lim = TORQUE_LIMIT_FRAC * tau_stall
    T_lim = tau_lim / (rc / 1000.0)
    mbs_eff = 265.0 * CRIMP_EFF
    res.append(item("tendon/strength_at_torque_limit", mbs_eff / T_lim >= 1.5, round(mbs_eff / T_lim, 2), ">= 1.5",
                    f"tension at the firmware torque limit {T_lim:.0f} N vs 265 N MBS x {CRIMP_EFF} crimp efficiency"))
    res.append(item("tendon/strength_at_stall", mbs_eff / (tau_stall / (rc / 1000)) >= 0.9,
                    round(mbs_eff / (tau_stall / (rc / 1000)), 2), ">= 0.9 (torque limit is the primary protection)",
                    "the cap is written to EEPROM by feetech.Bus.configure_tendons (survives power cycles); were it "
                    "lost, the crimp is the weak link - barrel adjusters allow re-tensioning",
                    warn=True))
    sheath_rad = math.radians(sum(SHEATH_BEND_DEG.values()))
    for lp in loops():
        lo, hi = lp["range"]
        dcable = lp["r"] * math.radians(hi - lo)
        dpass = sum(r * math.radians(h - l) for _, r, l, h in lp["passes"])
        cap_deg = math.degrees((dcable + dpass) / rc)
        eta = math.exp(-MU_SHEATH * sheath_rad) * math.exp(-MU_GROOVE * math.radians(lp["groove_wrap_deg"]))
        tau_joint = T_lim * eta * lp["r"] / 1000.0
        res.append(item(f"tendon/{lp['loop']}", cap_deg <= 300.0 and eta >= 0.4,
                        {"capstan_travel_deg": round(cap_deg, 1), "efficiency": round(eta, 2),
                         "joint_torque_Nm": round(tau_joint, 3),
                         "angle_resolution_deg": round(math.degrees((rc * 2 * math.pi / S.steps_per_rev) / lp["r"]), 3)},
                        "capstan travel <= 300 deg of the 360 deg servo range; efficiency >= 0.4"))
    # loop-length conservation: terminating loops wrap a circular groove on the child -> exact r*theta both sides.
    # passing loops wrap circular grooves on the parent tongue at r_pass -> flexor +r*dq, extensor -r*dq -> exact.
    # the abduction hinge is crossed by all 4 tendons of a finger at |y|<=2 inside the yoke slot:
    worst = 0.0
    for f in P.FINGERS.values():
        if not f.abd_actuated:
            continue
        for a in (f.abd_lo, f.abd_hi):
            # each tendon is offset 2 mm from the hinge axis: both strands of a loop sit on the same side
            worst = max(worst, 2 * 2.0 * math.sin(math.radians(abs(a)) / 2) * 2)
    # nothing in the loop is sprung: the take-up stretches the line (and compresses the sheath).  Braided UHMWPE
    # 0.5 mm: ~25 GPa effective on 0.196 mm^2 over a ~350 mm path, the PTFE sheath in series -> ~10-15 N/mm.
    # The extra tension at full abduction must leave the loop's working tension at the firmware cap.
    k_loop = 15.0
    T_lim = TORQUE_LIMIT_FRAC * S.stall_kgcm * G / 100.0 / (rc / 1000.0)
    extra = k_loop * worst
    res.append(item("tendon/abduction_loop_take_up", extra <= 0.25 * T_lim, round(worst, 2),
                    f"tension rise k x take-up <= 25 % of the capped tendon tension ({0.25 * T_lim:.0f} N)",
                    f"loop length change from crossing the MCP abduction hinge off-axis at full abduction: "
                    f"~{extra:.0f} N extra tension with an estimated {k_loop:.0f} N/mm loop stiffness (line stretch + sheath; "
                    "measure on the built hand) - absorbed by the line, no spring element", warn=True))
    return res


# =============================================================================== 4. forces & torques
def _tendon_torque_limits(f) -> Tuple[float, float]:
    """(MCP, PIP) joint torque the firmware-capped tendon servo can deliver, N*m (sheath and groove friction)."""
    S = P.STS3215
    T_lim = TORQUE_LIMIT_FRAC * S.stall_kgcm * G / 100 / (P.FOREARM.capstan_r / 1000)
    sheath = math.exp(-MU_SHEATH * math.radians(sum(SHEATH_BEND_DEG.values())))
    tau_mcp = T_lim * sheath * f.joints[0].r_tendon / 1000
    tau_pip = T_lim * sheath * math.exp(-MU_GROOVE * math.radians(f.joints[0].hi)) * f.joints[1].r_tendon / 1000
    return tau_mcp, tau_pip


def _cone_tangents(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return [t1, -t1, t2, -t2]


def finger_force_capacity(f, q, direction_local=(0, 0, -1)) -> float:
    """Max fingertip force (N) along the pad normal at configuration q (abd, mcp, pip)."""
    fk = FingerKin(f)
    tau_mcp, tau_pip = _tendon_torque_limits(f)
    p0, n = fk.pad(q)
    J = np.zeros((3, 2))
    for k, i in enumerate((1, 2)):
        dq = np.array(q, float)
        dq[i] += 1e-3
        J[:, k] = (fk.pad(dq)[0] - p0) / math.radians(1e-3) / 1000.0        # m / rad
    # torques needed per newton of force pushing along -n (the pad pressing outward)
    tau_per_N = J.T @ (-n)
    caps = []
    for tn, tl in zip(np.abs(tau_per_N), (tau_mcp, tau_pip)):
        if tn > 1e-9:
            caps.append(tl / tn)
    return float(min(caps)) if caps else float("inf")


def force_checks(parts: Dict[str, dict]) -> List[dict]:
    res = []
    f = P.FINGERS["index"]
    for q in [(0, 30, 40), (0, 45, 60), (0, 10, 20), (0, 60, 90)]:
        F = finger_force_capacity(f, q)
        res.append(item(f"force/index_tip_press_q{q[1]}_{q[2]}", F >= 2 * TAP_FORCE_N, round(F, 2),
                        f">= {2*TAP_FORCE_N} N (2 x design tap force)"))
    # grip squeeze: analysis grip_checks (grip/squeeze_*) checks the commanded torques at the real grip pose
    # mass roll-up
    hand_g = sum(v["mass_g_est"] * v["qty"] for v in parts.values() if v["group"] == "hand")
    hand_g += 2 * P.SCS0009.mass + 15 * 1.0 + 30.0           # abd servos, pins, tendons/sheaths/wires
    arm_g = sum(v["mass_g_est"] * v["qty"] for v in parts.values() if v["group"] == "arm")
    arm_g += 14 * P.STS3215.mass + 60.0                      # servos, screws, sheaths
    phone_g = P.PHONE.mass + parts.get("phone_bumper", {}).get("mass_g_est", 25.0)
    # wrist flexion: tendon loop on a 15 mm pulley (short Bowden: forearm 40 + ring 30 deg of bends)
    tau_rated = P.STS3215.rated_kgcm * G / 100
    T_lim = TORQUE_LIMIT_FRAC * P.STS3215.stall_kgcm * G / 100 / (P.FOREARM.capstan_r / 1000)
    eta_w = math.exp(-MU_SHEATH * math.radians(70.0))
    flex_cap = T_lim * eta_w * P.WRIST.r_pulley / 1000
    # wrist deviation: pushrod.  By virtual work the joint torque = servo torque x d(alpha)/d(dev); take the
    # minimum of that ratio over the range and 90 % linkage efficiency (two ball joints).
    from ..motion.tendon import DevLinkage
    dl = DevLinkage()
    devs = np.linspace(P.WRIST.dev_lo, P.WRIST.dev_hi, 51)
    alphas = np.array([dl.servo_angle(d) for d in devs])
    ratio = np.abs(np.gradient(alphas, devs))
    worst_tr = max(dl.transmission_deg(d) for d in devs)
    dev_cap = tau_rated * float(ratio.min()) * 0.9
    # rod moment arms: servo side h_s = r_horn cos(transmission); joint side h_e = ratio * h_s
    h_s = np.array([P.FOREARM.pushrod_horn_r * math.cos(math.radians(dl.transmission_deg(d))) for d in devs]) / 1000
    h_e = ratio * h_s
    hold = left_hold_wrist_moments(hand_g, phone_g)
    for side, load_g, com in (("right", hand_g, 0.075), ("left", hand_g + phone_g, 0.095)):
        need = load_g / 1000 * G * com * GRIP_DYN
        res.append(item(f"torque/wrist_flex_{side}", flex_cap >= 1.5 * need, round(flex_cap / need, 2),
                        ">= 1.5 (capacity at the tendon torque limit / dynamic gravity load)",
                        f"load {load_g:.0f} g at {com*1000:.0f} mm x{GRIP_DYN}: {need:.2f} N.m; capacity {flex_cap:.2f} N.m"))
        if side == "left":
            # the holding wrist: actual gravity moment about the deviation axis, worst over the hold
            # workspace (shoulder +-15 deg, wrist +-10 deg about the holding pose), x dynamic factor
            need = hold["dev_Nm"] * GRIP_DYN
            how = f"worst pose {hold['dev_pose']}"
        else:
            how = f"load {load_g:.0f} g at {com*1000:.0f} mm (horizontal) x{GRIP_DYN}"
        res.append(item(f"torque/wrist_dev_{side}", dev_cap >= 1.5 * need, round(dev_cap / need, 2),
                        ">= 1.5 (rated servo torque x min virtual-work ratio x 0.9 / dynamic gravity load)",
                        f"{how}; ratio {ratio.min():.2f}..{ratio.max():.2f}; capacity {dev_cap:.2f} N.m; need {need:.2f} N.m"))
    need_l = (hand_g + P.PHONE.mass + 25.0) / 1000 * G * 0.095 * GRIP_DYN
    rod_F = float(np.max(need_l / h_e))
    euler = math.pi ** 2 * 200e9 * (math.pi * 0.002 ** 4 / 64) / (dl.L / 1000) ** 2
    res.append(item("wrist/dev_pushrod_force", rod_F <= min(300.0, euler / 3), round(rod_F, 1),
                    "<= 300 N and <= Euler buckling / 3 (2 mm steel rod, M3 steel ball studs)",
                    f"worst-pose rod force for the dynamic left-wrist load; transmission <= {worst_tr:.0f} deg; "
                    f"rod {dl.L:.1f} mm, Euler {euler:.0f} N"))
    dev_travel = [dl.servo_angle(d) for d in (P.WRIST.dev_lo, P.WRIST.dev_hi)]
    res.append(item("wrist/dev_servo_travel", all(abs(a) <= 90 for a in dev_travel), [round(a, 1) for a in dev_travel],
                    "|horn angle| <= 90 deg over the deviation range"))
    res += shoulder_checks(arm_g, hand_g, tau_rated)
    res += joint_checks(parts, hand_g, phone_g)
    res.append(item("mass/hand", hand_g <= 600, round(hand_g), "<= 600 g (human hand ~400-500 g)", warn=hand_g <= 800))
    return res


INSERT_PULL_N = 300.0       # M3 heat-set insert in PETG, conservative working pull-out / shear load
LUG_BEARING_N = 400.0       # M3 bolt head / nyloc (6 mm washer) bearing on a PETG lug, working load
PETG_ALLOW_MPA = 15.0       # printed PETG, working tensile stress (layer direction)
SPLIT_DYN = 2.0             # dynamic factor (accelerations, a knock)


def joint_checks(parts: Dict[str, dict], hand_g: float, phone_g: float) -> List[dict]:
    """Bolted joints that carry the arm: the forearm tray split, and the slip fits of the shoulder module."""
    from ..cad import arm_parts as A
    FA = P.FOREARM
    res = []
    # --- forearm split: bending from everything in front of it (the hand, for the left arm also the phone,
    # and the front forearm: two servo rows, the wrist fork and the front printed pieces).  Tied at the
    # top by the deck (+ the rear cover's columns in the front tray) and at the bottom by the floor splice,
    # so the lever between the ties carries the moment whichever way it bends.
    wrist_x = A.FRONT_X + 26.0                               # wrist pivot in front of the fork flange
    front_servos = sum(1 for (r, c) in P.CAPSTANS.values() if A.row_x(r) > FA.split_x)
    front_g = front_servos * (P.STS3215.mass + 12.0) + sum(
        parts.get(n, {}).get("mass_g_est", 0.0) for n in ("forearm_tray_front", "forearm_cover_front", "forearm_wrist_fork", "wrist_ring"))
    front_cg = 0.5 * (FA.split_x + A.FRONT_X)
    h = ((A.SERVO_TOP + A.DECK_T / 2) - A.SPLICE_Z) / 1000.0                # tie lever, m
    top_cap = min(PETG_ALLOW_MPA * A.DECK_T * 85.0, 2 * INSERT_PULL_N) + 2 * INSERT_PULL_N   # deck screws + cover columns
    bot_cap = 2 * LUG_BEARING_N
    for side, load_g, com in (("right", hand_g, 0.075), ("left", hand_g + phone_g, 0.095)):
        M = G / 1000 * (load_g * (wrist_x + com * 1000 - FA.split_x) + front_g * (front_cg - FA.split_x)) / 1000 * SPLIT_DYN
        F = M / h
        sf = min(top_cap, bot_cap) / F
        res.append(item(f"joint/{side}_forearm_split", sf >= 3.0, round(sf, 1), ">= 3 (tie capacity / tie force)",
                        f"moment {M:.2f} N.m (x{SPLIT_DYN}) over a {h * 1000:.0f} mm tie lever -> {F:.0f} N; "
                        f"top tie {top_cap:.0f} N (deck + 2 deck screws + 2 rear-cover screws), "
                        f"floor splice {bot_cap:.0f} N (2 x M3 bolt on PETG lugs)"))
    # --- shoulder module slip fits: play at the fingertip (~0.40 m from the yaw axis).  The eyes measure the
    # fingertip against the glass while the arm is still, so a steady offset is corrected; what matters is
    # play that can shift between that look and the press (yaw servo reaction reversing).
    reach = 0.40
    spig_c, spig_L = 19.0 - 18.9, 15.0                         # housing spigot in the column bore (radial, mm)
    tilt = math.degrees(spig_c / spig_L)                       # rocking about the rim until the spigot bears
    bolt_c = 0.03                                              # match-drilled 4.0 hole on a 3.97 M4 shank
    yaw = math.degrees(bolt_c / 18.9)
    res.append(item("joint/shoulder_cross_bolt_yaw_play", yaw * math.pi / 180 * reach * 1000 <= 1.0,
                    {"deg": round(yaw, 3), "mm_at_fingertip": round(yaw * math.pi / 180 * reach * 1000, 2)},
                    "<= 1.0 mm at the fingertip (about half the tap-error p95; match-drilled bolt hole)",
                    "it can shift only while the yaw servo's reaction torque reverses (arm accelerating), i.e. between "
                    "the hover look and the press at most by this much; a 4.4 mm clearance hole would give 0.61 deg / 4.2 mm"))
    res.append(item("joint/shoulder_spigot_tilt", True, {"deg": round(tilt, 2), "mm_at_fingertip": round(tilt * math.pi / 180 * reach * 1000, 1)},
                    "steady: the arm's weight keeps it seated one way",
                    "the weight moment (~3 N.m) is >10x any tap or acceleration moment, so the spigot stays against "
                    "the same side of the bore and the offset is a fixed one the eyes correct", warn=True))
    return res


def left_hold_wrist_moments(hand_g: float, phone_g: float, span_sh: float = 15.0, span_w: float = 10.0) -> dict:
    """Gravity moment of hand + phone about the left wrist deviation and flexion axes over the hold workspace."""
    from ..model import scene as SC
    from ..model.kinematics import HandKin
    sc = SC.build_scene()
    Wp, Hp, Tp = P.PHONE.body
    best = {"dev_Nm": 0.0, "flex_Nm": 0.0, "dev_pose": None}
    for sy in (-span_sh, 0.0, span_sh):
        for sp in (-span_sh, 0.0, span_sh):
            for fo in (-span_w, 0.0, span_w):
                for do in (-span_w, 0.0, span_w):
                    s2 = sc.with_left_pose((sy, sp), (fo, do))
                    F = s2.left_mount_now()
                    fl = s2.left_wrist[0] + fo
                    dv = s2.left_wrist[1] + do
                    palm = F @ HandKin("left").palm_in_forearm(fl, dv)
                    p_hand = (palm @ np.array([45.0, 0.0, 0.0, 1.0]))[:3]      # hand COM ~45 mm into the palm
                    p_phone = (s2.phone_world() @ np.array([0.0, 0.0, -Tp / 2, 1.0]))[:3]
                    o = F[:3, 3]
                    tau = np.zeros(3)
                    for pc, m in ((p_hand, hand_g), (p_phone, phone_g)):
                        tau += np.cross((pc - o) / 1000, np.array([0, 0, -m / 1000 * G]))
                    t_dev = abs(float(tau @ F[:3, 2]))                       # deviation pins along forearm z
                    flex_axis = (F @ HandKin("left").palm_in_forearm(fl, dv))[:3, 1]
                    t_flex = abs(float(tau @ flex_axis))
                    if t_dev > best["dev_Nm"]:
                        best.update(dev_Nm=t_dev, dev_pose=[sy, sp, fo, do])
                    best["flex_Nm"] = max(best["flex_Nm"], t_flex)
    return best


def spring_torque(phi_deg: float) -> tuple:
    """Gravity-compensation spring torque (N.m, + lifts the hand) and spring length at pitch phi."""
    S = P.SHOULDER
    A = np.array(S.spring_A, float)
    c, s_ = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    bx, bz = S.spring_B
    B = np.array([c * bx - s_ * bz, s_ * bx + c * bz])
    v = A - B
    L = float(np.linalg.norm(v))
    F = S.spring_Fi + S.spring_k * max(L - S.spring_L0, 0.0)
    Fv = F * v / L
    return (B[0] * Fv[1] - B[1] * Fv[0]) / 1000.0, L, F


def shoulder_checks(arm_g: float, hand_g: float, tau_rated: float) -> List[dict]:
    S = P.SHOULDER
    stall = S.servo.stall_kgcm * G / 100
    lim = S.max_torque_frac * stall
    res = [item("gear/shoulder_pinion_bending", S.pinion_stress_mpa(lim) <= S.gear_allow_mpa + 1e-6,
                {"servo_torque_limit": f"{S.max_torque_frac:.0%} of stall = {lim:.2f} N.m",
                 "stress_at_limit_mpa": round(S.pinion_stress_mpa(lim), 1),
                 "stress_at_stall_without_limit_mpa": round(S.pinion_stress_mpa(stall), 1)},
                f"Lewis bending <= {S.gear_allow_mpa} MPa (printed PA12-CF), 12T m{S.gear_module} x {S.pinion_face} mm",
                "the limit is written to each shoulder servo's EEPROM by motion/feetech.Bus.configure_shoulder")]
    res += _shoulder_checks("right", arm_g, hand_g, tau_rated)
    # the holding arm also carries the phone in its bumper (and up to 15 g of charging-cable pull)
    res += _shoulder_checks("left", arm_g, hand_g + P.PHONE.mass + 25.0 + 15.0, tau_rated)
    return res


def _shoulder_checks(side: str, arm_g: float, hand_g: float, tau_rated: float) -> List[dict]:
    """Shoulder pitch: the arm is cantilevered from the pitch axis 225 mm behind the wrist.

    COM in the pitch frame: forearm ~135 mm behind the wrist, hand ~70 mm ahead of it, both a height
    h above the axis (saddle 36 + wedge + forearm half-depth ~32, the half-depth tilted by the wedge
    roll).  phi = mounting pitch + joint pitch.
    """
    from ..model import scene as SC
    S = P.SHOULDER
    W_arm, W_hand = arm_g / 1000 * G, hand_g / 1000 * G
    if side == "right":
        base, roll = SC.RIGHT_STAND[4], SC.RIGHT_ROLL
    else:
        cfg = SC.build_scene().left_cfg
        base, roll = cfg[4], cfg[5]
    d_arm, d_hand = 0.225 - 0.135, 0.225 + 0.070
    h = (SC.SADDLE_TOP + SC.wedge_mid(roll) + (-P.FOREARM.floor_z if side == "right" else SC.LEFT_FACE_Z) * math.cos(math.radians(roll))) / 1000
    rng = SC.SHOULDER_PITCH if side == "right" else SC.LEFT_SHOULDER_PITCH
    phis = np.linspace(base + rng[0], base + rng[1], 71)
    tau_rated = S.servo.rated_kgcm * G / 100
    tg, ts, Ls, Fs = [], [], [], []
    for ph in phis:
        c, s_ = math.cos(math.radians(ph)), math.sin(math.radians(ph))
        tg.append(W_arm * (d_arm * c - h * s_) + W_hand * (d_hand * c - h * s_))
        t, L, F = spring_torque(ph)
        ts.append(t); Ls.append(L); Fs.append(F)
    tg, ts = np.array(tg), np.array(ts)
    resid = tg - ts
    stall = S.servo.stall_kgcm * G / 100
    tau_drive = min(tau_rated, S.max_torque_frac * stall)        # the pinion-limited servo torque
    cap = tau_drive * S.ratio * S.gear_eff
    worst = float(np.max(np.abs(resid)))
    res = [item(f"torque/{side}_shoulder_pitch_gravity_no_spring", True, round(float(tg.max()), 3), "info",
                f"peak gravity torque over pitch {phis[0]:.0f}..{phis[-1]:.0f} deg; capacity {cap:.2f} N.m"),
           item(f"torque/{side}_shoulder_pitch_with_spring", cap >= 1.5 * worst, round(cap / worst, 2),
                ">= 1.5 (servo torque, capped for the pinion, x gear / worst residual torque)",
                f"residual {resid.min():.2f}..{resid.max():.2f} N.m (same sign = no backlash crossing)"),
           item(f"spring/{side}_extension", max(Ls) - S.spring_L0 <= S.spring_max_ext, round(max(Ls) - S.spring_L0, 1),
                f"<= {S.spring_max_ext} mm"),
           item(f"spring/{side}_max_force", max(Fs) <= S.spring_max_F, round(max(Fs), 1), f"<= {S.spring_max_F} N"),
           item(f"spring/{side}_no_sign_change", bool(np.all(resid > 0) or np.all(resid < 0)),
                [round(float(resid.min()), 3), round(float(resid.max()), 3)], "residual keeps one sign", warn=True)]
    return res


# =============================================================================== 5. precision & speed
def precision_checks() -> List[dict]:
    res = []
    f = P.FINGERS["index"]
    fk = FingerKin(f)
    q = np.array([0.0, 30.0, 40.0])
    p0 = fk.pad(q)[0]
    rc = P.FOREARM.capstan_r
    # backlash -> joint play -> fingertip play (open loop)
    play = 0.0
    for i, j in ((1, f.joints[0]), (2, f.joints[1])):
        dth = math.degrees(rc * math.radians(SERVO_BACKLASH_DEG) / j.r_tendon)
        dq = q.copy()
        dq[i] += dth
        play += float(np.linalg.norm(fk.pad(dq)[0] - p0))
    res.append(item("precision/open_loop_tip_play", play <= 4.0, round(play, 2), "<= 4 mm open loop",
                    "closed by visual servoing (fingertip fiducial + magnetic-skin touch)"))
    # resolution
    step = 360.0 / P.STS3215.steps_per_rev
    res_mm = 0.0
    for i, j in ((1, f.joints[0]), (2, f.joints[1])):
        dth = math.degrees(rc * math.radians(step) / j.r_tendon)
        dq = q.copy()
        dq[i] += dth
        res_mm = max(res_mm, float(np.linalg.norm(fk.pad(dq)[0] - p0)))
    res.append(item("precision/tip_resolution", res_mm <= 0.5, round(res_mm, 3), "<= 0.5 mm per servo step"))
    # tap: lift 6 mm and press: MCP excursion
    dth = 6.0 / (np.linalg.norm(p0 - fk.frames(q)[1][:3, 3]) ) * 180 / math.pi
    cap = math.degrees(math.radians(dth) * f.joints[0].r_tendon / rc)
    t_tap = 2 * (cap / SERVO_SPEED_DPS) * 1.8 + 0.06          # accel factor 1.8, 60 ms dwell
    res.append(item("speed/press_release_stroke", t_tap <= 0.25, round(t_tap, 3),
                    "<= 0.25 s (a human finger's press-and-lift 0.15-0.3 s)",
                    "servo capability only: the 6 mm down-and-up stroke of the finger; a whole tap in the e2e "
                    "simulation (aim, looks, guarded press, dwell, lift) takes longer - see out/e2e_seeds.json "
                    "contact_s and the per-task sim times"))
    # vision
    E = P.EYES
    width = 2 * E.view_dist * math.tan(math.radians(E.hfov_deg / 2))
    mmpx = width / E.sensor_px[0]
    fpx = E.sensor_px[0] / 2 / math.tan(math.radians(E.hfov_deg / 2))
    dz = E.view_dist ** 2 * 0.25 / (fpx * E.ipd)
    res.append(item("vision/screen_sampling", mmpx <= 0.12, round(mmpx, 4), "<= 0.12 mm/px (11 pt text >= 12 px tall)",
                    f"{P.PHONE.screen[0]/mmpx:.0f} px across the screen width"))
    res.append(item("vision/stereo_depth_res", dz <= 0.3, round(dz, 3), "<= 0.3 mm at 300 mm (0.25 px disparity)"))
    return res


# =============================================================================== 6. workcell contacts
GRIP_TOUCH_TOL = 0.15     # a hand surface within this of the phone/bumper (or pressed into it) is in contact, mm


def grip_contacts_from_meshes():
    """Where the left hand really touches the phone in the assembled workcell (cad.build.workcell): per digit /
    palm / thenar, the mean point of the surface samples within GRIP_TOUCH_TOL of the phone + bumper (or inside
    it) and the mean force direction on the phone (minus the phone surface's outward normal there), both in the
    phone frame.  The statics use only these contacts, so a support that is drawn but not touching counts for
    nothing."""
    import manifold3d as mf
    from ..cad import build as B
    from ..model import scene as SC

    def man(m):
        return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                   tri_verts=np.asarray(m.faces, np.uint32)))
    sc = SC.build_scene()
    Pinv = np.linalg.inv(sc.phone_world())
    items = B.workcell()
    phone = [it for it in items if it.name in ("phone", "phone_bumper")]
    u = (man(phone[0].mesh) + man(phone[1].mesh)).to_mesh()
    U = trimesh.Trimesh(np.asarray(u.vert_properties)[:, :3], np.asarray(u.tri_verts))
    pq = trimesh.proximity.ProximityQuery(U)
    lo, hi = U.bounds
    groups: Dict[str, list] = {}
    for it in items:
        if it.group != "hand" or it.side != "left":      # the holding hand only (part names are shared)
            continue
        m = it.mesh
        pts = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 4000, seed=0)[0]])
        pts = pts[np.all((pts > lo - 1.0) & (pts < hi + 1.0), axis=1)]
        if not len(pts):
            continue
        sd = np.concatenate([pq.signed_distance(c) for c in np.array_split(pts, max(1, len(pts) // 500))])
        t = sd >= -GRIP_TOUCH_TOL
        if not t.any():
            continue
        cp, _, tri = pq.on_surface(pts[t])
        nrm = U.face_normals[tri]
        name = it.name
        key = ("thenar" if name == "thenar_cover" else "palm" if name.startswith(("palm", "wrist", "sheath"))
               else name.split("_")[0])
        g = groups.setdefault(key, [[], [], [], -np.inf])
        g[0].append(pts[t]); g[1].append(nrm); g[2].append(name); g[3] = max(g[3], float(sd.max()))
    out = []
    for key, (P_, N_, names, depth) in groups.items():
        p = np.vstack(P_).mean(0)
        n = -np.vstack(N_).mean(0)
        n /= np.linalg.norm(n)
        out.append({"part": key, "p": apply(Pinv, p), "n": Pinv[:3, :3] @ n, "pieces": sorted(set(names)),
                    "depth_mm": round(depth, 2)})     # signed: > 0 pressed in, < 0 a gap (within the tolerance)
    return out


def grip_checks() -> List[dict]:
    """Left-hand holding grip: contact geometry vs the bumpered phone, and friction-cone statics (LP)."""
    from scipy.optimize import linprog
    from ..model import scene as SC
    res = []
    sc = SC.build_scene()
    grip = SC.solve_grip(sc)
    bearing = {k: r for k, r in grip.items() if getattr(r, "bearing", True)}
    for k, r in bearing.items():
        res.append(item(f"grip/{k}_contact_error", r.pos_err <= 1.0, round(float(r.pos_err), 2), "<= 1.0 mm"))
    for k in grip:
        if k not in bearing:
            res.append(item(f"grip/{k}_rests_without_load", True, {"q": list(SC.GRIP_REST[k])},
                            "hangs ~2 mm behind the phone's back, not touching it (model/scene.GRIP_REST); clear of the phone: workcell/*",
                            "carries no load in the statics below"))
    # contacts in the phone frame, as measured on the assembled meshes: the gripping fingers (actuated: driven
    # with the commanded squeeze torques, motion/grip) first, then the passive supports (palm / phalanges under the back,
    # the thenar on the far edge, resting digits)
    found = grip_contacts_from_meshes()
    act = [c for c in found if c["part"] in bearing]
    pas = [c for c in found if c["part"] not in bearing]
    res.append(item("grip/contacts_found", len(act) == len(bearing) and len(pas) >= 1,
                    {c["part"]: {"n": np.round(c["n"], 2).tolist(), "depth_mm": c["depth_mm"]} for c in act + pas},
                    "every gripping finger and at least one passive support touch the phone in the workcell meshes",
                    f"within {GRIP_TOUCH_TOL} mm; force direction = into the phone (phone frame)"))
    from ..motion import grip as GR
    M = _grip_model(sc, grip, act, pas)
    with open(GR.MODEL_PATH, "w") as f:                 # the runtime controller solves from this model
        json.dump(_jsonable(M), f, indent=1)
    M = GR.load_model()
    note = (f"mu={GR.MU} (assumed); phone + bumper weight x{GR.DYN}, gravity tilted up to +-{GR.TILT_DEG:.0f} deg; "
            f"the other hand's loads x{GR.EXT_FACTOR}; a stop at full flexion takes surplus flexion torque")
    for lv, loads, what in (("hold", GR.gravity_loads(M), "the phone's weight alone (continuous)"),
                            ("engaged", GR.cable_loads(M), f"plus a {GR.UNPLUG_N:.0f} N unplug pull / "
                                                           f"{GR.PLUG_N:.0f} N plug push at the port")):
        r = GR.solve(M, loads, lv)
        ok = bool(r["ok"] and r["use_ok"])
        res.append(item(f"grip/squeeze_{lv}", ok,
                        {"use": round(r["use"], 3), "tau_Nm": None if r["tau"] is None else
                         {k: [round(float(r["tau"][2 * i]), 3), round(float(r["tau"][2 * i + 1]), 3)]
                          for i, k in enumerate(M["fingers"])}},
                        f"commanded joint torques hold {what}; use <= {GR.USE_LIMIT[lv]:.3f} of the tendon torque "
                        "limit", note))
        if ok:
            res.append(item(f"grip/{lv}_index_abduction", r["abd_max"] <= M["abd_cap"]["hold" if lv == "hold" else "brace"],
                            round(r["abd_max"], 3),
                            f"<= {M['abd_cap']['hold' if lv == 'hold' else 'brace']:.3f} N.m at the index abduction joint",
                            "SCS0009 holding position through the 8 -> 12 mm lever: " +
                            ("continuous rating" if lv == "hold" else "stall / 1.5")))
            fn = {c["part"]: round(float(r["fmax"][i]), 2) for i, c in enumerate(act + pas)}
            res.append(item(f"grip/{lv}_contact_forces", True, fn,
                            "largest force per contact over the load cases, N (least-force distribution)"))
    # every touch the other hand makes: taps on the 7 x 14 grid, 20 mm swipes from each point in each direction
    # that stays on the screen, the home swipe - each solved as the controller does before the touch
    sw, sh = P.PHONE.screen
    ue, ve = sw / 2 - 3.0, sh / 2 - 3.0
    worst = {"use": 0.0}
    abd_max, fmax, n_touch, bad = 0.0, np.zeros(len(act + pas)), 0, []
    for u in np.linspace(-ue, ue, 7):
        for v in np.linspace(-ve, ve, 14):
            acts = [("tap", float(u), float(v))]
            for du, dv in ((20, 0), (-20, 0), (0, 20), (0, -20)):
                if abs(u + du) <= ue + 1e-6 and abs(v + dv) <= ve + 1e-6:
                    acts.append(("swipe", float(u), float(v), float(u + du), float(v + dv)))
            for a in acts:
                if a[0] == "swipe":
                    d = np.array([a[3] - a[1], a[4] - a[2]]); d = GR.DRAG_N * d / np.linalg.norm(d)
                    loads = GR.touch_loads(M, [(a[1], a[2]), (a[3], a[4])], (float(d[0]), float(d[1])))
                else:
                    loads = GR.touch_loads(M, [(a[1], a[2])])
                r = GR.solve(M, loads, "brace")
                n_touch += 1
                if not (r["ok"] and r["use_ok"]):
                    bad.append([round(x, 1) if isinstance(x, float) else x for x in a])
                    continue
                if r["use"] > worst["use"]:
                    worst = {"use": round(r["use"], 3), "touch": [round(x, 1) if isinstance(x, float) else x for x in a],
                             "tau_Nm": {k: [round(float(r["tau"][2 * i]), 3), round(float(r["tau"][2 * i + 1]), 3)]
                                        for i, k in enumerate(M["fingers"])}}
                    worst_loads = loads
                abd_max = max(abd_max, r["abd_max"])
                fmax = np.maximum(fmax, r["fmax"])
    res.append(item("grip/squeeze_brace_every_touch", not bad, {"touches": n_touch, "worst": worst, "failed": bad[:10]},
                    f"for every tap / swipe the brace torques solved before the touch hold it (and the phone's weight) "
                    f"with the press {GR.TAP_N} N and drag {GR.DRAG_N} N x{GR.EXT_FACTOR} anywhere within "
                    f"{GR.AIM_MM:.0f} mm of the aim point; use <= 1.0 of the tendon torque limit", note))
    res.append(item("grip/brace_index_abduction", abd_max <= M["abd_cap"]["brace"] + 1e-6, round(abd_max, 3),
                    f"<= {M['abd_cap']['brace']:.3f} N.m (SCS0009 stall / 1.5 at the index abduction joint)",
                    "a constraint of the brace solution: at the limit only for touches in the top-right corner"))
    fn = {c["part"]: round(float(fmax[i]), 2) for i, c in enumerate(act + pas)}
    res.append(item("grip/brace_contact_forces", True, fn, "largest force per contact over all touches, N"))
    if "thumb" in fn:
        res.append(item("grip/cmc_yoke_thrust", fn["thumb"] <= 20.0, fn["thumb"],
                        "<= 20 N: the thumb's CMC yoke (rigid PA12-CF) bears on the near bumper wall (nominal 0.09 mm "
                        "gap: the TPU bumper settles onto it under the squeeze); a few MPa of bearing stress on the "
                        "yoke face and pin even on 10 mm^2 (PA12-CF ~50 MPa)",
                        "the yoke sits proximal of the CMC flexion axis, so its load turns only the CMC abduction "
                        "axis: bounded in every load case by the thumb's abduction loop / the end stop it rests on"))
    comp = {k: round(fn[k] / PAD_STIFF_N_MM, 2) for k in M["fingers"]}
    res.append(item("grip/pad_compression_at_brace", True, comp,
                    f"mm at the largest brace force (force / {PAD_STIFF_N_MM} N/mm); beyond the {PAD_T} mm pad the "
                    "distal shell bears on the TPU bumper", "the index and ring distal shells already rest on the "
                    "bumper in the grip pose; the middle finger's 0.13 mm gap closes under the squeeze"))
    tens = {}
    for lv in ("hold", "engaged"):
        tau = GR.solve(M, GR.gravity_loads(M) if lv == "hold" else GR.cable_loads(M), lv)["tau"]
        if tau is not None:
            tens[lv] = {k: round(v, 1) for k, v in GR.loop_tensions(M, tau).items()}
    if worst.get("tau_Nm"):
        tw = np.array([x for k in M["fingers"] for x in worst["tau_Nm"][k]])
        tens["brace_worst"] = {k: round(v, 1) for k, v in GR.loop_tensions(M, tw).items()}
    S = P.STS3215
    frac = {lv: {k: round(abs(t) * P.FOREARM.capstan_r / 1000 / (S.stall_kgcm * G / 100), 3) for k, t in d.items()}
            for lv, d in tens.items()}
    res.append(item("grip/squeeze_servo_settings",
                    all(v <= TORQUE_LIMIT_FRAC + 1e-6 for d in frac.values() for v in d.values()),
                    {"tension_N": tens, "torque_limit_frac_of_stall": frac},
                    f"running torque limit <= the EEPROM cap {TORQUE_LIMIT_FRAC} of stall",
                    f"each loop servo is driven {GR.OVERTRAVEL_DEG:.0f} deg of capstan past the contact with this "
                    "running torque limit (motion/grip.servo_commands): it sits in the limit and presses with it"))
    mu_min = None
    if worst.get("tau_Nm"):
        for mu in np.arange(0.25, 0.601, 0.05):
            r = GR.solve(M, worst_loads, "brace", mu=float(mu))
            if r["ok"] and r["use_ok"]:
                mu_min = round(float(mu), 2)
                break
    res.append(item("grip/min_friction_for_grip", mu_min is not None and mu_min <= 0.5, mu_min,
                    "<= 0.5 (lowest friction coefficient at which the worst touch can still be held within the "
                    "torque limit; silicone or PA12 on the TPU bumper, usually 0.5-1.0 - not measured here)",
                    f"worst touch: {worst.get('touch')}; with the loads x{GR.EXT_FACTOR} - measure the pad / shell "
                    "friction on the real bumper before relying on the top-right corner", warn=mu_min is not None))
    return res


PAD_STIFF_N_MM = 1.6               # fingertip pad, normal (model/tactile.py)


def _jsonable(M: dict) -> dict:
    out = {}
    for k, v in M.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif k == "J":
            out[k] = [np.asarray(J).tolist() for J in v]
        elif k == "contacts":
            out[k] = [[np.asarray(p).tolist(), np.asarray(n).tolist()] for p, n in v]
        else:
            out[k] = v
    return out


def _grip_model(sc, grip, act, pas) -> dict:
    """Contacts (phone frame), each gripping finger's contact Jacobian over (abd, MCP, PIP) through the pad-
    contact model at the solved pose (m/rad), the joint stops it rests on, its tendon torque limits, the index
    abduction capacity, and the thumb CMC-abduction moment row of the yoke contact (N*m per N)."""
    from ..model import scene as SC
    from ..model.kinematics import ThumbKin
    from ..motion.tendon import ABD_LINK_RATIO
    Ph = sc.phone_world()
    Pinv = np.linalg.inv(Ph)
    hk = sc.left()
    pose = HandPose(wrist=sc.left_wrist, **{k: tuple(r.q) for k, r in grip.items()})
    fingers = [c["part"] for c in act]
    Js, stops = [], []
    for c in act:
        k = c["part"]
        f = P.FINGERS[k]
        q0 = np.asarray(grip[k].q, float)
        tow = Ph[:3, :3] @ c["n"]

        def pt(q, k=k, tow=tow):
            return apply(Pinv, hk.pad_world(pose, k, q, toward=tow)[0]) / 1000.0
        p0 = pt(q0)
        J = np.zeros((3, 3))
        for ji in range(3):
            dq = q0.copy(); dq[ji] += 0.05
            J[:, ji] = (pt(dq) - p0) / math.radians(0.05)
        Js.append(J)
        st = []
        for jj, jn in enumerate(f.joints[:2]):
            qv = q0[1 + jj]
            st.append("hi" if abs(qv - jn.hi) < 0.5 else ("lo" if abs(qv - jn.lo) < 0.5 else ""))
        stops.append(st)
    S9 = P.SCS0009
    names = [c["part"] for c in act + pas]
    yoke_row, thumb_cap = None, None
    if "thumb" in names:
        ct = (act + pas)[names.index("thumb")]
        Pw = hk.palm_world(HandPose(wrist=sc.left_wrist, thumb=SC.LEFT_THUMB_REST))
        B = ThumbKin(P.THUMB).base()
        o = apply(Pw, hk._mp(B[:3, 3].astype(float)))
        d = Pw[:3, :3] @ hk._mp(B[:3, 2].astype(float))
        d /= np.linalg.norm(d)
        if hk.side != "right":
            d = -d                                    # mirroring flips the sense of rotation
        r = (apply(Ph, ct["p"]) - o) / 1000.0
        # force on the hand = -(R F); (r x f) . d = f . (d x r), so the moment = -F . R^T (d x r)
        yoke_row = -(Ph[:3, :3].T @ np.cross(d, r))
        on_lo = abs(SC.LEFT_THUMB_REST[0] - P.THUMB.cmc_abd[0]) < 0.5   # a negative moment: onto the lower stop
        S = P.STS3215
        T_lim = TORQUE_LIMIT_FRAC * S.stall_kgcm * G / 100 / (P.FOREARM.capstan_r / 1000)
        sheath = math.exp(-MU_SHEATH * math.radians(sum(SHEATH_BEND_DEG.values())))
        thumb_cap = [T_lim * sheath * P.THUMB.abd_r_pulley / 1000 / 1.5, bool(on_lo)]
    _, Hp, Tp = P.PHONE.body
    return {"contacts": [(c["p"], c["n"]) for c in act + pas], "parts": names, "nf": len(act), "fingers": fingers,
            "J": Js, "stops": stops, "lims": [list(_tendon_torque_limits(P.FINGERS[k])) for k in fingers],
            "abd_idx": fingers.index("index") if "index" in fingers else None,
            "abd_cap": {"hold": S9.rated_kgcm * G / 100 * ABD_LINK_RATIO,
                        "brace": S9.stall_kgcm * G / 100 * ABD_LINK_RATIO / 1.5},
            "yoke": names.index("thumb") if "thumb" in names else None, "yoke_row": yoke_row,
            "thumb_cap": thumb_cap, "g": Pinv[:3, :3] @ np.array([0, 0, -1.0]),
            "m": (P.PHONE.mass + 25.0) / 1000, "com": np.array([0.0, 0.0, -Tp / 2]) / 1000,
            "Hp": float(Hp), "Tp": float(Tp)}


def workcell_contact_checks() -> List[dict]:
    """Hand/phone penetration depth in the rendered workcell: signed distance of each hand part's surface
    (vertices + 3000 surface samples) into the phone + bumper.  Depth, not overlap volume, is what matters: a
    pad lying flat along the edge overlaps a large area at a small, harmless compression."""
    import manifold3d as mf
    from ..cad import build as B

    def man(m):
        return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                   tri_verts=np.asarray(m.faces, np.uint32)))
    items = B.workcell()
    phone = [it for it in items if it.name in ("phone", "phone_bumper")]
    pm = man(phone[0].mesh) + man(phone[1].mesh)
    u = pm.to_mesh()
    U = trimesh.Trimesh(np.asarray(u.vert_properties)[:, :3], np.asarray(u.tri_verts))
    B_ = phone[0].mesh
    worst_body, worst_pad, worst_rigid_bumper = ("", 0.0), ("", 0.0), ("", 0.0)
    for it in items:
        if it.group != "hand":
            continue
        try:
            inter = man(it.mesh) ^ pm
        except Exception:
            continue
        if inter.volume() <= 1e-3:
            continue
        # depth: signed distance (> 0 inside) of the part's surface points that lie in the overlap region
        m = it.mesh
        lo, hi = np.asarray(inter.bounding_box()[:3]), np.asarray(inter.bounding_box()[3:])
        pts = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 3000, seed=0)[0]])
        pts = pts[np.all((pts > lo - 0.5) & (pts < hi + 0.5), axis=1)]
        if not len(pts):
            continue
        chunks = np.array_split(pts, max(1, len(pts) // 500))
        d = max(float(np.max(trimesh.proximity.signed_distance(U, c))) for c in chunks)
        if it.name.endswith("_pad"):
            if d > worst_pad[1]:
                worst_pad = (it.name, d)
            continue
        db = max(float(np.max(trimesh.proximity.signed_distance(B_, c))) for c in chunks)
        if db > worst_body[1]:
            worst_body = (it.name, db)
        if d > worst_rigid_bumper[1]:
            worst_rigid_bumper = (it.name, d)
    res = [item("workcell/hand_body_into_phone", worst_body[1] <= 0.2, round(worst_body[1], 2),
                "<= 0.2 mm penetration depth into the phone itself (rigid parts never inside it; mesh tolerance)",
                worst_body[0]),
           item("workcell/rigid_into_bumper", worst_rigid_bumper[1] <= 0.5, round(worst_rigid_bumper[1], 2),
                "<= 0.5 mm: a rigid part may press the 1.2 mm TPU bumper wall (it is what the bumper is for)",
                worst_rigid_bumper[0]),
           item("workcell/pad_compression_depth", worst_pad[1] <= 1.0, round(worst_pad[1], 2),
                f"<= 1.0 mm (cast silicone pad, {PAD_T:g} mm thick: a light grip compresses it 0.3-1 mm)", worst_pad[0])]
    return res


# =============================================================================== report
def _timed(job: tuple):
    """One independent block of the checks, by module and function name (runs in its own process)."""
    import importlib
    t0 = time.time()
    f = getattr(importlib.import_module(f"phonehand.analysis.{job[0]}"), job[1])
    r = f(load_parts()) if job[1] in ("printability", "force_checks") else f(*job[2:])
    print(f"  {'.'.join(map(str, job))}: {time.time() - t0:.0f} s", flush=True)
    return r


def run_all(skip_reach: bool = False) -> dict:
    from . import reach
    bands = [("reach", "coverage_band", d, k) for d in reversed(reach.DIGITS) for k in range(reach.CHUNKS)]
    jobs = [("checks", "printability")] + ([] if skip_reach else bands)
    jobs += [("life_checks", "hold_checks"), ("life_checks", "charging_checks"), ("checks", "workcell_contact_checks"),
             ("checks", "force_checks"), ("checks", "grip_checks"), ("checks", "rom_fidelity"),
             ("checks", "tendon_checks"), ("checks", "precision_checks"), ("interference", "run"), ("forearm_fit", "run")]
    with mp.get_context("spawn").Pool(4) as pool:                # independent of each other
        got = dict(zip(jobs, pool.map(_timed, jobs, chunksize=1)))
    groups = {
        "printability": got["checks", "printability"],
        "rom": got["checks", "rom_fidelity"],
        "tendon": got["checks", "tendon_checks"],
        "force": got["checks", "force_checks"],
        "precision": got["checks", "precision_checks"],
        "grip": got["checks", "grip_checks"],
        "workcell": got["checks", "workcell_contact_checks"],
    }
    groups["hold"] = got["life_checks", "hold_checks"]
    groups["charging"] = got["life_checks", "charging_checks"]
    it = got["interference", "run"]
    inter = []
    for d in it["digits"]:
        inter.append(item(f"interference/{d['digit']}_self_and_palm", not d["collisions"], len(d["collisions"]), 0,
                          json.dumps(d["collisions"][:6])))
    inter.append(item("interference/neighbour_fingers", not it["neighbours"]["collisions"],
                      len(it["neighbours"]["collisions"]), 0, json.dumps(it["neighbours"]["collisions"][:6])))
    inter.append(item("interference/wrist_rom", not it["wrist"]["collisions"], len(it["wrist"]["collisions"]), 0,
                      json.dumps(it["wrist"]["collisions"][:6])))
    tv = it["thumb_vs_fingers"]
    # thumb-across-palm poses that meet the straight index are a coupled-workspace limit (a human thumb is
    # stopped by the index the same way); the run-time capsule guard must reject every one of them
    inter.append(item("interference/thumb_vs_straight_fingers_guarded", not tv["guard_missed"],
                      {"mesh_collisions": len(tv["collisions"]), "missed_by_guard": len(tv["guard_missed"]),
                       "guard_rejected_poses": f'{tv["guard_rejected_poses"]}/{tv["poses"]}'},
                      "every mesh-colliding thumb pose is rejected by motion/collision.py (missed = 0)",
                      json.dumps(tv["guard_missed"][:4])))
    ff = got["forearm_fit", "run"]
    inter.append(item("interference/forearm_bay_fit", ff["n_collisions"] == 0,
                      {"collisions": ff["n_collisions"], **ff["clearances"]},
                      "14 servos (real shape, plugs, wires, way in), horns, capstan and pushrod-horn swept envelopes, pushrod over the deviation "
                      "stroke, fork screws and the roll wedge vs trays, covers, deck and fork: 0 overlaps > 0.5 mm^3",
                      json.dumps(ff["collisions"][:6])))
    sf_path = os.path.join(OUT, "shoulder_fit.json")
    if os.path.exists(sf_path):
        from ..model import scene as SC
        from .shoulder_fit import MESH_TOL
        sf = json.load(open(sf_path))
        for side, rng in (("right", SC.SHOULDER_PITCH), ("left", SC.LEFT_SHOULDER_PITCH)):
            d = sf[side]
            lo, hi = d["free_interval"]
            ok = (lo is not None and lo <= rng[0] + 1e-6 and rng[1] <= hi + 1e-6 and not d["static_overlaps"]
                  and d["max_yaw_mesh"] <= MESH_TOL and d["max_pitch_mesh_in_range"] <= MESH_TOL)
            inter.append(item(f"interference/{side}_shoulder_sweep", ok,
                              {"free_pitch_deg": [lo, hi], "joint_range_deg": list(rng),
                               "yaw_gear_overlap_mm3": d["max_yaw_mesh"], "pitch_gear_overlap_mm3": d["max_pitch_mesh_in_range"]},
                              "joint range inside the collision-free pitch interval (yaw -45/0/+45, 2.5 deg steps); "
                              f"gears in mesh overlap <= {MESH_TOL:g} mm^3 (tessellated flanks) at the best phase",
                              json.dumps(d["static_overlaps"][:4])))
    else:
        inter.append(item("interference/shoulder_sweep", False, "missing", "run python -m phonehand.analysis.shoulder_fit"))
    groups["interference"] = inter
    if not skip_reach:
        cm = reach.merge_bands([got[b] for b in bands])
        ri = cm["right_index"]
        miss = [(round(u, 1), round(v, 1)) for i, v in enumerate(ri["v"]) for j, u in enumerate(ri["u"]) if not ri["grid"][i][j]]
        sw, sh = P.PHONE.screen
        # every miss must lie in the top-left corner patch (within 8 mm of both edges): the far corner from the
        # right hand, which a person also reaches by re-gripping, and which this workcell does not reach
        in_corner = all(u < -sw / 2 + 8.0 and v > sh / 2 - 8.0 for u, v in miss)
        groups["reach"] = [
            item("reach/right_index_coverage", ri["coverage"] >= 0.98 and in_corner,
                 {"coverage": round(ri["coverage"], 3), "without_holding_wrist_assist": round(ri["direct_coverage"], 3),
                  "unreachable_cells_mm": miss},
                 ">= 0.98 of a 7 x 14 grid (3 mm margin); misses only in the top-left 8 x 8 mm corner",
                 "holding-wrist assist within |flex| <= 15, |dev| <= 10 deg, as the run-time presentation does"),
            item("reach/union_coverage", cm["union_coverage"] >= 0.98, round(cm["union_coverage"], 3), ">= 0.98"),
            item("reach/left_thumb_coverage", cm["left_thumb"]["coverage"] >= 0.2, round(cm["left_thumb"]["coverage"], 3),
                 ">= 0.20 (one-handed thumb zone of a 6.1 in phone)", warn=True),
        ]
    summary = {k: {s: sum(1 for x in v if x["status"] == s) for s in ("PASS", "WARN", "FAIL")} for k, v in groups.items()}
    return {"summary": summary, "groups": groups}


def write_report(r: dict):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "analysis.json"), "w") as f:
        json.dump(r, f, indent=1, default=str)
    lines = ["# PhoneHand engineering analysis", "",
             "Generated by `python -m phonehand.analysis.checks` from the built parts in `out/`.", "",
             "| group | PASS | WARN | FAIL |", "|---|---|---|---|"]
    for k, v in r["summary"].items():
        lines.append(f"| {k} | {v['PASS']} | {v['WARN']} | {v['FAIL']} |")
    for k, v in r["groups"].items():
        lines += ["", f"## {k}", "", "| check | status | value | limit |", "|---|---|---|---|"]
        for x in v:
            val = json.dumps(x["value"], ensure_ascii=False) if not isinstance(x["value"], (int, float, str)) else x["value"]
            lines.append(f"| {x['name']} | {x['status']} | {val} | {x['limit']} |")
            if x["detail"] and x["status"] != "PASS":
                lines.append(f"| | | {x['detail'][:300]} | |")
    with open(os.path.join(OUT, "ANALYSIS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Engineering checks -> out/analysis.json, out/ANALYSIS.md")
    ap.add_argument("--no-reach", action="store_true", help="skip the (slow) screen reach sweep")
    a = ap.parse_args()
    r = run_all(skip_reach=a.no_reach)
    write_report(r)
    for k, v in r["groups"].items():
        for x in v:
            if x["status"] != "PASS":
                print(f"{x['status']:4s} {x['name']}: {x['value']}  (limit {x['limit']})  {x['detail'][:200]}")
    print(json.dumps(r["summary"], indent=1))
