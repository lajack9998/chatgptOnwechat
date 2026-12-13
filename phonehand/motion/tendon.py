"""Joint space <-> servo space for one PhoneHand arm.

Joint vector (degrees), per arm:
    wrist_flex, wrist_dev,
    thumb_cmc_abd, thumb_cmc_flex, thumb_mcp, thumb_ip,
    index_abd, index_mcp, index_pip, middle_mcp, middle_pip, ring_mcp, ring_pip, little_abd, little_mcp, little_pip
    (+ shoulder_yaw, shoulder_pitch on the operating arm)
DIP joints are driven passively by the coupling cables (theta_dip = ratio * theta_pip).

Tendon loops (closed, antagonistic, one capstan of radius r_c each):
    capstan angle = (r_joint * theta_joint + sum(r_pass * theta_passed_joint)) / r_c
A loop that passes a joint on a groove of radius r_pass has its flexor and extensor change length by
+/- r_pass * theta: the loop length is conserved but the driven joint would follow the passed joint,
so the capstan compensates (that is the coupling matrix C below).  Sheaths are Bowden (length conserved
through the wrist), so wrist motion does not couple into the finger loops.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from ..model import params as P
from ..model import scene as SC
from ..cad_geometry import DEV_BALL_Z, DEV_EAR, DEV_HORN_PHASE
from ..model.kinematics import HandKin, apply

JOINTS = ["wrist_flex", "wrist_dev", "thumb_cmc_abd", "thumb_cmc_flex", "thumb_mcp", "thumb_ip",
          "index_abd", "index_mcp", "index_pip", "middle_mcp", "middle_pip", "ring_mcp", "ring_pip",
          "little_abd", "little_mcp", "little_pip"]
SHOULDER_JOINTS = ["shoulder_yaw", "shoulder_pitch"]

# capstan name (params.CAPSTANS) -> (driven joint, moment arm, [(passed joint, r_pass)])
def _loops() -> Dict[str, Tuple[str, float, List[Tuple[str, float]]]]:
    F, T = P.FINGERS, P.THUMB
    d = {
        "wrist_a": ("wrist_flex", P.WRIST.r_pulley, []),
        "thumb_cmc_abd": ("thumb_cmc_abd", T.abd_r_pulley, []),
        "thumb_cmc_flex": ("thumb_cmc_flex", T.cmc_r_pulley, []),
        "thumb_mcp": ("thumb_mcp", T.joints[0].r_tendon, []),
        "thumb_ip": ("thumb_ip", T.joints[1].r_tendon, [("thumb_mcp", F["index"].r_pass)]),
    }
    for n in ("index", "middle", "ring", "little"):
        f = F[n]
        d[f"{n}_mcp"] = (f"{n}_mcp", f.joints[0].r_tendon, [])
        d[f"{n}_pip"] = (f"{n}_pip", f.joints[1].r_tendon, [(f"{n}_mcp", f.r_pass)])
    return d


LOOPS = _loops()

# servo ids on each arm's bus (row-major slot order), SCS0009 abduction servos 20/21, shoulder 15/16
SERVO_IDS: Dict[str, int] = {}
for _k, (_name, (_r, _c)) in enumerate(sorted(P.CAPSTANS.items(), key=lambda kv: kv[1])):
    SERVO_IDS[_name] = 1 + _r * 3 + _c
SERVO_IDS.update({"index_abd": 20, "little_abd": 21, "shoulder_yaw": 16, "shoulder_pitch": 17})
HEAD_IDS = {"head_pan": 30, "head_tilt": 31}

ABD_LINK_RATIO = 12.0 / 8.0      # yoke lever 12 mm / SCS0009 horn 8 mm (servo deg per abduction deg)


def joint_limits(with_shoulder: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    W, T, F = P.WRIST, P.THUMB, P.FINGERS
    lo = [W.flex_lo, W.dev_lo, T.cmc_abd[0], T.cmc_flex[0], T.joints[0].lo, T.joints[1].lo,
          F["index"].abd_lo, F["index"].joints[0].lo, F["index"].joints[1].lo,
          F["middle"].joints[0].lo, F["middle"].joints[1].lo, F["ring"].joints[0].lo, F["ring"].joints[1].lo,
          F["little"].abd_lo, F["little"].joints[0].lo, F["little"].joints[1].lo]
    hi = [W.flex_hi, W.dev_hi, T.cmc_abd[1], T.cmc_flex[1], T.joints[0].hi, T.joints[1].hi,
          F["index"].abd_hi, F["index"].joints[0].hi, F["index"].joints[1].hi,
          F["middle"].joints[0].hi, F["middle"].joints[1].hi, F["ring"].joints[0].hi, F["ring"].joints[1].hi,
          F["little"].abd_hi, F["little"].joints[0].hi, F["little"].joints[1].hi]
    if with_shoulder:
        from ..model.scene import SHOULDER_PITCH, SHOULDER_YAW
        lo += [SHOULDER_YAW[0], SHOULDER_PITCH[0]]
        hi += [SHOULDER_YAW[1], SHOULDER_PITCH[1]]
    return np.array(lo, float), np.array(hi, float)


def coupling_matrix() -> Tuple[List[str], np.ndarray]:
    """C (n_capstans x n_joints): capstan angle [deg] = C @ joints [deg] (finger/thumb loops only)."""
    names = list(LOOPS)
    C = np.zeros((len(names), len(JOINTS)))
    rc = P.FOREARM.capstan_r
    for i, n in enumerate(names):
        j, r, passes = LOOPS[n]
        C[i, JOINTS.index(j)] = r / rc
        for pj, rp in passes:
            C[i, JOINTS.index(pj)] += rp / rc
    return names, C


# ----------------------------------------------------------------------------- wrist deviation
@dataclass
class DevLinkage:
    """Wrist deviation: one pushrod from the wrist_b STS3215 horn to a ball stud on the cardan ring.

    The ring only rotates about the deviation axis (z), so flexion does not move the ball stud:
    the deviation drive is decoupled from flexion (which is a tendon loop, see LOOPS["wrist_a"]).
    """
    side: str = "right"
    ear: Tuple[float, float, float] = (DEV_EAR[0], DEV_EAR[1], DEV_BALL_Z)   # ball centre, ring frame (dev = 0)
    horn_r: float = P.FOREARM.pushrod_horn_r
    horn_z: float = 17.0
    dev_mid: float = 0.5 * (P.WRIST.dev_lo + P.WRIST.dev_hi)  # horn at alpha = 0 here (centres the stroke)
    horn_phase: Optional[float] = None     # horn direction at alpha = 0 (deg, forearm frame); None = design value

    def __post_init__(self):
        from ..cad_geometry import shaft_xy
        sx, sy = shaft_xy(*P.CAPSTANS["wrist_b"])
        self.shaft = (sx, sy)
        self.L = self._rod_len(self.dev_mid, 0.0)

    def _ear_forearm(self, dev: float) -> np.ndarray:
        x, y, z = self.ear
        a = math.radians(-dev)                               # palm_in_forearm uses rz(-dev)
        p = np.array([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z])
        return p

    def _horn_ball(self, alpha: float) -> np.ndarray:
        sx, sy = self.shaft
        a = math.radians(self._phase() + alpha)
        return np.array([sx + self.horn_r * math.cos(a), sy + self.horn_r * math.sin(a), self.horn_z])

    def _phase(self) -> float:
        return math.copysign(1.0, self.shaft[1]) * DEV_HORN_PHASE if self.horn_phase is None else self.horn_phase

    def _rod_len(self, dev: float, alpha: float) -> float:
        return float(np.linalg.norm(self._ear_forearm(dev) - self._horn_ball(alpha)))

    def servo_angle(self, dev: float) -> float:
        """Horn angle (deg) for a deviation angle (the left arm is a mirror image: same numbers)."""
        f = lambda a: self._rod_len(dev, a) - self.L
        # the branch through alpha = 0 at dev = 0: march outward from 0 to the first sign change
        grid = np.concatenate([[0.0], np.ravel(np.column_stack([np.arange(5, 151, 5), -np.arange(5, 151, 5)]))])
        prev = {1: 0.0, -1: 0.0}
        f0 = f(0.0)
        if abs(f0) < 1e-12:
            return 0.0
        for a in grid[1:]:
            s = 1 if a > 0 else -1
            if f(a) * f0 <= 0:
                return float(brentq(f, prev[s], a) if s > 0 else brentq(f, a, prev[s]))
            prev[s] = a
        return float("nan")

    def transmission_deg(self, dev: float) -> float:
        """Angle between the pushrod and the horn's direction of travel (0 = ideal)."""
        a = self.servo_angle(dev)
        sx, sy = self.shaft
        ang = math.radians(self._phase() + a)
        tangent = np.array([-math.sin(ang), math.cos(ang), 0.0])
        rod = self._ear_forearm(dev) - self._horn_ball(a)
        c = abs(float(tangent @ rod) / np.linalg.norm(rod))
        return math.degrees(math.acos(min(1.0, c)))


# ----------------------------------------------------------------------------- arm map
@dataclass
class ArmMap:
    side: str = "right"
    center: int = 2048                                    # servo step at joint zero (after calibration)
    offsets: Dict[str, int] = field(default_factory=dict) # calibration offsets (steps)
    signs: Dict[str, int] = field(default_factory=dict)   # +1/-1 winding direction per servo
    shoulder: bool = False

    def __post_init__(self):
        self.cap_names, self.C = coupling_matrix()
        self.dev = DevLinkage(self.side)
        self.lo, self.hi = joint_limits(self.shoulder)

    def joint_index(self, name: str) -> int:
        return (JOINTS + SHOULDER_JOINTS).index(name)

    def to_servo(self, q: Sequence[float]) -> Dict[int, int]:
        """Joint vector (deg) -> {servo id: goal step}. Raises ValueError outside the joint limits."""
        q = np.asarray(q, float)
        if np.any(q < self.lo - 1e-6) or np.any(q > self.hi + 1e-6):
            bad = [n for n, v, l, h in zip(JOINTS + SHOULDER_JOINTS, q, self.lo, self.hi) if v < l - 1e-6 or v > h + 1e-6]
            raise ValueError(f"joint limit violated: {bad}")
        deg: Dict[str, float] = {}
        cap = self.C @ q[:len(JOINTS)]
        for n, a in zip(self.cap_names, cap):
            deg[n] = a
        deg["wrist_b"] = self.dev.servo_angle(q[1])
        deg["index_abd"] = ABD_LINK_RATIO * q[JOINTS.index("index_abd")]
        deg["little_abd"] = ABD_LINK_RATIO * q[JOINTS.index("little_abd")]
        if self.shoulder:
            deg["shoulder_yaw"] = P.SHOULDER.ratio * q[len(JOINTS)]
            deg["shoulder_pitch"] = P.SHOULDER.ratio * q[len(JOINTS) + 1]
        out = {}
        for n, a in deg.items():
            sid = SERVO_IDS[n]
            steps = (1024 if n.endswith("_abd") and n.startswith(("index", "little")) else 4096)
            ctr = 512 if steps == 1024 else self.center
            v = ctr + self.signs.get(n, 1) * a / 360.0 * steps + self.offsets.get(n, 0)
            if not (0 <= v < steps) or math.isnan(v):
                raise ValueError(f"servo {n} out of range ({v:.0f})")
            out[sid] = int(round(v))
        return out

    def from_servo(self, steps_by_id: Dict[int, int]) -> np.ndarray:
        """Inverse map (least squares for the loops, numeric for the wrist)."""
        inv = {v: k for k, v in SERVO_IDS.items()}
        deg = {}
        for sid, v in steps_by_id.items():
            n = inv[sid]
            steps = 1024 if n in ("index_abd", "little_abd") else 4096
            ctr = 512 if steps == 1024 else self.center
            deg[n] = (v - ctr - self.offsets.get(n, 0)) * 360.0 / steps * self.signs.get(n, 1)
        q = np.zeros(len(JOINTS) + (2 if self.shoulder else 0))
        # wrist deviation: invert the (monotonic) pushrod map by bisection
        wb = deg.get("wrist_b", 0.0)
        q[1] = brentq(lambda d: self.dev.servo_angle(d) - wb, self.lo[1] - 1, self.hi[1] + 1) if "wrist_b" in deg else 0.0
        q[JOINTS.index("index_abd")] = deg.get("index_abd", 0.0) / ABD_LINK_RATIO
        q[JOINTS.index("little_abd")] = deg.get("little_abd", 0.0) / ABD_LINK_RATIO
        # loops: C is upper-triangular in (driven, passed) order -> solve the square system
        idx = [JOINTS.index(LOOPS[n][0]) for n in self.cap_names]
        Cs = self.C[:, idx]
        cap = np.array([deg.get(n, 0.0) for n in self.cap_names])
        q[idx] = np.linalg.solve(Cs, cap)
        if self.shoulder:
            q[len(JOINTS)] = deg.get("shoulder_yaw", 0.0) / P.SHOULDER.ratio
            q[len(JOINTS) + 1] = deg.get("shoulder_pitch", 0.0) / P.SHOULDER.ratio
        return q


# ----------------------------------------------------------------------------- operating-arm joint vectors
def full_joints(q7: np.ndarray, thumb=None) -> np.ndarray:
    """(sh_yaw, sh_pitch, wflex, wdev, abd, mcp, pip) -> ArmMap joint vector (fist for the other digits;
    the thumb in its fist pose unless given, e.g. the pinch used to hold the charging cable)."""
    q = np.zeros(len(JOINTS) + 2)
    q[0], q[1] = q7[2], q7[3]
    th = SC.FIST_POSE["thumb"] if thumb is None else thumb
    q[2:6] = th
    q[6:9] = q7[4:7]
    for k, n in ((9, "middle"), (11, "ring"), (14, "little")):
        q[k], q[k + 1] = SC.FIST_POSE[n][1], SC.FIST_POSE[n][2]
    q[13] = SC.FIST_POSE["little"][0]
    q[len(JOINTS)], q[len(JOINTS) + 1] = q7[0], q7[1]
    return q


def q7_from_full(q: np.ndarray) -> np.ndarray:
    return np.array([q[len(JOINTS)], q[len(JOINTS) + 1], q[0], q[1], q[6], q[7], q[8]])
