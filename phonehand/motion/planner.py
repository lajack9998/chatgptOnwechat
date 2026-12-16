"""Fingertip motion planning for the operating (right) index finger.

Taps and swipes are planned in the phone frame (u, v along the glass, n = height above it), solved
with the clearance-aware pad IK of the workcell model, and interpolated with minimum-jerk profiles in
joint space (smooth, human-like velocity bells).  A tap = approach to a hover point 8 mm above the
target -> (visual correction) -> descend to 0.6 mm pad pre-compression -> dwell -> lift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..model import scene as SC
from ..model.params import PHONE
from ..model.kinematics import solve_pad_ik

HOVER = 8.0            # mm above the glass
TRAVEL = 20.0          # mm: lateral moves between targets are made at least this high (never through the glass)
PRESS = -0.6           # mm (pad pre-compression; the TPU pad and the glass stop the finger)
MAX_NORMAL = 60.0
Q_COMFORT = np.array([0.0, 0.0, 15.0, 0.0, 0.0, 40.0, 45.0])   # relaxed operating posture (redundancy bias)
CONT_MARGIN = 2.5      # mm of the fist's 12 mm glass margin a press continuation may use (see ik_continue)
JUMP_DEG = 6.0         # largest joint change between 20 ms path samples before the path is refined


def min_jerk(q0: np.ndarray, q1: np.ndarray, T: float, dt: float) -> List[np.ndarray]:
    n = max(1, int(round(T / dt)))
    out = []
    for k in range(1, n + 1):
        s = k / n
        b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        out.append(q0 + (q1 - q0) * b)
    return out


@dataclass
class Planner:
    scene: SC.Scene
    dt: float = 0.02
    seeds: List[np.ndarray] = field(default_factory=lambda: [np.array(s, float) for s in [
        (0, 0, 30, 0, 0, 30, 40), (10, 10, 20, 0, 0, 40, 60), (-10, -10, -20, 0, 0, 20, 20),
        (0, 10, 0, 15, 0, 30, 40), (0, -10, 0, -15, 0, 30, 40), (20, -15, 30, 10, 5, 50, 70)]])

    def ik(self, u: float, v: float, n: float, seed: Optional[np.ndarray] = None):
        sc = self.scene
        lo, hi = SC.right_index_limits()
        tgt = sc.screen_point(u, v, n)
        sd = [seed] if seed is not None else []
        if n <= TRAVEL + 5.0:
            # postures learned for this part of the screen (motor map, see motion/motor_map.py)
            sd += self.map_seeds(u, v)
        # the pad orientation only matters near the glass; in transit the finger may point anywhere
        # (ramped with the height so that the solution does not jump between postures on the way down)
        max_n = MAX_NORMAL + (85.0 - MAX_NORMAL) * float(np.clip((n - HOVER) / (TRAVEL - HOVER), 0.0, 1.0))
        fk = lambda q: SC.right_index_fk(sc, q)
        r = solve_pad_ik(fk, (sd + self.seeds)[0], lo, hi, tgt, sc.screen_normal(),
                         max_normal_deg=max_n, seeds=(sd + self.seeds)[1:], tol_mm=0.3,
                         q_ref=Q_COMFORT, w_ref=0.08,
                         extra=lambda q: SC.right_clearance(sc, q))
        if r.ok:
            # the clearance penalty is flat inside the margin, so the solution may sit right at it: near the
            # holding hand look for a posture with HANDS_COMFORT mm more room, and keep it if there is one
            wide = SC.HANDS_MARGIN + SC.HANDS_COMFORT
            g = SC.N_GLASS_TERMS
            if np.max(np.asarray(SC.right_clearance(sc, r.q, hands_margin=wide), float)[g:]) > 0.05:
                rc = solve_pad_ik(fk, r.q, lo, hi, tgt, sc.screen_normal(), max_normal_deg=max_n,
                                  seeds=(sd + self.seeds)[:3], tol_mm=0.3, q_ref=Q_COMFORT, w_ref=0.08,
                                  extra=lambda q: SC.right_clearance(sc, q, hands_margin=wide))
                if rc.ok:
                    return rc
        return r

    def _clearance(self, q: np.ndarray, glass_margin: float, hands_margin: float = SC.HANDS_MARGIN) -> np.ndarray:
        """right_clearance with `glass_margin` mm given back on the glass-distance terms only; the hand-to-hand
        terms and the last one (index abduction vs MCP flexion, a joint coupling of the finger itself) are never relaxed."""
        c = np.array(SC.right_clearance(self.scene, q, hands_margin=hands_margin), float)
        g = SC.N_GLASS_TERMS
        c[:g] = np.maximum(c[:g] - glass_margin, 0.0)
        return c

    def ik_local(self, u: float, v: float, n: float, q: np.ndarray):
        """The posture q carried to (u, v, n) with the same limits as ik (pad tilt relaxed with the height),
        solved from q alone: ik takes the most comfortable of several seeds, which away from the glass may be
        another posture than the one the hand is in; None if q does not continue there."""
        sc = self.scene
        lo, hi = SC.right_index_limits()
        max_n = MAX_NORMAL + (85.0 - MAX_NORMAL) * float(np.clip((n - HOVER) / (TRAVEL - HOVER), 0.0, 1.0))
        r = solve_pad_ik(lambda qq: SC.right_index_fk(sc, qq), np.asarray(q, float), lo, hi, sc.screen_point(u, v, n),
                         sc.screen_normal(), max_normal_deg=max_n, tol_mm=0.3,
                         extra=lambda qq: SC.right_clearance(sc, qq))
        if r.ok and np.max(np.abs(r.q - q)) <= JUMP_DEG:
            return r
        return None

    def ik_continue(self, u: float, v: float, n: float, q: np.ndarray):
        """Continue posture q to (u, v, n) when the strict solve would change posture: the strict limits sit
        just inside what the finger can do (pad within 0.3 mm, tilt <= 60 deg, fist 12 mm off the glass), and
        a continuation that misses them by a hair is far better than swinging the hand into another posture
        on the way (between two postures the servos sweep the finger through space - into the glass when it
        is near).  Accepted: pad within 0.6 mm, tilt <= 63 deg, fist points >= 12 - CONT_MARGIN mm off the
        glass (the curled thumb's tip point at 9.5 mm leaves ~3.5 mm of skin gap: its distal segment is 12 mm
        thick); else None.  glass_shift: how much farther from the glass the hand truly is than the scene
        says (the eyes' measured height bias, when the pad is truly higher than the joints believe): the
        fist's margin is kept from the glass where it is."""
        sc = self.scene
        lo, hi = SC.right_index_limits()
        r = solve_pad_ik(lambda qq: SC.right_index_fk(sc, qq), np.asarray(q, float), lo, hi, sc.screen_point(u, v, n),
                         sc.screen_normal(), max_normal_deg=MAX_NORMAL + 3.0, tol_mm=0.6,
                         extra=lambda qq: self._clearance(qq, CONT_MARGIN + self.glass_shift),
                         extra_tol=0.05)
        if r.ok and np.max(np.abs(r.q - q)) <= JUMP_DEG:
            return r
        return None

    def ik_near(self, u: float, v: float, n: float, q: np.ndarray):
        """One control step of a fine move near the glass from posture q: the smallest joint change that puts
        the pad there (no pull toward a comfortable posture: that re-distributes the redundant joints at every
        step, and through the joints' calibration error the real fingertip slides on the glass), within the
        strict limits if possible, else the relaxed continuation (ik_continue); None if q cannot continue
        there (the caller holds its pose - never a posture flip at the glass)."""
        sc = self.scene
        lo, hi = SC.right_index_limits()
        r = solve_pad_ik(lambda qq: SC.right_index_fk(sc, qq), np.asarray(q, float), lo, hi, sc.screen_point(u, v, n),
                         sc.screen_normal(), max_normal_deg=MAX_NORMAL, tol_mm=0.3,
                         extra=lambda qq: self._clearance(qq, self.glass_shift))
        if r.ok and np.max(np.abs(r.q - q)) <= JUMP_DEG:
            return r
        return self.ik_continue(u, v, n, q)

    use_motor_map: bool = True
    glass_shift: float = 0.0

    def map_seeds(self, u: float, v: float, k: int = 2) -> List[np.ndarray]:
        if not self.use_motor_map:
            return []
        from . import motor_map as MM
        return MM.for_scene(self.scene).nearest(u, v, k)

    def move(self, q_from: np.ndarray, q_to: np.ndarray, T: float) -> List[np.ndarray]:
        return min_jerk(np.asarray(q_from, float), np.asarray(q_to, float), T, self.dt)

    def travel_time(self, q_from: np.ndarray, q_to: np.ndarray, vmax_dps: float = 120.0) -> float:
        """Duration so that the min-jerk peak joint speed (1.875 x mean) stays under vmax."""
        d = float(np.max(np.abs(np.asarray(q_to) - np.asarray(q_from))))
        return max(0.12, 1.875 * d / vmax_dps)

    def pad_unv(self, q: np.ndarray) -> np.ndarray:
        """Pad centre in the phone frame (u, v, n) for joint vector q."""
        p, _ = SC.right_index_fk(self.scene, q)
        Ti = np.linalg.inv(self.scene.phone_world())
        return Ti[:3, :3] @ p + Ti[:3, 3]

    def cart(self, q_start: np.ndarray, p0: Sequence[float], p1: Sequence[float], T: float,
             partial: bool = False) -> Optional[List[np.ndarray]]:
        """Straight Cartesian pad path p0 -> p1 (u, v, n) with a min-jerk profile; None if any IK fails
        (partial: the samples up to the first that fails instead)."""
        k = max(2, int(round(T / self.dt)))
        out, q = [], np.asarray(q_start, float)
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        near = max(p0[2], p1[2]) <= HOVER + 6.0
        for i in range(1, k + 1):
            s = i / k
            b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            u, v, n = p0 + (p1 - p0) * b
            # near the glass: a pure continuation (see ik_near); higher up the posture may relax toward comfort
            r = self.ik(u, v, n, q) if not near else (self.ik_near(u, v, n, q) or self.ik(u, v, n, q))
            if not r.ok or np.max(np.abs(r.q - q)) > JUMP_DEG:
                rc = (self.ik_local(u, v, n, q) if not near else None) or self.ik_continue(u, v, n, q)
                if rc is not None:
                    r = rc
            if not r.ok:
                return out if partial else None
            if np.max(np.abs(r.q - q)) > JUMP_DEG:
                # posture jump between samples: re-solve through intermediate points from the old posture
                bp = 10 * ((i - 1) / k) ** 3 - 15 * ((i - 1) / k) ** 4 + 6 * ((i - 1) / k) ** 5
                qq = q
                for m in range(1, 9):
                    bb = bp + (b - bp) * m / 8
                    rr = self.ik(*(p0 + (p1 - p0) * bb), qq)
                    if rr.ok:
                        qq = rr.q
                if np.max(np.abs(qq - q)) < np.max(np.abs(r.q - q)):
                    r.q = qq
                if np.max(np.abs(r.q - q)) > 1.5 * JUMP_DEG:
                    # still a posture flip: between the two postures the servos would swing the finger
                    # through space (tens of mm, into the glass when it is near) - the straight path does not
                    # exist from this posture
                    return out if partial else None
            q = r.q
            out.append(q)
        return out

    def transit(self, q_start: np.ndarray, p1: Sequence[float], min_clear: float = 8.0,
                prefer: Optional[np.ndarray] = None, relax: float = 0.0) -> Optional[List[np.ndarray]]:
        """Joint-space min-jerk move to the pad point p1 (a natural arc, no posture flips).  The swept
        pad must stay >= min_clear mm above the glass and the palm/fist clear of it; otherwise the arc
        is lifted through a higher via point.  prefer: the posture the move should end near (the one the
        hand will continue from, e.g. the learned posture of the target below).  relax: mm of the fist's glass
        margin the move may use (as a press continuation may, see ik_continue)."""
        sc = self.scene
        best = None
        ref = q_start if prefer is None else prefer
        for seed in ([prefer] if prefer is not None else []) + [q_start] + self.seeds:
            r = self.ik(*p1, seed)
            if r.ok and (best is None or np.max(np.abs(r.q - ref)) < np.max(np.abs(best.q - ref))):
                best = r
        if best is None:
            return None
        Wp, Hp, _ = PHONE.body

        # a violation the move starts with (e.g. a continuation posture left at the relaxed press margin) is
        # tolerated as long as it does not grow: otherwise no move could ever leave that posture
        # (the hand-to-hand terms at the whole-hand moves' wider margin, SC.HANDS_TRANSIT: never nearer than that,
        # or than where the move starts or ends)
        c0 = np.maximum(self._clearance(q_start, relax, SC.HANDS_TRANSIT), self._clearance(best.q, relax, SC.HANDS_TRANSIT))
        tol = np.maximum(0.5, c0 + 0.05)

        def ok(traj):
            for q in traj[:-1]:
                pu, pv, pn = self.pad_unv(q)
                if abs(pu) < Wp / 2 + 5 and abs(pv) < Hp / 2 + 5 and pn < min_clear:
                    return False
                if np.any(self._clearance(q, relax, SC.HANDS_TRANSIT) > tol):
                    return False
            return True
        T = self.travel_time(q_start, best.q)
        traj = self.move(q_start, best.q, T)
        if ok(traj):
            return traj
        p0 = np.asarray(self.pad_unv(q_start))
        p1a = np.asarray(p1, float)
        mid = (p0 + p1a) / 2
        top = max(p0[2], p1a[2])
        # via points: above the midpoint, then above the target and over the screen centre line (the arc
        # must keep the whole fist off the glass and away from the holding hand at the phone's edges)
        vias = [(mid[0], mid[1], top + l) for l in (25.0, 45.0, 70.0)]
        vias += [(x, y, z) for z in (25.0, 35.0, 50.0) for (x, y) in ((p1a[0] * 0.5, mid[1]), (0.0, mid[1]),
                                                                       (p1a[0] * 0.5, p1a[1] - 15.0), (0.0, p1a[1]))]
        for via in vias:
            rv = self.ik(*via, best.q)
            if not rv.ok:
                rv = self.ik(*via, q_start)
            if not rv.ok:
                continue
            a = self.move(q_start, rv.q, self.travel_time(q_start, rv.q))
            b = self.move(rv.q, best.q, self.travel_time(rv.q, best.q))
            if ok(a) and ok(b):
                return a + b
        return None

    @staticmethod
    def cart_time(d_mm: float, vmax_mm_s: float = 250.0) -> float:
        return max(0.12, 1.875 * d_mm / vmax_mm_s)

    def line(self, q_start: np.ndarray, p0: Tuple[float, float], p1: Tuple[float, float], n: float,
             T: float) -> List[np.ndarray]:
        """Pad kept at height n while moving p0 -> p1 along the glass (min-jerk along the path)."""
        k = max(2, int(round(T / self.dt)))
        out, q = [], np.asarray(q_start, float)
        for i in range(1, k + 1):
            s = i / k
            b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            u = p0[0] + (p1[0] - p0[0]) * b
            v = p0[1] + (p1[1] - p0[1]) * b
            r = self.ik(u, v, n, q)
            q = r.q
            out.append(q)
        return out
