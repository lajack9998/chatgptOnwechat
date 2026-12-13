"""High-level hand skills used by the brain: tap, long press, swipe, type — with visual servoing.

The robot interface (`command(q7)`, `step(dt)`, `measured_q7()`) is the same for the simulator
(sim.robot.SimRightArm) and the hardware driver; `eyes` returns (left image, right image) and
`eye_cams` the calibrated cameras.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..model import params as P
from ..model import scene as SC
from ..vision import tracking as TR
from .planner import HOVER, PRESS, TRAVEL, Planner


@dataclass
class TapReport:
    target_mm: Tuple[float, float]
    hover_error_mm: List[float] = field(default_factory=list)   # vision-measured pad error at each hover
    ok: bool = True
    note: str = ""


class Hands:
    def __init__(self, robot, scene: SC.Scene, eyes: Callable[[], Tuple[np.ndarray, np.ndarray]],
                 eye_cams, dt: float = 0.02, visual_servo: bool = True, max_corrections: int = 3):
        self.robot, self.dt = robot, dt
        self.eyes, self.cams = eyes, eye_cams
        self.visual_servo, self.max_corr = visual_servo, max_corrections
        self._aim_bias: List[Tuple[float, float, np.ndarray]] = []     # (u, v, seen - commanded) samples
        self.scene = scene
        self.planner = Planner(scene, dt)
        self.q = robot.measured_q7()

    # ------------------------------------------------------------------ perception
    def locate_phone(self) -> Optional[np.ndarray]:
        """Phone pose in the world from the bumper tags (left eye; right eye as fallback)."""
        imgs = self.eyes()
        for img, cam in zip(imgs, self.cams):
            pose = TR.phone_pose(TR.detect(img), cam)
            if pose is not None and pose.n_tags >= 3:
                return cam.T_world_cam @ pose.T_cam_phone
        return None

    def update_phone(self) -> bool:
        T = self.locate_phone()
        if T is None:
            return False
        self.scene = self.scene.with_phone(T)
        self.planner.scene = self.scene
        return True

    def measure_tip(self) -> Optional[TR.TipEstimate]:
        """Pad position relative to the phone, both seen in the same pair of frames: a hand-held phone
        moves, so the finger is measured against where the phone is now, not where it was."""
        il, ir = self.eyes()
        dl, dr = TR.detect(il), TR.detect(ir)
        T_phone = self.scene.phone_world()
        for d, cam in ((dl, self.cams[0]), (dr, self.cams[1])):
            pose = TR.phone_pose(d, cam)
            if pose is not None and pose.n_tags >= 3:
                T_phone = cam.T_world_cam @ pose.T_cam_phone
                break
        return TR.fingertip(dl, dr, self.cams[0], self.cams[1], T_phone,
                            TR.NAIL_IDS["right_index"], P.FINGERS["index"].segments[2])

    # ------------------------------------------------------------------ execution
    SERVO_RATE_FRAC = 0.7          # use at most 70 % of the servo no-load speed (no lag-induced path error)

    def _retime(self, traj: List[np.ndarray]) -> List[np.ndarray]:
        """Stretch a trajectory in time so that no servo has to turn faster than its usable speed."""
        amap = getattr(self.robot, "map", None)
        if amap is None or not traj:
            return traj
        from .feetech import ServoModel
        from .tendon import SERVO_IDS, full_joints
        small = (SERVO_IDS["index_abd"], SERVO_IDS["little_abd"])        # SCS0009: 1024 steps / rev
        vmax = self.SERVO_RATE_FRAC * ServoModel.deg_per_s * self.dt
        pts = [self.q] + list(traj)
        try:
            S = [amap.to_servo(full_joints(q)) for q in pts]
        except ValueError:
            return traj
        worst = 0.0
        for a, b in zip(S[:-1], S[1:]):
            for sid in a:
                per = 360.0 / (1024 if sid in small else 4096)
                worst = max(worst, abs(b[sid] - a[sid]) * per)
        f = worst / vmax
        if f <= 1.0:
            return traj
        n = int(math.ceil(len(traj) * f))
        Q = np.array(pts)
        x = np.linspace(0.0, len(traj), n + 1)[1:]
        return [np.array([np.interp(t, np.arange(len(pts)), Q[:, j]) for j in range(Q.shape[1])]) for t in x]

    def _run(self, traj: List[np.ndarray]) -> None:
        traj = self._retime(traj)
        for q in traj:
            self.robot.command(q)
            self.robot.step(self.dt)
        self.q = traj[-1] if traj else self.q

    TOUCH_N = 0.6           # fingertip FSR force that ends a guarded press (a light human tap is ~0.5-1 N)

    def _press(self, cu: float, cv: float, depth_mm: float = 3.0, T: float = 0.2) -> Optional[bool]:
        """Guarded press, as a finger feels the glass: move down along the screen normal toward `depth_mm`
        below the glass and stop as soon as the fingertip FSR reads TOUCH_N.  Returns True on contact, False if
        the glass was not felt, None if the path is unreachable.  Without a force sensor (no pad_force on the
        robot) the press goes to the planned depth PRESS - measured height bias."""
        dn = getattr(self, "_dn", 0.0)
        force = getattr(self.robot, "pad_force", None)
        p0 = self.planner.pad_unv(self.q)
        n_end = PRESS - dn if force is None else -depth_mm - dn
        leg = self.planner.cart(self.q, p0, (cu, cv, n_end), T)
        if leg is None:
            leg = self._descend(self.q, self.planner.ik(cu, cv, n_end, self.q), cu, cv, n_end)
        if leg is None:
            return None
        self._press_path = [np.asarray(self.q, float)]
        if force is None:
            self._run(leg)
            self._press_path += list(leg)
            return True
        for q in self._retime(leg):
            self.robot.command(q)
            self.robot.step(self.dt)
            self.q = q
            self._press_path.append(q)
            if force() >= self.TOUCH_N:
                return True
        self._settle(0.05)
        return force() >= self.TOUCH_N

    def _release(self) -> None:
        """Lift off the way the finger came down: retrace the commanded press path (so the true pad leaves
        along its own true approach line, whatever the calibration error) - briskly, as a finger springs
        off the glass - then rise to the hover height."""
        back = list(reversed(getattr(self, "_press_path", [])))
        if back:
            step = max(1, len(back) // 6)                 # ~3x faster than the way down
            traj = back[::step] + [back[-1]]
            for q in traj:
                self.robot.command(q)
                self.robot.step(self.dt)
            self.q = traj[-1]
        p1 = self.planner.pad_unv(self.q)
        if p1[2] < HOVER - 0.5:
            up = self.planner.cart(self.q, p1, (p1[0], p1[1], HOVER), self.planner.cart_time(HOVER - p1[2]))
            if up is not None:
                self._run(up)

    def _settle(self, t: float = 0.1) -> None:
        for _ in range(int(round(t / self.dt))):
            self.robot.step(self.dt)

    def goto(self, u: float, v: float, n: float, T: Optional[float] = None) -> bool:
        """Move the pad to (u, v, n) like a finger does: small re-aims directly, larger moves lift to the
        travel height first, cross over the glass and come down (a joint-space blend can sweep the pad
        through the glass and leave a stray touch on its way)."""
        p0 = self.planner.pad_unv(self.q)
        lateral = math.hypot(u - p0[0], v - p0[1])
        Wp, Hp, _ = P.PHONE.body
        if (abs(p0[0]) > Wp / 2 + 5 or abs(p0[1]) > Hp / 2 + 5) and p0[2] < TRAVEL:
            # starting off the phone (rest / park): a joint-space move, accepted only if the swept pad
            # never comes within 5 mm of the glass over the phone's footprint
            r = self.planner.ik(u, v, n, self.q)
            if not r.ok:
                return False
            traj = self.planner.move(self.q, r.q, T or self.planner.travel_time(self.q, r.q))
            for q in traj:
                pu, pv, pn = self.planner.pad_unv(q)
                if abs(pu) < Wp / 2 + 3 and abs(pv) < Hp / 2 + 3 and pn < 5.0 and not (q is traj[-1]):
                    return False
            self._run(traj)
            return True
        if lateral < 3.0 and min(n, p0[2]) >= 1.0:              # a small re-aim near the glass: straight
            leg = self.planner.cart(self.q, p0, (u, v, n), T or self.planner.cart_time(math.dist(p0, (u, v, n))))
            if leg is None:
                return False
            self._run(leg)
            return True
        # the posture the finger will press with comes first (learned map); the hover/target posture is
        # solved from it, so the final press is a small continuous move
        pq = self.planner.ik(u, v, PRESS) if n < TRAVEL else None
        goal = self.planner.ik(u, v, n, pq.q if pq is not None and pq.ok else None)
        # approach height: the travel height, lower where the arm is near full stretch (screen edge far
        # from the shoulder) - a person also comes in lower there
        h = max(TRAVEL, n)
        if goal.ok and n < TRAVEL:
            for hh in (TRAVEL, 15.0, 12.0, 10.0):
                if self.planner.ik(u, v, hh, goal.q).ok:
                    h = hh
                    break
        q = self.q
        traj: List[np.ndarray] = []
        if p0[2] < h - 0.5:                                         # 1. straight up
            leg = self.planner.cart(q, p0, (p0[0], p0[1], h), self.planner.cart_time(h - p0[2]))
            if leg is None:
                return False
            traj += leg
            q = leg[-1]
        # the posture the finger will press with: from the learned map, solved at the target itself
        transit = self.planner.transit(q, (u, v, h), min_clear=min(8.0, h - 2.0),
                                       prefer=goal.q if goal.ok else None)          # 2. arc across
        if transit is None:
            # no clear joint-space arc: traverse at the approach height with the pad on a straight line
            # (every sample's IK keeps the fist off the glass), from above the start to above the target
            pa = self.planner.pad_unv(q)
            transit = self.planner.cart(q, pa, (u, v, h), self.planner.cart_time(math.dist(pa, (u, v, h))))
        if transit is None:
            return False
        traj += transit
        q = transit[-1]
        if n < h - 0.5:                                             # 3. straight down
            leg = self.planner.cart(q, (u, v, h), (u, v, n), self.planner.cart_time(h - n))
            if leg is None:
                # posture change on the way down: a joint-space descent into the learned posture, accepted
                # if the pad stays above the target height and within 2 mm of the vertical line
                leg = self._descend(q, goal, u, v, n)
            if leg is None:
                return False
            traj += leg
        self._run(traj)
        return True

    def _descend(self, q_high: np.ndarray, goal, u: float, v: float, n: float) -> Optional[List[np.ndarray]]:
        if goal is None or not goal.ok:
            return None
        g = self.planner.ik(u, v, n, goal.q)
        if not g.ok:
            return None
        traj = self.planner.move(q_high, g.q, self.planner.travel_time(q_high, g.q, 90.0))
        for q in traj:
            pu, pv, pn = self.planner.pad_unv(q)
            if pn < n - 0.3 or math.hypot(pu - u, pv - v) > 2.0 or np.any(SC.right_clearance(self.scene, q) > 0.5):
                return None
        return traj

    APPROACH = 3.0          # mm: final aim is made this close above the glass, as a finger homes in

    def _measure_reliable(self, expect_n: float):
        """Pad as the eyes see it: trusted only when both eyes see the nail tag (a single view of a 6 mm tag
        can flip) and the height is plausible for where the pad was sent."""
        believed = self.planner.pad_unv(self.q)
        for look in range(3):
            self._settle(0.08)
            e = self.measure_tip()
            if e is not None and e.n_views >= 2 and abs(e.pad_phone[2] - expect_n) < 8.0:
                # where the eyes see the pad vs where the joints say it is (servo zero errors, smooth over the
                # screen): remembered per place, as a person knows how their aim is off
                self._aim_bias.append((float(believed[0]), float(believed[1]), e.pad_phone - believed))
                del self._aim_bias[:-60]
                return e
        return None

    def predicted_bias(self, u: float, v: float, radius: float = 25.0) -> Optional[np.ndarray]:
        """Aim bias (seen - commanded pad position, phone frame) expected at (u, v) from the eyes' earlier
        measurements nearby (inverse-distance weighted); None if the hand has no experience there."""
        near = [(math.hypot(bu - u, bv - v), b) for bu, bv, b in self._aim_bias]
        near = sorted([x for x in near if x[0] < radius], key=lambda x: x[0])[:4]
        if not near:
            return None
        w = np.array([1.0 / (d + 2.0) for d, _ in near])
        return (w[:, None] * np.array([b for _, b in near])).sum(0) / w.sum()

    def hover_corrected(self, u: float, v: float, rep: TapReport) -> Tuple[float, float]:
        """Hover over (u, v), then home in with the eyes: aim at the hover height, come down to 3 mm above
        the glass (height corrected with what the eyes measured) and aim again.  Afterwards
        self._dn holds the measured height bias (pad height seen - commanded) for the press."""
        cu, cv = u, v
        self._dn = 0.0
        if not self.goto(cu, cv, HOVER):
            rep.ok, rep.note = False, "hover unreachable"
            return cu, cv
        if not self.visual_servo:
            return cu, cv
        for stage, n_cmd in enumerate((HOVER, None)):
            if n_cmd is None:                           # stage 2: down to a true APPROACH height
                n_cmd = self.APPROACH - self._dn
                p0 = self.planner.pad_unv(self.q)
                leg = self.planner.cart(self.q, p0, (cu, cv, n_cmd), self.planner.cart_time(abs(p0[2] - n_cmd)))
                if leg is None:
                    break
                self._run(leg)
            for k in range(self.max_corr + 1):
                est = self._measure_reliable(n_cmd + self._dn)
                if est is None and stage == 0 and k == 0:
                    # never seen at this hover: look again from a fresh approach (lift, come back)
                    p0 = self.planner.pad_unv(self.q)
                    up = self.planner.cart(self.q, p0, (p0[0], p0[1], TRAVEL), self.planner.cart_time(TRAVEL - p0[2]))
                    if up is not None:
                        self._run(up)
                    if self.goto(cu, cv, n_cmd):
                        est = self._measure_reliable(n_cmd)
                if est is None:
                    rep.note = "fingertip not measured reliably"
                    if stage == 0 and k == 0:
                        # not seen here: aim with the bias learned nearby (proprioception + experience);
                        # with no experience nearby, do not press blind
                        bias = self.predicted_bias(cu, cv)
                        if bias is None:
                            rep.ok = False
                            return cu, cv
                        cu, cv = cu - float(bias[0]), cv - float(bias[1])
                        self._dn = float(bias[2])
                        rep.note = "aimed from learned bias (fingertip not seen)"
                        self.goto(cu, cv, self.APPROACH - self._dn, T=0.3)
                    return cu, cv
                eu, ev = est.pad_phone[0] - u, est.pad_phone[1] - v
                self._dn = float(est.pad_phone[2] - n_cmd)
                rep.hover_error_mm.append(float(math.hypot(eu, ev)))
                if math.hypot(eu, ev) < 0.6 or k == self.max_corr:
                    break
                cu, cv = cu - eu, cv - ev
                if not self.goto(cu, cv, n_cmd, T=0.15):
                    return cu, cv
        return cu, cv

    def _brace(self, dur: float) -> None:
        """Tell the holding hand a touch is coming (people stiffen the holding hand just before a tap)."""
        f = getattr(self.robot, "brace", None)
        t = getattr(self.robot, "t", None)
        if f is not None and t is not None:
            f(t, t + dur)

    def _presentation_delta(self, off) -> np.ndarray:
        """Phone motion (phone frame) produced by a holding-arm offset, from the workcell model."""
        base = SC.build_scene()
        T0 = base.phone_world()
        T1 = base.with_left_pose((off[0], off[1]), (off[2], off[3])).phone_world()
        return np.linalg.inv(T0) @ T1

    def _present_for(self, u: float, v: float) -> None:
        """If the finger cannot press (u, v) comfortably with the phone where it is, ask the holding hand to
        bring that part of the screen toward it (smallest holding-arm offset that works, starting with
        the ones learned for nearby cells), then look at the phone again.  Otherwise keep the hold."""
        f = getattr(self.robot, "present", None)
        if f is None or not self.planner.use_motor_map:
            return
        from . import motor_map as MM
        cur = np.asarray(getattr(self, "_presented", np.zeros(4)), float)
        if self.planner.ik(u, v, PRESS).ok:
            return
        mm = MM.for_scene(self.scene)
        cands = [mm.presentation(u, v)] + [np.zeros(4)] + [np.array(c) for c in MM.PRESENT_CANDIDATES[:40]]
        T_meas = self.scene.phone_world()
        T_unpresented = T_meas @ np.linalg.inv(self._presentation_delta(cur))
        saved = self.planner.scene
        try:
            for c in cands:
                if np.max(np.abs(c - cur)) < 0.5:
                    continue
                self.planner.scene = self.scene.with_phone(T_unpresented @ self._presentation_delta(c))
                if self.planner.ik(u, v, PRESS).ok:
                    break
            else:
                return
        finally:
            self.planner.scene = saved
        if not self._clear_for_presentation(T_unpresented, cur, c):
            return
        f(c, 0.6)
        self._settle(0.7)
        if self.update_phone():
            self._presented = c
            return
        # the eyes lost the phone (tags out of view): bring it back where it was
        f(cur, 0.6)
        self._settle(0.7)
        self.update_phone()

    def _presentation_clear(self, q: np.ndarray, T_unpresented: np.ndarray, cur, c) -> bool:
        """The glass moves when the holding hand presents the phone: the finger held where it is must stay
        >= 10 mm above it, and the fist clear of it, all the way through the motion."""
        cur, c = np.asarray(cur, float), np.asarray(c, float)
        for s in np.linspace(0.0, 1.0, 7):
            sc = self.scene.with_phone(T_unpresented @ self._presentation_delta(cur + (c - cur) * s))
            p, _ = SC.right_index_fk(sc, q)
            Ti = np.linalg.inv(sc.phone_world())
            pu, pv, pn = Ti[:3, :3] @ p + Ti[:3, 3]
            Wp, Hp, _ = P.PHONE.body
            if abs(pu) < Wp / 2 + 15 and abs(pv) < Hp / 2 + 15 and pn < HOVER + 2.0:
                return False
            if np.any(SC.right_clearance(sc, q) > 0.5):
                return False
        return True

    def _clear_for_presentation(self, T_unpresented: np.ndarray, cur, c) -> bool:
        """Lift the finger straight up (as a person does) until the phone can be turned under it."""
        if self._presentation_clear(self.q, T_unpresented, cur, c):
            return True
        p0 = self.planner.pad_unv(self.q)
        for h in (TRAVEL, 30.0, 40.0, 55.0):
            if h <= p0[2]:
                continue
            leg = self.planner.cart(self.q, p0, (p0[0], p0[1], h), self.planner.cart_time(h - p0[2]))
            if leg is not None and self._presentation_clear(leg[-1], T_unpresented, cur, c):
                self._run(leg)
                return True
        return False

    def tap(self, u: float, v: float, hold: float = 0.08) -> TapReport:
        rep = TapReport((u, v))
        self._present_for(u, v)
        self._brace(1.0)                                # aiming: the holding hand already steadies
        cu, cv = self.hover_corrected(u, v, rep)
        if not rep.ok:
            return rep
        self._brace(0.2 + hold + 0.12)
        felt = self._press(cu, cv)
        if felt is None:
            rep.ok, rep.note = False, "press unreachable"
            return rep
        if not felt:
            rep.note = "glass not felt"
        self._settle(hold)
        self._release()
        return rep

    def long_press(self, u: float, v: float, hold: float = 0.8) -> TapReport:
        return self.tap(u, v, hold)

    def swipe(self, u0: float, v0: float, u1: float, v1: float, T: float = 0.35) -> TapReport:
        rep = TapReport((u0, v0))
        self._present_for(u0, v0)
        cu, cv = self.hover_corrected(u0, v0, rep)
        du, dv = cu - u0, cv - v0                       # keep the measured correction along the stroke
        self._brace(0.2 + T + 0.15)
        felt = self._press(cu, cv) if rep.ok else None
        if felt is None:
            rep.ok = False
            return rep
        p_c = self.planner.pad_unv(self.q)            # the depth at which the glass was felt
        stroke = self.planner.cart(self.q, p_c, (u1 + du, v1 + dv, p_c[2]), T)
        if stroke is None:
            rep.ok, rep.note = False, "stroke unreachable"
        else:
            self._stroke(stroke, p_c, (u1 + du, v1 + dv))
        p = self.planner.pad_unv(self.q)
        up = self.planner.cart(self.q, p, (p[0], p[1], HOVER), 0.15)
        if up is not None:
            self._run(up)
        return rep

    F_SWIPE = (0.4, 1.6)    # N: contact force kept during a stroke (a person's swipe is ~0.5-1.5 N)

    def _stroke(self, nominal: List[np.ndarray], p0, p1_uv) -> None:
        """Run a stroke on the glass keeping the pad force in F_SWIPE with the fingertip FSR (the glass is not
        exactly where the joints think along a 5 cm stroke, and the hand-held phone gives way): the depth is
        trimmed step by step along the screen normal, as a finger keeps its pressure while sliding."""
        force = getattr(self.robot, "pad_force", None)
        traj = self._retime(nominal)
        if force is None:
            self._run(traj)
            return
        p0 = np.asarray(p0, float)
        p1 = np.array([p1_uv[0], p1_uv[1], p0[2]])
        k = len(traj)
        dz, q = 0.0, self.q
        lo_f, hi_f = self.F_SWIPE
        for i, qn in enumerate(traj):
            if dz != 0.0:
                s_ = (i + 1) / k
                b = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
                u, v, n = p0 + (p1 - p0) * b
                r = self.planner.ik(u, v, n + dz, qn)
                qn = r.q if r.ok else qn
            self.robot.command(qn)
            self.robot.step(self.dt)
            q = qn
            f = force()
            if f < lo_f:
                dz = max(-2.0, dz - 0.08)
            elif f > hi_f:
                dz = min(0.8, dz + 0.08)
        self.q = q

    def tap_native(self, x: float, y: float) -> TapReport:
        u, v = TR.native_px_to_mm(x, y)
        return self.tap(u, v)

    # ------------------------------------------------------------------ charging cable (pinch grasp)
    def _head_line(self, q4: np.ndarray, p0, p1, axis, phi: float, T: float) -> Optional[List[np.ndarray]]:
        """Straight line of the cable head face p0 -> p1 (world) with its axis along `axis`."""
        from ..model import charger as CH
        k = max(2, int(round(T / self.dt)))
        out, q = [], np.asarray(q4, float)
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        for i in range(1, k + 1):
            s_ = i / k
            b = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
            r = CH.solve_head(self.scene, p0 + (p1 - p0) * b, axis, phi=phi, seeds=[q], left_pts=self._left_pts())
            if not r.ok or np.max(np.abs(r.q4 - q)) > 8.0:
                return None
            q = r.q4
            out.append(np.r_[q, CH.PINCH_INDEX])
        return out

    def _left_pts(self):
        from ..model import charger as CH
        key = id(self.scene)
        if getattr(self, "_lp_key", None) != key:
            self._lp, self._lp_key = CH.left_hand_points(self.scene), key
        return self._lp

    def _swept_clear(self, traj: List[np.ndarray]) -> bool:
        from ..model import charger as CH
        L = self._left_pts()
        return all(float(np.max(CH.clearance_pen(self.scene, q[:4], L))) <= 0.5 for q in traj[::2] + traj[-1:])

    def _joint_to(self, q7: np.ndarray) -> bool:
        """Joint-space move with the pinch hand, via a lifted posture if the direct sweep is not clear."""
        traj = self.planner.move(self.q, q7, self.planner.travel_time(self.q, q7, 90.0))
        if self._swept_clear(traj):
            self._run(traj)
            return True
        via = 0.5 * (np.asarray(self.q) + q7)
        for dp in (12.0, 22.0):
            v = via.copy()
            v[1] = min(v[1] + dp, 30.0)
            a = self.planner.move(self.q, v, self.planner.travel_time(self.q, v, 90.0))
            b = self.planner.move(v, q7, self.planner.travel_time(v, q7, 90.0))
            if self._swept_clear(a) and self._swept_clear(b):
                self._run(a + b)
                return True
        return False

    def _set_thumb(self, thumb) -> None:
        f = getattr(self.robot, "set_thumb", None)
        if f is not None:
            f(thumb)
        self._settle(0.3)

    def _head_goal(self, target, axis, phi):
        from ..model import charger as CH
        return CH.solve_head(self.scene, target, axis, phi=phi, seeds=[np.asarray(self.q)[:4]],
                             left_pts=self._left_pts())

    def plug_charger(self) -> TapReport:
        """Pick the magnetic cable from its dock and snap it onto the phone's port, like a person does."""
        from ..model import charger as CH
        rep = TapReport((0.0, -P.PHONE.body[1] / 2))
        self.park()
        steps = self._dock_pick(rep)
        if not steps:
            return rep
        self.update_phone()
        self._brace(4.0)
        pre, seat, ax = CH.plug_approach(self.scene)
        g = self._head_goal(pre, ax, CH.DOCK_PHI)
        if not g.ok or not self._joint_to(np.r_[g.q4, CH.PINCH_INDEX]):
            rep.ok, rep.note = False, "port approach unreachable"
            return self._give_back(rep)
        # one more look at the phone (it is hand-held and moves), then straight in along the port axis
        self.update_phone()
        pre, seat, ax = CH.plug_approach(self.scene)
        leg = self._head_line(self.q[:4], pre, seat + 0.5 * ax, ax, CH.DOCK_PHI, 0.6)
        if leg is None:
            rep.ok, rep.note = False, "insertion path unreachable"
            return self._give_back(rep)
        self._run(leg)
        self._settle(0.2)
        self._set_thumb(CH.RELEASE_THUMB)                         # let go: the magnet keeps it
        back = self._head_line(self.q[:4], seat, pre, ax, CH.DOCK_PHI, 0.4)
        if back is not None:
            self._run(back)
        self._finish_pinch()
        return rep

    def unplug_charger(self) -> TapReport:
        """Pinch the cable head on the phone, pull it off along the port axis and put it back in the dock."""
        from ..model import charger as CH
        rep = TapReport((0.0, -P.PHONE.body[1] / 2))
        self.park()
        self.update_phone()
        self._brace(4.0)
        pre, seat, ax = CH.plug_approach(self.scene)
        g = self._head_goal(pre, ax, CH.DOCK_PHI)
        q7 = None if not g.ok else np.r_[g.q4, CH.PINCH_INDEX]
        self._set_thumb(CH.RELEASE_THUMB)
        if q7 is None or not self._joint_to(q7):
            rep.ok, rep.note = False, "port approach unreachable"
            return rep
        self.update_phone()
        pre, seat, ax = CH.plug_approach(self.scene)
        leg = self._head_line(self.q[:4], pre, seat, ax, CH.DOCK_PHI, 0.5)
        if leg is None:
            rep.ok, rep.note = False, "port path unreachable"
            return rep
        self._run(leg)
        self._set_thumb(CH.PINCH_THUMB)
        out = self._head_line(self.q[:4], seat, pre, ax, CH.DOCK_PHI, 0.5)     # the pull breaks it away
        if out is None:
            rep.ok, rep.note = False, "pull path unreachable"
            return rep
        self._run(out)
        if not self._dock_place(rep):
            return rep
        self._finish_pinch()
        return rep

    def _give_back(self, rep: TapReport) -> TapReport:
        """Plugging failed with the cable in the hand: put it back in the dock rather than drop it."""
        self._dock_place(TapReport(rep.target_mm))
        self._finish_pinch()
        return rep

    def _dock_pick(self, rep: TapReport) -> bool:
        from ..model import charger as CH
        pre, seat, ax = CH.dock_targets()
        self._set_thumb(CH.RELEASE_THUMB)
        g = self._head_goal(pre, ax, CH.DOCK_PHI)
        if not g.ok or not self._joint_to(np.r_[g.q4, CH.PINCH_INDEX]):
            rep.ok, rep.note = False, "dock unreachable"
            return False
        leg = self._head_line(self.q[:4], pre, seat, ax, CH.DOCK_PHI, 0.5)
        if leg is None:
            rep.ok, rep.note = False, "dock path unreachable"
            return False
        self._run(leg)
        self._set_thumb(CH.PINCH_THUMB)
        out = self._head_line(self.q[:4], seat, pre, ax, CH.DOCK_PHI, 0.5)
        if out is None:
            rep.ok, rep.note = False, "dock exit unreachable"
            return False
        self._run(out)
        return True

    def _dock_place(self, rep: TapReport) -> bool:
        from ..model import charger as CH
        pre, seat, ax = CH.dock_targets()
        g = self._head_goal(pre, ax, CH.DOCK_PHI)
        if not g.ok or not self._joint_to(np.r_[g.q4, CH.PINCH_INDEX]):
            rep.ok, rep.note = False, "dock unreachable"
            return False
        leg = self._head_line(self.q[:4], pre, seat, ax, CH.DOCK_PHI, 0.5)
        if leg is None:
            rep.ok, rep.note = False, "dock path unreachable"
            return False
        self._run(leg)
        self._set_thumb(CH.RELEASE_THUMB)
        back = self._head_line(self.q[:4], seat, pre, ax, CH.DOCK_PHI, 0.4)
        if back is not None:
            self._run(back)
        return True

    def _finish_pinch(self) -> None:
        """Back to the tapping hand: thumb into the fist, index back to its rest curl, then park."""
        q = np.asarray(self.q, float).copy()
        q[1] = min(q[1] + 10.0, 30.0)                                  # lift away first
        q[4:7] = (0.0, 40.0, 45.0)
        traj = self.planner.move(self.q, q, self.planner.travel_time(self.q, q, 90.0))
        self._run(traj)
        self._set_thumb(None)
        self.park()

    def park(self) -> None:
        """Lift the hand away from the screen so the eyes see the whole display."""
        self.goto(0.0, -P.PHONE.screen[1] / 2 - 25.0, 45.0)
