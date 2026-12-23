"""High-level hand skills used by the brain: tap, long press, swipe, type — with visual servoing.

The robot interface (`command(q7)`, `step(dt)`, `measured_q7()`) is the same for the simulator
(sim.robot.SimRightArm) and the hardware driver; `eyes` returns (left image, right image) and
`eye_cams` the calibrated cameras.
"""
from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..model import params as P
from ..model import scene as SC
from ..vision import tracking as TR
from .planner import HOVER, PRESS, TRAVEL, Planner

# how far below where the eyes expect the glass a guarded press may go looking for it (it stops at TOUCH_N on
# the fingertip skin sensor, so this only matters when the glass is not where it was seen: the hand-held phone drifts
# ~0.5-1 mm in the moment between the last look and the touch, and the eyes' height is good to ~0.5 mm)
PRESS_DEPTH = 3.0


@dataclass
class TapReport:
    target_mm: Tuple[float, float]
    hover_error_mm: List[float] = field(default_factory=list)   # vision-measured pad error at each hover
    ok: bool = True
    note: str = ""
    contacts: int = 0                    # make/break episodes the fingertip skin sensor felt during the action
    peak_force_n: float = 0.0


def _engaged(method):
    """Run a hand skill with the holding hand told that this hand is working on the phone (it holds the
    phone steadier meanwhile, as a person does: motion/hold.py, LiveHold.engage)."""
    def run(self, *a, **k):
        if getattr(self, "_cable_in_hand", False):
            # the cable is still between the fingers (its dock was out of reach last time): put it away first
            if not self._put_away(TapReport((0.0, 0.0))):
                return TapReport((0.0, 0.0), ok=False, note="the cable is still in the hand (not put back in the dock)")
            self._finish_pinch()
        f = getattr(self.robot, "engage", None)
        if f is None or getattr(self, "_engaged_now", False):
            return method(self, *a, **k)
        self._engaged_now = True
        f(True)
        try:
            return method(self, *a, **k)
        finally:
            f(False)
            self._engaged_now = False
    run.__name__, run.__doc__ = method.__name__, method.__doc__
    return run


class _Touched(Exception):
    """The fingertip skin sensor felt the glass on a move meant to stay above it (Hands._guarded): the hand stopped there,
    as a finger stops on the glass it meets sooner than expected."""


class _ContactWatch:
    """Counts fingertip contact episodes from the skin sensor at every control step: one starts at >= 0.2 N and ends
    only after the force has stayed below 0.03 N for LOW_STEPS steps (100 ms).  A capacitive screen keeps the
    touch until the pad is ~0.4 mm off the glass; with the finger holding still, only the hand-held phone's
    own sway can open that gap, and at its few mm/s that takes ~100 ms - a shorter drop-out of a light press
    is the phone swaying under a pad that never left the glass, not a second touch.  A tap must be one
    episode; a second one means the finger came off the glass and touched it again."""
    LOW_STEPS = 5

    def __init__(self, robot):
        self.robot, self.n, self.on, self.peak, self.low = robot, 0, False, 0.0, 0
        self.f = getattr(robot, "pad_force", None)
        self._step = robot.step

    def __enter__(self):
        if self.f is not None:
            def step(dt, *a, **k):
                r = self._step(dt, *a, **k)
                f = self.f()
                self.peak = max(self.peak, f)
                if not self.on and f >= 0.2:
                    self.on, self.n, self.low = True, self.n + 1, 0
                elif self.on:
                    self.low = self.low + 1 if f < 0.03 else 0
                    if self.low >= self.LOW_STEPS:
                        self.on = False
                return r
            self.robot.step = step
        return self

    def __exit__(self, *exc):
        self.robot.step = self._step
        return False


class Hands:
    def __init__(self, robot, scene: SC.Scene, eyes: Callable[[], Tuple[np.ndarray, np.ndarray]],
                 eye_cams, dt: float = 0.02, visual_servo: bool = True, max_corrections: int = 3):
        self.robot, self.dt = robot, dt
        self.eyes, self.cams = eyes, eye_cams
        self.visual_servo, self.max_corr = visual_servo, max_corrections
        self._aim_bias: List[Tuple[float, float, np.ndarray, tuple]] = []   # (u, v, seen - commanded, presentation)
        from ..model.charger import DOCK_PHI
        self._grasp_phi = DOCK_PHI          # how the cable head sits in the pinch (set at each grasp)
        self._head_off = None       # where this hand put the cable head on, vs the eyes' port (plug_charger)
        self._cable_in_hand = False  # holding the cable outside a charging skill (its dock was out of reach)
        self._line_dead = 0.0               # axis slack of the head's straight lines in that grasp (None: default)
        self.scene = scene
        self.planner = Planner(scene, dt)
        self.q = robot.measured_q7()

    # ------------------------------------------------------------------ perception
    def locate_phone(self) -> Optional[np.ndarray]:
        """Phone pose in the world from the bumper tags (left eye; right eye as fallback)."""
        il, ir = self.eyes()
        return self._phone_from(TR.detect(il), TR.detect(ir))

    def _phone_from(self, dl, dr) -> Optional[np.ndarray]:
        """Both eyes when they share >= 2 bumper tags (8 triangulated corners, 30-70 mm apart: as good as 4
        tags, ~1.5 mm - e.g. when the phone is turned toward the finger and the far tags leave the view),
        else one eye with >= 3 tags (single-view pose of 2 small tags is ambiguous by several mm)."""
        st = self._stereo_phone(dl, dr)
        if st is not None:
            return st
        for d, cam in ((dl, self.cams[0]), (dr, self.cams[1])):
            pose = TR.phone_pose(d, cam)
            if pose is not None and pose.n_tags >= 3:
                return cam.T_world_cam @ pose.T_cam_phone
        return None

    PRIOR_S = 2.0   # s: how long a pose from >= 3 tags lends a 2-tag pose its turn about the tags' line

    def _now(self) -> float:
        t = getattr(self.robot, "t", None)
        if t is None:
            import time
            return time.monotonic()
        return float(t)

    def _stereo_phone(self, dl, dr) -> Optional[np.ndarray]:
        """The phone from both eyes (>= 2 shared bumper tags), a 2-tag pose completed with the last pose from
        >= 3 tags if it is recent (TR.phone_pose_stereo); a pose from >= 3 tags becomes that prior."""
        p = getattr(self, "_phone_prior", None)
        prior = p[1] if p is not None and self._now() - p[0] <= self.PRIOR_S else None
        st = TR.phone_pose_stereo(dl, dr, self.cams[0], self.cams[1], prior=prior)
        if st is None or st[1] < 2:
            return None
        if st[1] >= 3:
            self._phone_prior = (self._now(), st[0])
        return st[0]

    def _prior_presented(self, old, new) -> None:
        """The holding hand presents the phone differently: the prior pose moves with it (workcell model)."""
        p = getattr(self, "_phone_prior", None)
        if p is not None:
            D = np.linalg.inv(self._presentation_delta(old)) @ self._presentation_delta(new)
            self._phone_prior = (p[0], p[1] @ D)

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
        # the phone from both eyes only: the pad is triangulated by both, and a calibration error then moves the
        # glass and the finger together (TR.phone_pose_stereo).  A single eye's pose of the tags it still sees
        # past the finger was found 3.5 deg / 4 mm off, enough to plan the last 4 mm of an approach onto the glass
        T_phone = self._stereo_phone(dl, dr)
        self._last_T_phone = T_phone
        if T_phone is None:
            return None        # the phone is not seen in these frames: no measurement (never a stale pose)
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
        for i, q in enumerate(traj):
            self.robot.command(q)
            self.robot.step(self.dt)
            if self._felt_glass():
                self.q = q
                self._safe_path = getattr(self, "_safe_path", []) + [np.array(x) for x in traj[:i + 1]]
                raise _Touched()
        self.q = traj[-1] if traj else self.q
        # the way back: every posture since the hand was last safely up (pad >= HOVER - 0.5 above the glass)
        if traj:
            if self.planner.pad_unv(self.q)[2] >= HOVER - 0.5:
                self._safe_path = [np.array(self.q)]
            else:
                self._safe_path = getattr(self, "_safe_path", [])[-4000:] + [np.array(q) for q in traj]

    def _back_out(self) -> bool:
        """Retrace, in reverse, the postures executed since the hand was last safely up: that way is known to
        be clear (the finger came down it).  Used when no plan leads away from a pose low over the glass."""
        path = getattr(self, "_safe_path", [])
        if len(path) < 2 or self.planner.pad_unv(self.q)[2] >= HOVER - 0.5:
            return False
        # never lower than where the pad is now: the path holds the press and dwell postures, and retracing
        # them would put the finger back on the glass (a second tap, or a stroke drawn backwards)
        back, h = [], float(self.planner.pad_unv(self.q)[2])
        for q in reversed(path[:-1]):
            n = float(self.planner.pad_unv(q)[2])
            if n >= h - 0.2:
                back.append(q)
                h = max(h, n)
        if not back:
            return False
        self._run(back)
        return True

    # fingertip touch: the magnetic-skin sensor feels ~12 mN (a human fingertip ~10 mN, model/tactile.py), so
    # the hand can touch as lightly as a person does
    CONTACT_N = 0.04        # skin reading that means the pad is on the glass (detection 12 mN, noise 3 mN)
    TOUCH_N = 0.35          # force that ends a guarded press (people tap a touchscreen with ~0.2-1 N)

    PRESS_SLOW = 0.3        # mm per control step for the last SLOW_FROM mm before the expected glass (15 mm/s)
    SLOW_FROM = 3.0         # mm above the expected glass where the slow, force-guarded part begins
    F_HOLD = (0.25, 0.8)    # N: contact force kept while the finger rests on the glass (tap dwell, long press)
    FEEL_MAX_S = 0.15       # s: once the pad feels the glass, the press ends within this time even short of TOUCH_N
                            # (the screen took the touch at far less): a soft pad on a phone swaying away from it
                            # can graze below TOUCH_N for long enough that the phone sees a long press (0.5 s)

    def _press(self, cu: float, cv: float, depth_mm: float = PRESS_DEPTH, T: float = 0.2, plan=None) -> Optional[bool]:
        """Guarded press, as a finger feels the glass: move down along the screen normal toward `depth_mm`
        below where the glass is expected (never further, so a dead sensor cannot drive the finger hard into
        the screen) and stop as soon as the fingertip skin sensor reads TOUCH_N.  The approach is quick down to
        SLOW_FROM above where the glass is expected, then slow (PRESS_SLOW per 20 ms step), so that the force
        overshoots the threshold by well under 1 N on the 1.6 N/mm silicone pad; and the press ends FEEL_MAX_S
        after the pad first feels the glass, as a finger lifts after a brief touch.  Returns True on contact, False if the
        glass was not felt, None if the path is unreachable.  Without a force sensor (no pad_force on the
        robot) the press goes to the planned depth PRESS - measured height bias."""
        dn = getattr(self, "_dn", 0.0)
        force = getattr(self.robot, "pad_force", None)
        p0 = self.planner.pad_unv(self.q)
        n_end = PRESS - dn if force is None else -depth_mm - dn
        if force is None:
            leg = self.planner.cart(self.q, p0, (cu, cv, n_end), T)
            if leg is None:
                leg = self._descend(self.q, self.planner.ik(cu, cv, n_end, self.q), cu, cv, n_end)
            if leg is None:
                return None
            self._run(leg)
            return True
        if plan is None:
            plan = self._press_plan(cu, cv, depth_mm, T)
        if plan is None:
            return None
        fast, slow = plan
        peak, n_first, t_on = 0.0, None, 0.0
        path = self._retime(fast) + slow
        # the holding hand stays braced for the whole press as planned (a glass found deeper than believed makes
        # the slow leg longer than the brace asked for before it: once the brace lapsed in mid-press, the sway
        # came back and carried the phone 3 mm off a grazing touch the skin sensor had not felt - the phone saw a tap,
        # the hand pressed again)
        self._brace(len(path) * self.dt + 0.3)
        i = 0
        while i < len(path):
            q = path[i]
            if n_first is not None and i > 0:
                # on the glass: go on a third of a step at a time (0.1 mm, ~0.16 N), so the press stops close
                # to TOUCH_N instead of a whole step past it, as a finger slows when it feels the glass
                # (only while it feels the glass: where the contact faded - the hand-held phone swaying off the
                # pad at a few mm/s - creeping on a third of a step left the pad grazing it for 0.3 s with the skin sensor
                # below its turn-on force; a finger goes on at its pressing speed until it feels the glass again)
                q_prev = np.asarray(self.q, float)
                for k in ((1, 2, 3) if f >= self.CONTACT_N else (3,)):
                    qk = q_prev + (np.asarray(q, float) - q_prev) * k / 3.0
                    self.robot.command(qk)
                    self.robot.step(self.dt)
                    t_on += self.dt
                    self.q = qk
                    f = force()
                    peak = max(peak, f)
                    if f >= self.TOUCH_N:
                        break
                self._safe_path = getattr(self, "_safe_path", []) + [np.array(self.q)]
            else:
                self.robot.command(q)
                self.robot.step(self.dt)
                self.q = q
                self._safe_path = getattr(self, "_safe_path", []) + [np.array(q)]
                f = force()
                peak = max(peak, f)
                if f >= self.CONTACT_N and n_first is None:
                    n_first = float(self.planner.pad_unv(q)[2])
                    self._brace(0.6)                    # on the glass: stay braced through the dwell and lift
            i += 1
            if f >= self.TOUCH_N or (n_first is not None and t_on >= self.FEEL_MAX_S):
                self._n_contact = float(self.planner.pad_unv(self.q)[2])
                return True
        self._settle(0.05)
        peak = max(peak, force())
        self._n_contact = n_first if n_first is not None else float(self.planner.pad_unv(self.q)[2])
        # the glass was touched (the screen registers a touch at far less than TOUCH_N) if the skin sensor saw any
        # contact at all: that counts as pressed - pressing again would be a second tap
        return peak >= self.CONTACT_N

    @property
    def _dn(self) -> float:
        """Measured height bias for the current aim: pad height seen by the eyes - height the joints believe."""
        return getattr(self, "_dn_v", 0.0)

    @_dn.setter
    def _dn(self, v: float) -> None:
        self._dn_v = float(v)
        # the fist's glass margin is kept from where the glass truly is (when the pad is truly higher)
        # (capped: the bias belongs to the posture it was measured in, and other postures are planned with it too)
        self.planner.glass_shift = min(max(0.0, float(v)), 3.0)

    def _press_plan(self, cu: float, cv: float, depth_mm: float = PRESS_DEPTH, T: float = 0.2):
        """The guarded press as joint paths (fast leg, slow leg) from the current posture, or None when that
        posture cannot continue straight down to the glass (it would have to flip on the way)."""
        dn = getattr(self, "_dn", 0.0)
        p0 = self.planner.pad_unv(self.q)
        n_end = -depth_mm - dn
        n_mid = min(p0[2], self.SLOW_FROM - dn)
        T_fast = max(0.06, T * (p0[2] - n_mid) / max(p0[2] - n_end, 1e-6))
        k = max(2, int(math.ceil((n_mid - n_end) / self.PRESS_SLOW)))
        fast = self.planner.cart(self.q, p0, (cu, cv, n_mid), T_fast)
        if fast is None:
            fast = self._descend(self.q, self.planner.ik(cu, cv, n_mid, self.q), cu, cv, n_mid)
        slow = None
        if fast is not None:
            # as far toward n_end as this posture goes: enough if it reaches 0.5 mm past where the glass is
            # expected (the deeper target only covers a glass lower than expected)
            slow = self.planner.cart(fast[-1] if fast else self.q, (cu, cv, n_mid), (cu, cv, n_end), k * self.dt,
                                     partial=True)
            if slow and self.planner.pad_unv(slow[-1])[2] > -dn - 0.5:
                slow = None
        if slow:
            return fast, slow
        return None

    def _repose_for_press(self, cu: float, cv: float, depth_mm: float = PRESS_DEPTH):
        """The finger is over the spot but its posture cannot go on straight down to the glass (a joint limit
        or the fist's clearance on the way: it would have to flip).  Choose the posture from the bottom
        instead - one that presses (cu, cv) and lifts straight up from there - lift the pad straight up, change
        posture where the fist stays clear of the glass (at hover height, else higher up; the pad stays over
        the spot) and return that posture's own straight line down as the press plan (fast leg, slow
        leg), as a person shifts the hand before pressing near the phone's edge.  None if there is none."""
        pl, dn = self.planner, self._dn
        n_mid = self.SLOW_FROM - dn
        bottoms = []
        # the deepest the press may look for the glass first; a posture that only gets a little past where the
        # glass is expected will do (as for the plain guarded press)
        for d in sorted({depth_mm, 1.5, 0.8}, reverse=True):
            n_end = -d - dn
            k = max(2, int(math.ceil((n_mid - n_end) / self.PRESS_SLOW)))
            for seed in [None] + pl.map_seeds(cu, cv, k=4):
                g = pl.ik(cu, cv, n_end, seed)
                if not g.ok or any(np.max(np.abs(g.q - b)) < 1.0 for b, _ in bottoms):
                    continue
                slow_up = pl.cart(g.q, (cu, cv, n_end), (cu, cv, n_mid), k * self.dt)
                if slow_up:
                    bottoms.append((g.q, slow_up))
            if bottoms:
                break
        if not bottoms:
            return None
        from .planner import CONT_MARGIN
        top = TRAVEL + 30.0 - dn
        # the current posture's own straight line up, and each candidate's straight line up from its bottom:
        # change from one to the other at the lowest height where the change keeps the pad over the spot,
        # not lower, and the fist clear of the glass
        p0 = pl.pad_unv(self.q)
        mine = [np.asarray(self.q, float)] + (pl.cart(self.q, p0, (cu, cv, top), pl.cart_time(top - p0[2]) * 2,
                                                       partial=True) or [])
        h_mine = np.array([pl.pad_unv(q)[2] for q in mine])
        best = None
        for q_bot, slow_up in bottoms:
            theirs = pl.cart(slow_up[-1], (cu, cv, n_mid), (cu, cv, top), pl.cart_time(top - n_mid) * 2,
                             partial=True) or []
            ok_n = 0
            for q in theirs:                            # as far up as that line keeps the fist clear
                if np.any(pl._clearance(q, CONT_MARGIN + pl.glass_shift) > 0.5):
                    break
                ok_n += 1
            theirs = theirs[:ok_n]
            for jt, qt in enumerate(theirs):
                ht = float(pl.pad_unv(qt)[2])
                if ht < HOVER - dn or (best is not None and ht >= best[0]):
                    continue
                im = int(np.argmin(np.abs(h_mine - ht)))
                if abs(h_mine[im] - ht) > 1.0:
                    continue
                qm = mine[im]
                if np.max(np.abs(qt - qm)) < 1.0:
                    swap = []
                else:
                    swap = pl.move(qm, qt, pl.travel_time(qm, qt, 90.0))
                    if any(pl.pad_unv(q)[2] < ht - 2.0 or np.any(pl._clearance(q, CONT_MARGIN) > 0.5) for q in swap):
                        swap = None
                if swap is None and (jt % 4 == 0 or jt == len(theirs) - 1):
                    # the two postures are too far apart to blend in place (the fist would dip toward the
                    # glass): an arc through a via point above, as the hand moves between targets
                    tr = pl.transit(qm, (cu, cv, ht), min_clear=min(8.0, ht - 2.0), prefer=qt, relax=CONT_MARGIN)
                    if tr and np.max(np.abs(tr[-1] - qt)) < 3.0:
                        swap = tr + pl.move(tr[-1], qt, 0.1)
                if swap is None:
                    continue
                best = (ht, im, swap, jt, theirs, q_bot, slow_up)
                break                                   # lowest clean height on this line
        if best is None:
            return None
        ht, im, swap, jt, theirs, q_bot, slow_up = best
        if im > 0:
            self._run(mine[1:im + 1])
        if swap:
            self._run(swap)
        fast = list(reversed(theirs[:jt])) + [slow_up[-1]]
        slow = list(reversed(slow_up[:-1])) + [q_bot]
        return fast, slow

    def _dwell(self, hold: float) -> None:
        """Rest on the glass for `hold` s keeping the pad force in F_HOLD with the fingertip skin sensor: the
        hand-held phone sways and gives way, and a finger follows it rather than lose or re-make contact."""
        force = getattr(self.robot, "pad_force", None)
        if force is None or hold <= 0:
            self._settle(hold)
            return
        self._brace(hold + 0.3)                         # firm hold while the finger rests on the glass
        p = self.planner.pad_unv(self.q)
        lo_f, hi_f = self.F_HOLD
        f_set = 0.5 * (lo_f + hi_f)
        dz = 0.0
        for _ in range(int(round(hold / self.dt))):
            f = force()
            # proportional depth trim toward the middle of F_HOLD (0.3 mm/N per step, at most 0.3 mm a step:
            # fast enough to follow the hand-held phone's sway, never a jab)
            if f < lo_f or f > hi_f:
                dz = float(np.clip(dz + np.clip(-0.3 * (f_set - f) / 1.0, -0.3, 0.3), -2.0, 0.8))
            r = self.planner.ik_near(p[0], p[1], p[2] + dz, self.q)
            if r is not None:
                self.robot.command(r.q)
                self.q = r.q
                self._safe_path = getattr(self, "_safe_path", []) + [np.array(r.q)]
            self.robot.step(self.dt)

    def _release(self) -> bool:
        """Lift off: straight up along the screen normal, briskly, as a finger springs off the glass, to at least
        5 mm above where the glass was felt (the believed height can be off by the measured bias, and the
        hand-held phone sways toward the finger).  The lift is a continuation of the pressing posture, so the
        true pad leaves the glass monotonically - no re-contact on the way.  Verified with the fingertip skin sensor
        and the height reached; if the straight lift cannot be made, the finger is drawn off another way
        (_lift_free / _withdraw).  Returns False if the finger could not be taken off the glass."""
        with self._guarded(False):
            return self._release_()

    def _release_(self) -> bool:
        self._brace(0.3)                                # the hold stays firm until the finger is off
        p1 = self.planner.pad_unv(self.q)
        n_c = getattr(self, "_n_contact", -1e9)
        n_up = max(HOVER, n_c + 5.0, p1[2] + 2.0)
        up = self.planner.cart(self.q, p1, (p1[0], p1[1], n_up), max(0.1, self.planner.cart_time(n_up - p1[2])),
                               partial=True)
        if up:
            self._run(up)
        force = getattr(self.robot, "pad_force", None)
        need = min(n_up, max(n_c, p1[2]) + 2.0)

        def off() -> bool:
            return (force is None or force() < self.CONTACT_N) and self.planner.pad_unv(self.q)[2] >= need - 0.3
        ok = off()
        if not ok:
            lift = self._lift_free() or self._withdraw()
            if lift:
                self._run(lift)
            ok = off()
        self._n_contact = -1e9
        return ok

    def _settle(self, t: float = 0.1) -> None:
        for _ in range(int(round(t / self.dt))):
            self.robot.step(self.dt)
            if self._felt_glass():                      # the hand-held phone swayed up to the waiting finger
                raise _Touched()

    def _felt_glass(self) -> bool:
        """Inside _guarded: the fingertip skin sensor feels the glass (only then is it read)."""
        if not getattr(self, "_guard_on", False):
            return False
        force = getattr(self.robot, "pad_force", None)
        return force is not None and force() >= self.CONTACT_N

    @contextlib.contextmanager
    def _guarded(self, on: bool = True):
        """Moves that are meant to stay above the glass (the approach and the looks before a press) feel for it
        with the fingertip skin sensor at every step and stop on it (raise _Touched): a finger that meets the glass
        sooner than expected stops there - it does not go on through, nor lift and come down again."""
        prev = getattr(self, "_guard_on", False)
        self._guard_on = on
        try:
            yield
        finally:
            self._guard_on = prev

    def goto(self, u: float, v: float, n: float, T: Optional[float] = None) -> bool:
        """Move the pad to (u, v, n) like a finger does: small re-aims directly, larger moves lift to the
        travel height first, cross over the glass and come down (a joint-space blend can sweep the pad
        through the glass and leave a stray touch on its way).  The hands' clearance is planned with the
        margin for the eyes' rotation error about the fingertip (SC.LEVER_ERR); where no move keeps it (the
        tucked thumb passing over the holding fingertips curled round the phone's right edge, from some
        postures), with the plain 3 mm margin."""
        if self._goto(u, v, n, T):
            return True
        if self.scene.shift_at is not None and self.scene.lever_err != 0.0:
            # the lever margin about the fingertip, as before the hand was seen elsewhere
            with self._scene_patch(shift_at=None):
                if self._goto(u, v, n, T):
                    return True
        if self.scene.lever_err != 0.0:
            with self._plain_margin():
                if self._goto(u, v, n, T):
                    return True
        # stranded below the glass plane off the screen (beside the charger dock): park first - it can retrace
        # to where the hand last parked - and plan from there, once
        pu, pv, pn = self.planner.pad_unv(self.q)
        Wp, Hp, _ = P.PHONE.body
        if pn < 0.0 and (abs(pu) > Wp / 2 + 5 or abs(pv) > Hp / 2 + 5) and not getattr(self, "_unstranding", False):
            self._unstranding = True
            try:
                if self.park() and self.planner.pad_unv(self.q)[2] >= 0.0:
                    return self.goto(u, v, n, T)
            finally:
                self._unstranding = False
        return False

    @contextlib.contextmanager
    def _scene_patch(self, **attrs):
        """Plan with these scene attributes changed, for the block (put back afterwards, also on a scene that a
        look replaced meanwhile)."""
        keep = self.scene
        sc = copy.copy(keep)
        for k, v in attrs.items():
            setattr(sc, k, v)
        self.scene = self.planner.scene = sc
        try:
            yield
        finally:
            if self.scene is sc:                      # (nothing on the way replaced the scene: put it back)
                self.scene = self.planner.scene = keep
            else:
                for k in attrs:
                    if k == "lever_err":
                        self.scene.lever_err = None

    def _plain_margin(self):
        """Plan the hands' clearance with the plain 3 mm margin, without SC.LEVER_ERR, for the block."""
        return self._scene_patch(lever_err=0.0)

    def _goto(self, u: float, v: float, n: float, T: Optional[float] = None) -> bool:
        p0 = self.planner.pad_unv(self.q)
        lateral = math.hypot(u - p0[0], v - p0[1])
        Wp, Hp, _ = P.PHONE.body
        if (abs(p0[0]) > Wp / 2 + 5 or abs(p0[1]) > Hp / 2 + 5) and p0[2] < TRAVEL:
            # starting off the phone (rest / park): a joint-space move, accepted only if the swept pad
            # never comes within 5 mm of the glass over the phone's footprint
            # (and the whole hand - fist, palm, the other fingers - clear of the glass and of the holding hand);
            # otherwise an arc through a higher via point (planner.transit)
            r = self.planner.ik(u, v, n, self.q)
            if not r.ok:
                return False
            traj = self.planner.move(self.q, r.q, T or self.planner.travel_time(self.q, r.q))
            tol = np.maximum(0.5, np.array(SC.right_clearance(self.scene, self.q), float) + 0.05)
            for q in traj[:-1]:
                pu, pv, pn = self.planner.pad_unv(q)
                if (abs(pu) < Wp / 2 + 3 and abs(pv) < Hp / 2 + 3 and pn < 5.0) \
                        or np.any(np.asarray(SC.right_clearance(self.scene, q)) > tol):
                    traj = self.planner.transit(self.q, (u, v, n), min_clear=5.0, prefer=r.q)
                    break
            if traj is None:
                return False
            self._run(traj)
            return True
        # a small re-aim near the glass: straight (heights as the eyes measured them: believed + height bias)
        if lateral < 3.0 and min(n, p0[2]) + self._dn >= 1.0:
            leg = self.planner.cart(self.q, p0, (u, v, n), T or self.planner.cart_time(math.dist(p0, (u, v, n))))
            if leg is not None:
                self._run(leg)
                return True
            # no straight re-aim from this posture: the general plan below (with its recoveries)
        # the posture the finger will press with comes first (learned map); the hover/target posture is
        # solved from it, so the final press is a small continuous move
        # (as deep as the guarded press may go looking for the glass, so the posture can carry on down there)
        pq = self.planner.ik(u, v, -PRESS_DEPTH - self._dn) if n < TRAVEL else None
        if pq is not None and not pq.ok:
            pq = self.planner.ik(u, v, PRESS)
        goal = self.planner.ik(u, v, n, pq.q if pq is not None and pq.ok else None)
        # approach height: the travel height, lower where the arm is near full stretch (screen edge far
        # from the shoulder) - a person also comes in lower there
        h = max(TRAVEL, n)
        if goal.ok and n < TRAVEL:
            for hh in (TRAVEL, 15.0, 12.0, 10.0):
                if self.planner.ik(u, v, hh, goal.q).ok:
                    h = hh
                    break
        traj = self._plan_goto(self.q, p0, u, v, n, h, goal)
        if traj is None:
            # stuck where it is (e.g. the arc from a posture at the screen's far edge has no clear joint-space
            # path): pull the hand back from the glass first, as a person does, and plan again from up there
            for lift in (35.0, 50.0):
                up = self.planner.cart(self.q, p0, (p0[0], p0[1], max(lift, p0[2] + 5.0)),
                                       self.planner.cart_time(max(lift, p0[2] + 5.0) - p0[2]), partial=True)
                if not up or self.planner.pad_unv(up[-1])[2] < p0[2] + 4.0:
                    continue
                rest = self._plan_goto(up[-1], self.planner.pad_unv(up[-1]), u, v, n, h, goal)
                if rest is not None:
                    traj = up + rest
                    break
        if traj is None:
            # this posture cannot lift straight up (a joint at its limit): change posture on the way up -
            # the pad rising over where it is - and plan again from there
            lift = self._lift_free() or self._withdraw()
            if lift is not None:
                rest = self._plan_goto(lift[-1], self.planner.pad_unv(lift[-1]), u, v, n, h, goal)
                if rest is not None:
                    traj = lift + rest
        if traj is None and self._back_out():
            # backed out along the way the finger came; plan again from up there
            p0 = self.planner.pad_unv(self.q)
            traj = self._plan_goto(self.q, p0, u, v, n, h, goal)
        if traj is None:
            return False
        self._run(traj)
        return True

    def _lift_free(self) -> Optional[List[np.ndarray]]:
        """A joint-space move to another posture 8-25 mm higher over the same spot, accepted only if the pad
        never comes lower or more than 3 mm sideways on the way and the fist stays clear of the glass; None
        if there is none."""
        pl = self.planner
        p0 = pl.pad_unv(self.q)
        tol = np.maximum(0.5, np.array(SC.right_clearance(self.scene, self.q), float) + 0.05)
        for dh in (8.0, 15.0, 25.0):
            for seed in [None] + pl.map_seeds(p0[0], p0[1], k=2):
                g = pl.ik(p0[0], p0[1], p0[2] + dh, seed)
                if not g.ok:
                    continue
                traj = pl.move(self.q, g.q, pl.travel_time(self.q, g.q, 90.0))
                if all(pl.pad_unv(q)[2] >= p0[2] - 0.3 and math.hypot(*(pl.pad_unv(q)[:2] - p0[:2])) <= 3.0
                       and np.all(np.asarray(SC.right_clearance(self.scene, q)) <= tol) for q in traj):
                    return traj
        return None

    def _withdraw(self, rise: float = 20.0, step: float = 1.0, max_side: float = 4.0) -> Optional[List[np.ndarray]]:
        """Draw the finger up and away the way a person withdraws a hand that has ended up awkwardly placed:
        1 mm at a time, each step the smallest change of posture that raises the pad (drifting at most
        `max_side` mm sideways if straight up would bring the curled fingers toward the glass), never letting
        any part of the hand come nearer the glass than it already is.  The postures, or None if the hand
        cannot rise at least 6 mm this way."""
        from ..model.kinematics import solve_pad_ik
        from .planner import JUMP_DEG
        pl, sc = self.planner, self.scene
        lo, hi = SC.right_index_limits()
        q = np.asarray(self.q, float)
        p0 = pl.pad_unv(q)
        tol = np.maximum(0.5, np.array(SC.right_clearance(sc, q), float) + 0.05)
        ring = [(0.0, 0.0)] + [(math.cos(a), math.sin(a)) for a in np.radians(np.arange(0, 360, 45))]
        path, cur = [], p0.copy()
        while cur[2] < p0[2] + rise:
            nxt = None
            for du, dv in ring:
                tu, tv = cur[0] + du, cur[1] + dv
                if math.hypot(tu - p0[0], tv - p0[1]) > max_side:
                    continue
                for extra in (lambda x: SC.right_clearance(sc, x), None):
                    r = solve_pad_ik(lambda x: SC.right_index_fk(sc, x), q, lo, hi, sc.screen_point(tu, tv, cur[2] + step),
                                     sc.screen_normal(), max_normal_deg=85.0, tol_mm=0.3, extra=extra)
                    if r.ok and np.max(np.abs(r.q - q)) <= JUMP_DEG and \
                            np.all(np.asarray(SC.right_clearance(sc, r.q)) <= tol):
                        nxt = r.q
                        break
                if nxt is not None:
                    break
            if nxt is None:
                break
            q = nxt
            path.append(q)
            cur = pl.pad_unv(q)
        return path if path and cur[2] >= p0[2] + 6.0 else None

    def _plan_goto(self, q, p0, u: float, v: float, n: float, h: float, goal) -> Optional[List[np.ndarray]]:
        """Up to the approach height h, across, and down to (u, v, n) from the posture q (pad at p0)."""
        traj: List[np.ndarray] = []
        if p0[2] < h - 0.5:                                         # 1. straight up
            leg = self.planner.cart(q, p0, (p0[0], p0[1], h), self.planner.cart_time(h - p0[2]))
            if leg is None:
                return None
            traj += leg
            q = leg[-1]
        # the posture the finger will press with: from the learned map, solved at the target itself
        q_up, n_up = q, len(traj)
        transit = self.planner.transit(q, (u, v, h), min_clear=min(8.0, h - 2.0),
                                       prefer=goal.q if goal.ok else None)          # 2. arc across
        if transit is None:
            # no clear joint-space arc: traverse at the approach height with the pad on a straight line
            # (every sample's IK keeps the fist off the glass), from above the start to above the target
            pa = self.planner.pad_unv(q)
            transit = self.planner.cart(q, pa, (u, v, h), self.planner.cart_time(math.dist(pa, (u, v, h))))
        if transit is None:
            return None
        traj += transit
        q = transit[-1]
        if n < h - 0.5:                                             # 3. straight down
            leg = self.planner.cart(q, (u, v, h), (u, v, n), self.planner.cart_time(h - n))
            if leg is None:
                # posture change on the way down: a joint-space descent into the learned posture, accepted
                # if the pad stays above the target height and within 2 mm of the vertical line
                leg = self._descend(q, goal, u, v, n)
            if leg is None:
                # the arc arrived in another posture than the one that reaches down there: plan the way down
                # backwards - the target posture drawn straight up to the approach height - and arc to its top
                back = self._down_from_goal(q_up, goal, u, v, n, h)
                if back is None:
                    return None
                return traj[:n_up] + back
            traj += leg
        return traj

    def _down_from_goal(self, q_from, goal, u: float, v: float, n: float, h: float) -> Optional[List[np.ndarray]]:
        """Arc from q_from to the top of the line the target posture rises along to the approach height h,
        then down that line: the posture the finger arrives in is the one it can come down in."""
        if goal is None or not goal.ok:
            return None
        pl = self.planner
        up = pl.cart(goal.q, (u, v, n), (u, v, h), pl.cart_time(h - n))
        if up is None:
            return None
        top = up[-1]
        arc = pl.transit(q_from, (u, v, h), min_clear=min(8.0, h - 2.0), prefer=top)
        if arc is None:
            return None
        if np.max(np.abs(np.asarray(arc[-1]) - top)) > 0.5:
            # the arc's own solution there: blend into the top posture in place, the pad staying over the spot
            blend = pl.move(arc[-1], top, pl.travel_time(arc[-1], top, 90.0))
            for qb in blend:
                pu, pv, pn = pl.pad_unv(qb)
                if pn < h - 3.0 or math.hypot(pu - u, pv - v) > 3.0 or np.any(SC.right_clearance(self.scene, qb) > 0.5):
                    return None
            arc = arc + blend
        return arc + up[-2::-1] + [np.asarray(goal.q, float)]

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

    APPROACH = 4.0            # mm (true) above the glass for the last look and re-aims (a person hovers ~2-5 mm)
    APPROACH_STEP = 3.0      # mm (believed) per step of the final approach, with a look after each
    FIRST_LOOK_EXTRA = 6.0   # mm higher for the first look where no aim bias has been learned yet
    PRIOR_MARGIN = 3.0       # mm higher for a first look aimed with a learned bias

    def _measure_reliable(self, expect_n: float, tol: float = 8.0):
        """Pad as the eyes see it: trusted only when both eyes see the nail tag (a single view of a 6 mm tag
        can flip) and the height is within `tol` of where the pad was sent (wider before any bias is known)."""
        for look in range(3):
            self._settle(0.08)
            believed = self.planner.pad_unv(self.q)
            e = self.measure_tip()
            if e is None or e.n_views < 2:
                continue
            # the same frames show where the hand-held phone is now: the hand keeps track of it (clearances
            # and paths are planned against it); the estimate is handed back relative to the phone as the hand
            # believed it when it moved, so the aim errors below are the hand's own (servo zero) errors only
            T = getattr(self, "_last_T_phone", None)
            if T is not None:
                self.scene = self.scene.with_phone(T)
                self.planner.scene = self.scene
                e = replace(e, pad_phone=e.pad_phone + (believed - self.planner.pad_unv(self.q)))
            self._believed_at_look = np.asarray(believed, float)
            if abs(e.pad_phone[2] - expect_n) < tol:
                self._set_hand_shift(e.pad_phone - believed, at=believed)
                # where the eyes see the pad vs where the joints say it is (servo zero errors, smooth over the
                # screen): remembered per place, as a person knows how their aim is off
                self._aim_bias.append((float(believed[0]), float(believed[1]), e.pad_phone - believed,
                                       self._presentation_key()))
                del self._aim_bias[:-60]
                return e
        return None

    def _set_hand_shift(self, b, at=None) -> None:
        """Plan the hands' clearance for the tapping hand where the eyes last saw it against the phone (seen -
        believed, phone frame): the phone estimate is off by up to several mm near its bottom edge, and the
        holding hand is placed from it.  at: where (phone frame) it was seen - the lever margin grows from
        there (SC.right_clearance).  None forgets it."""
        sc = copy.copy(self.scene)                  # never change a scene object shared with anyone else
        sc.right_shift = None if b is None else np.asarray(b, float).copy()
        sc.shift_at = None if (b is None or at is None) else np.asarray(at, float).copy()
        self.scene = sc
        self.planner.scene = sc

    def _presentation_key(self) -> Tuple[float, ...]:
        """Which presentation of the phone the hand is aiming at: the aim bias comes from the finger's posture
        (servo zero errors seen through the joints in use), and a re-presented phone is reached with another
        posture, so experience from one presentation is not carried over to the next."""
        return tuple(np.round(np.asarray(getattr(self, "_presented", np.zeros(4)), float), 1))

    def predicted_bias(self, u: float, v: float, radius: float = 25.0) -> Optional[np.ndarray]:
        """Aim bias (seen - commanded pad position, phone frame) expected at (u, v) from the eyes' earlier
        measurements nearby (inverse-distance weighted); None if the hand has no experience there."""
        key = self._presentation_key()
        near = [(math.hypot(bu - u, bv - v), b) for bu, bv, b, k in self._aim_bias if k == key]
        near = sorted([x for x in near if x[0] < radius], key=lambda x: x[0])[:4]
        if not near:
            return None
        w = np.array([1.0 / (d + 2.0) for d, _ in near])
        return (w[:, None] * np.array([b for _, b in near])).sum(0) / w.sum()

    def hover_corrected(self, u: float, v: float, rep: TapReport) -> Tuple[float, float]:
        """Hover over (u, v), then home in with the eyes: aim at the hover height, come down to 4 mm above
        the glass (height corrected with what the eyes measured) and aim again.  Afterwards
        self._dn holds the measured height bias (pad height seen - commanded) for the press."""
        cu, cv = u, v
        self._dn = 0.0
        n0 = HOVER
        prior = None
        if self.visual_servo:
            # first look: where the hand already knows its bias here, hover at a true HOVER height; elsewhere
            # look from higher up (the pad can sit several mm lower than the joints believe)
            prior = self.predicted_bias(u, v)
            if prior is None:
                n0 = HOVER + self.FIRST_LOOK_EXTRA
            else:
                # experience aims the finger sideways, but is trusted only to raise the first look, never to
                # lower it: the bias changes with the posture (another posture can reach a spot 1 cm away),
                # so a stale prior must cost a look, never a touch
                cu, cv = u - float(prior[0]), v - float(prior[1])
                n0 = HOVER + self.PRIOR_MARGIN - min(float(prior[2]), 0.0)
        if not self.goto(cu, cv, n0):
            rep.ok, rep.note = False, "hover unreachable"
            return cu, cv
        if not self.visual_servo:
            return cu, cv
        for stage, n_cmd in enumerate((n0, None)):
            if n_cmd is None:                           # stage 2: down to a true APPROACH height
                n_cmd = self._step_down(cu, cv, rep)
                if n_cmd is None:
                    return cu, cv
            regrips = 0
            k = 0
            while k <= self.max_corr:
                tol = 12.0 if (stage == 0 and k == 0 and prior is None) else 8.0
                est = self._measure_reliable(n_cmd + self._dn, tol)
                if est is None and stage == 0 and k == 0:
                    # not seen from here (the nail tag is foreshortened or hidden at this height): look again
                    # from a little lower and a little higher, as a person shifts the finger to see it
                    # never lower than a look the hand would take without any experience: a bias not yet seen
                    # here could put the pad that much lower
                    floor = HOVER + 1.0 if prior is None else HOVER - min(float(prior[2]), 0.0)
                    for dn_try in (-3.0, 3.0, -5.0):
                        n_try = n_cmd + dn_try
                        if n_try < floor:
                            continue
                        p0 = self.planner.pad_unv(self.q)
                        leg = self.planner.cart(self.q, p0, (cu, cv, n_try), self.planner.cart_time(abs(p0[2] - n_try)))
                        if leg is None:
                            continue
                        self._run(leg)
                        est = self._measure_reliable(n_try, tol)
                        if est is not None:
                            n_cmd = n_try
                            break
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
                        # the learned height bias only ever keeps the finger higher (see the first look)
                        self._dn = min(float(bias[2]), 0.0)
                        rep.note = "aimed from learned bias (fingertip not seen)"
                        # come down the usual way, in steps with a look after each: closer up the nail tag
                        # is usually seen again
                        break
                    return cu, cv
                eu, ev = est.pad_phone[0] - u, est.pad_phone[1] - v
                self._dn = float(est.pad_phone[2] - n_cmd)
                if stage == 1:
                    rep.note = ""                       # seen up close: the aim no longer rests on experience
                rep.hover_error_mm.append(float(math.hypot(eu, ev)))
                if math.hypot(eu, ev) < 0.6 or k == self.max_corr:
                    break
                k += 1
                cu, cv = cu - eu, cv - ev
                if stage == 0:
                    if est.pad_phone[2] < self.APPROACH:
                        # the first look found the pad far lower than meant (near the glass): re-aim from a
                        # true hover height
                        n_cmd = HOVER - self._dn
                    if not self.goto(cu, cv, n_cmd, T=0.15):
                        rep.ok, rep.note = False, "re-aim unreachable"
                        self._release()
                        return cu, cv
                    continue
                # close to the glass a re-aim only goes in a straight line in the same posture: the height bias
                # just measured belongs to this posture, and a new posture can carry the pad several mm lower
                p0 = self.planner.pad_unv(self.q)
                # sideways only: never lower here - a fresh look can move the believed glass by a few mm, and a
                # graze below the skin sensor's detection force is a touch the phone counts but the finger cannot feel
                # (charging seed 0); whatever height is left is taken by the slow, force-guarded press
                n_cmd = max(self.APPROACH - self._dn, float(p0[2]))
                leg = self.planner.cart(self.q, p0, (cu, cv, n_cmd), 0.15)
                if leg is not None:
                    self._run(leg)
                    continue
                # otherwise: lift, change posture up at a true hover height, look again, come down again
                regrips += 1
                if regrips > 2:
                    rep.ok, rep.note = False, "re-aim unreachable"
                    self._release()
                    return cu, cv
                n_cmd = self._regrip_high(cu, cv, rep)
                if n_cmd is None:
                    return cu, cv
                n_cmd = self._step_down(cu, cv, rep)
                if n_cmd is None:
                    return cu, cv
        return cu, cv

    def _regrip_high(self, cu: float, cv: float, rep: TapReport) -> Optional[float]:
        """Lift straight off, change posture at a true hover height (with a margin) over (cu, cv) and measure the
        height bias of the new posture.  Returns the commanded height, or None (rep updated) on failure."""
        lift = self._lift_free() or self._withdraw()
        if lift:
            self._run(lift)
        n_up = HOVER + self.PRIOR_MARGIN - self._dn
        if not self.goto(cu, cv, n_up):
            rep.ok, rep.note = False, "approach unreachable"
            return None
        e = self._measure_reliable(n_up + self._dn, 12.0)
        if e is None:
            rep.ok, rep.note = False, "fingertip not measured reliably"
            return None
        self._dn = float(e.pad_phone[2] - n_up)
        return n_up

    def _step_down(self, cu: float, cv: float, rep: TapReport) -> Optional[float]:
        """Down to a true APPROACH height over (cu, cv) in steps of at most APPROACH_STEP (believed), looking
        again after each: the height bias is not a constant offset (the joints' calibration error also scales
        the motion along the normal), so one long move on the first look's bias can land on the glass.  Every
        leg is a straight line in the current posture; where none exists the hand changes posture up high
        (_regrip_high) and starts again.  Returns the commanded height reached, or None (rep updated)."""
        n_cmd = self.APPROACH - self._dn
        p0 = self.planner.pad_unv(self.q)
        regrips = 0
        while True:
            final = p0[2] - n_cmd <= self.APPROACH_STEP + 0.5
            n_step = n_cmd if final else p0[2] - self.APPROACH_STEP
            leg = self.planner.cart(self.q, p0, (cu, cv, n_step), self.planner.cart_time(abs(p0[2] - n_step)))
            if leg is None and self.scene.lever_err != 0.0:
                # the lever margin grows as the hand comes down beside the holding fingers (the tucked thumb
                # over the right edge): the leg with the plain 3 mm margin, as goto does
                with self._plain_margin():
                    leg = self.planner.cart(self.q, p0, (cu, cv, n_step),
                                            self.planner.cart_time(abs(p0[2] - n_step)))
            if leg is None:
                regrips += 1
                if regrips > 2 or self._regrip_high(cu, cv, rep) is None:
                    if rep.ok:
                        rep.ok, rep.note = False, "approach unreachable"
                    return None
                n_cmd = self.APPROACH - self._dn
                p0 = self.planner.pad_unv(self.q)
                continue
            self._run(leg)
            if final:
                return n_cmd
            e = self._measure_reliable(n_step + self._dn, 6.0)
            if e is not None:
                self._dn = float(e.pad_phone[2] - n_step)
            n_cmd = self.APPROACH - self._dn
            p0 = self.planner.pad_unv(self.q)

    def _brace(self, dur: float) -> None:
        """Tell the holding hand a touch is coming (people stiffen the holding hand just before a tap)."""
        f = getattr(self.robot, "brace", None)
        t = getattr(self.robot, "t", None)
        if f is not None and t is not None:
            # the touch is expected a lead time from now (the press takes that long at least): the holding hand
            # stiffens from now, i.e. ahead of the touch, as people do
            lead = float(getattr(getattr(getattr(self.robot, "hold", None), "p", None), "brace_lead_s", 0.35))
            # and grips harder for this touch: where it lands and which way it drags (motion/grip)
            load = getattr(self, "_touch_load", None)
            try:
                f(t + lead, t + max(dur, lead), load)
            except TypeError:                         # a robot without grip control
                f(t + lead, t + max(dur, lead))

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
        # the finger will be sent where the eyes' experience says it lands on (u, v): judge the reach there (a
        # 6 mm learned bias once put the believed aim at the top of the screen out of the arm's reach)
        pb = self.predicted_bias(u, v)
        if pb is not None:
            u, v = u - float(pb[0]), v - float(pb[1])
        ok_here, comfy_here = self._press_fit(u, v)
        if comfy_here:
            return
        mm = MM.for_scene(self.scene)
        T_meas = self.scene.phone_world()
        T_unpresented = T_meas @ np.linalg.inv(self._presentation_delta(cur))
        # this session's hold may sit the phone well off the usual hold (the arm lower by a few degrees: 24 mm
        # lower and farther once, the screen's far corner out of the finger's reach): first offer to bring the
        # phone back to where it is usually held, as a person lifts a phone that has sunk, alone and with the
        # presentation learned for the cell
        back = self._hold_back(T_meas, cur)
        near = [np.array(c) for c in MM.PRESENT_CANDIDATES[:12]]
        cands = ([back, back + mm.presentation(u, v)] + [back + c for c in near] if back is not None else []) \
            + [mm.presentation(u, v)] + [np.zeros(4)] + [np.array(c) for c in MM.PRESENT_CANDIDATES[:40]]
        saved = self.planner.scene
        c_ok = None
        try:
            for c in cands:
                if np.max(np.abs(c - cur)) < 0.5:
                    continue
                self.planner.scene = self.scene.with_phone(T_unpresented @ self._presentation_delta(c))
                ok, comfy = self._press_fit(u, v)
                if comfy:
                    break
                if ok and c_ok is None:
                    c_ok = c
            else:
                # nothing comfortable: present only if the press cannot be made where the phone is
                if ok_here or c_ok is None:
                    return
                c = c_ok
        finally:
            self.planner.scene = saved
        if not self._clear_for_presentation(T_unpresented, cur, c):
            return
        f(c, 0.6)
        self._prior_presented(cur, c)
        self._settle(0.7)
        if self.update_phone():
            self._presented = c
            return
        # the eyes lost the phone (tags out of view): bring it back where it was
        f(cur, 0.6)
        self._prior_presented(c, cur)
        self._settle(0.7)
        self.update_phone()

    HOLD_BACK_MAX = (8.0, 8.0, 15.0, 10.0)   # deg: shoulder yaw, pitch, wrist flex, dev the hold may be brought back by

    def _hold_back(self, T_meas: np.ndarray, cur) -> Optional[np.ndarray]:
        """The presentation offset that brings the phone, as the eyes see it now, back to the usual hold (the
        nominal scene): the holding-joint offsets that best explain the seen deviation (the workcell model's
        phone motion per degree of each joint, least squares in mm with 100 mm per radian), undone.  None when
        the phone is already within 3 mm / 1.5 deg of it."""
        def twist(D):
            R = D[:3, :3]
            w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            return np.r_[D[:3, 3], 100.0 * w]
        T0 = SC.build_scene().phone_world()
        e = twist(np.linalg.inv(T0) @ T_meas)
        if np.linalg.norm(e[:3]) < 3.0 and np.linalg.norm(e[3:]) < 100.0 * math.radians(1.5):
            return None
        J = np.column_stack([twist(self._presentation_delta(np.eye(4)[k])) for k in range(4)])
        q4, *_ = np.linalg.lstsq(J, e, rcond=None)
        lim = np.asarray(self.HOLD_BACK_MAX, float)
        return np.clip(np.asarray(cur, float) - q4, -lim, lim)

    def _press_fit(self, u: float, v: float) -> Tuple[bool, bool]:
        """(the press posture at (u, v) exists - and the hover over it, the finger must come down from there -,
        and it keeps HANDS_COMFORT mm more than the planning margin from the holding hand).  A posture only just
        inside the margin is lost as soon as the hand-held phone sways a little, so a person would rather have
        the phone tilted toward the finger."""
        # as deep as the guarded press may look for the glass, and as low as the hover may be sent, each with
        # 2 mm for the height bias the eyes will measure there (the joints may believe the pad higher than it is)
        r = self.planner.ik(u, v, -PRESS_DEPTH - 2.0)
        if not r.ok or not self.planner.ik(u, v, HOVER - 2.0, r.q).ok:
            return False, False
        c = SC.right_clearance(self.planner.scene, r.q, hands_margin=SC.HANDS_MARGIN + SC.HANDS_COMFORT)
        return True, bool(np.max(np.asarray(c, float)) <= 0.05)

    def _presentation_clear(self, q: np.ndarray, T_unpresented: np.ndarray, cur, c) -> bool:
        """The glass moves when the holding hand presents the phone: the finger held where it is must stay
        >= 10 mm above it, and the fist clear of it, all the way through the motion."""
        cur, c = np.asarray(cur, float), np.asarray(c, float)
        tol = np.maximum(0.5, np.array(SC.right_clearance(self.scene, q), float) + 0.05)   # do not get worse
        for s in np.linspace(0.0, 1.0, 7):
            sc = self.scene.with_phone(T_unpresented @ self._presentation_delta(cur + (c - cur) * s))
            p, _ = SC.right_index_fk(sc, q)
            Ti = np.linalg.inv(sc.phone_world())
            pu, pv, pn = Ti[:3, :3] @ p + Ti[:3, 3]
            Wp, Hp, _ = P.PHONE.body
            if abs(pu) < Wp / 2 + 15 and abs(pv) < Hp / 2 + 15 and pn < HOVER + 2.0:
                return False
            if np.any(np.array(SC.right_clearance(sc, q)) > tol):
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

    @_engaged
    def tap(self, u: float, v: float, hold: float = 0.05) -> TapReport:
        rep = TapReport((u, v))
        self._dn = 0.0
        self._touch_load = ("tap", float(u), float(v))     # what the holding hand braces its grip for
        try:
            with _ContactWatch(self.robot) as cw:
                self._tap(u, v, hold, rep)
        finally:
            self._dn = 0.0
        rep.contacts, rep.peak_force_n = cw.n, round(cw.peak, 2)
        if cw.f is not None and rep.ok and cw.n != 1:
            # the finger felt the glass more than once: the phone may have seen a double tap
            rep.ok = False
            rep.note = (rep.note + "; " if rep.note else "") + f"{cw.n} contacts felt (expected 1)"
        return rep

    def _press_depth(self, rep: TapReport) -> float:
        """How far past the expected glass the guarded press may look for it: farther when the last look at the
        fingertip failed (the height bias the press relies on is then an older one)."""
        stale = rep.note and ("not measured reliably" in rep.note or "learned bias" in rep.note)
        return PRESS_DEPTH + (2.5 if stale else 0.0)

    def _press_planned(self, cu: float, cv: float, depth: float):
        """The guarded press from the hover, or from a posture change in place when the straight press does not
        exist from it; None where neither does."""
        felt = self._press(cu, cv, depth)
        if felt is None:
            plan = self._repose_for_press(cu, cv, depth)
            if plan is not None:
                felt = self._press(cu, cv, depth, plan=plan)
        return felt

    def _tap(self, u: float, v: float, hold: float, rep: TapReport) -> TapReport:
        # look at the phone first: while the person was reading it may have wandered a centimetre in the hand
        # (from here on the holding hand keeps it steadier: the skill runs engaged)
        self.update_phone()
        self._present_for(u, v)
        pb = self.predicted_bias(u, v)                  # where this hand was seen against the phone near here
        if pb is not None:
            self._set_hand_shift(pb, at=(u, v, 0.0))
        self._brace(1.0)                                # aiming: the holding hand already steadies
        try:
            with self._guarded():
                cu, cv = self.hover_corrected(u, v, rep)
        except _Touched:
            # the glass came sooner than the eyes had it: the finger is on it now - where it meant to tap, that
            # is the tap (rest and lift as usual); elsewhere, lift off and report (never touch twice)
            off = self._touched_off(u, v)
            near = off <= self.TOUCH_ACCEPT_MM
            if near:
                self._brace(hold + 0.6)
                self._dwell(hold)
            ok = self._release()
            rep.ok = near and ok
            rep.note = ("touched on the approach, taken as the tap" if near else
                        f"touched the glass on the approach {off:.1f} mm off target") + ("" if ok else "; lift-off failed")
            return rep
        if not rep.ok:
            return rep
        self._brace(0.2 + hold + 0.12)
        depth = self._press_depth(rep)
        felt = self._press_planned(cu, cv, depth)
        if felt is None and self.scene.lever_err != 0.0:
            with self._plain_margin():                  # (beside the holding fingers: see goto)
                felt = self._press_planned(cu, cv, depth)
        if felt is None:
            rep.ok, rep.note = False, "press unreachable"
            return rep
        if not felt and getattr(self.robot, "pad_force", None) is not None:
            # nothing felt at the bottom: look - if the eyes see the pad still above the glass (the joints'
            # error also scales the motion, so the press can stop short), press on by what is left, once
            e = self.measure_tip()
            b = self.planner.pad_unv(self.q)
            if e is not None and e.n_views >= 2 and 0.0 < e.pad_phone[2] < 3.0:
                self._dn = float(e.pad_phone[2] - b[2])
                felt = bool(self._press(cu, cv, depth))
        if not felt:
            # nothing under the finger where the glass should be: back off and report, do not dwell there
            self._release()
            rep.ok, rep.note = False, "glass not felt"
            return rep
        self._dwell(hold)
        if not self._release():
            rep.ok, rep.note = False, "lift-off failed"
        return rep

    TOUCH_ACCEPT_MM = 2.0   # a touch met on the approach this near the target (as the eyes last placed the pad) is the tap

    def _touched_off(self, u: float, v: float) -> float:
        """The finger stopped on the glass on its approach (_Touched): brace, and how far from (u, v) it is, as
        the eyes last saw the pad against where the joints put it (the hand shift)."""
        self._brace(0.6)
        p = self.planner.pad_unv(self.q)
        self._n_contact = float(p[2])
        b = self.scene.right_shift if self.scene.right_shift is not None else np.zeros(3)
        return float(math.hypot(p[0] + b[0] - u, p[1] + b[1] - v))

    def long_press(self, u: float, v: float, hold: float = 0.8) -> TapReport:
        return self.tap(u, v, hold)

    @_engaged
    def swipe(self, u0: float, v0: float, u1: float, v1: float, T: float = 0.35) -> TapReport:
        self._dn = 0.0
        self._touch_load = ("swipe", float(u0), float(v0), float(u1), float(v1))
        try:
            with _ContactWatch(self.robot) as cw:
                rep = self._swipe(u0, v0, u1, v1, T)
        finally:
            self._dn = 0.0
        rep.contacts, rep.peak_force_n = cw.n, round(cw.peak, 2)
        if cw.f is not None and rep.ok and cw.n != 1:
            # a stroke is one touch from start to end: a break in it is two gestures to the phone
            rep.ok = False
            rep.note = (rep.note + "; " if rep.note else "") + f"{cw.n} contacts felt (expected 1)"
        return rep

    def _swipe(self, u0: float, v0: float, u1: float, v1: float, T: float) -> TapReport:
        rep = TapReport((u0, v0))
        self.update_phone()                             # where the phone is now (see _tap)
        self._present_for(u0, v0)
        pb = self.predicted_bias(u0, v0)
        if pb is not None:
            self._set_hand_shift(pb, at=(u0, v0, 0.0))
        touched = False
        try:
            with self._guarded():
                cu, cv = self.hover_corrected(u0, v0, rep)
        except _Touched:
            # on the glass sooner than expected (see _tap): near the start of the stroke, stroke from here
            off = self._touched_off(u0, v0)
            if off > self.TOUCH_ACCEPT_MM:
                ok = self._release()
                rep.ok, rep.note = False, f"touched the glass on the approach {off:.1f} mm off the start"
                return rep
            touched, rep.ok, rep.note = True, True, "touched on the approach, stroked from there"
            p = self.planner.pad_unv(self.q)
            b = self.scene.right_shift if self.scene.right_shift is not None else np.zeros(3)
            cu, cv = float(p[0]), float(p[1])
            u0, v0 = cu + float(b[0]), cv + float(b[1])  # where the stroke starts, as the eyes would see it
            self._n_contact = float(p[2])
        du, dv = cu - u0, cv - v0                       # keep the measured correction along the stroke
        self._brace(0.2 + T + 0.15)
        depth = self._press_depth(rep)
        felt = True if touched else (self._press_planned(cu, cv, depth) if rep.ok else None)
        if felt is None and rep.ok and self.scene.lever_err != 0.0:
            with self._plain_margin():
                felt = self._press_planned(cu, cv, depth)
        if felt is None and rep.ok:
            rep.note = "press unreachable"
        if felt is None:
            rep.ok = False
            return rep
        if not felt:
            self._release()
            rep.ok, rep.note = False, "glass not felt"
            return rep
        p_c = self.planner.pad_unv(self.q)            # the depth at which the glass was felt
        stroke = self.planner.cart(self.q, p_c, (u1 + du, v1 + dv, p_c[2]), T)
        if stroke is None:
            rep.ok, rep.note = False, "stroke unreachable"
        else:
            self._flick(p_c, (u1 + du, v1 + dv), T)
        if not self._release():                         # clear the glass for sure, whatever the height bias
            rep.ok, rep.note = False, "lift-off failed"
        return rep

    F_SWIPE = (0.2, 0.7)    # N: band the stroke force is trimmed toward (aim 0.45 N; stick-slip of the pad on the glass
                            # adds peaks: a person's light swipe is ~0.3-1 N)
    PAD_K_N_MM = 1.6        # fingertip pad contact stiffness (cast magnetic silicone pad, model/tactile.py), for the trim

    def _stroke(self, nominal: List[np.ndarray], p0, p1_uv) -> None:
        """Run a stroke on the glass keeping the pad force in F_SWIPE with the fingertip skin sensor (the glass is not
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
                r = self.planner.ik_near(u, v, n + dz, q)
                qn = r.q if r is not None else qn
            self.robot.command(qn)
            self.robot.step(self.dt)
            q = qn
            f = force()
            if f < lo_f:
                dz = max(-2.0, dz - 0.08)
            elif f > hi_f:
                dz = min(0.8, dz + 0.08)
        self.q = q

    FLICK_OVER = 8.0        # mm the finger travels on past the stroke's end, in the air
    FLICK_LIFT = (6.0, 2.0)  # the pad starts rising this many mm before the end and is this high at the end

    def _flick(self, p0, p1_uv, T: float) -> None:
        """A swipe as a person makes it: the finger speeds up along the glass and leaves it while still moving
        (it does not stop on the glass and then lift: on a real phone a stroke that comes to rest reads as a
        hold - at the bottom edge, the app switcher instead of home).  Path: s(tau) = L' tau^2 (2 - tau) over
        L' = stroke + FLICK_OVER, which ends at the mean speed; the pad rises from FLICK_LIFT[0] mm before the
        end so that it is FLICK_LIFT[1] mm up at the end, and goes on rising in the air.  While on the glass the
        pad force is kept in F_SWIPE with the fingertip skin sensor (depth trimmed along the normal)."""
        force = getattr(self.robot, "pad_force", None)
        p0 = np.asarray(p0, float)
        d = np.array([p1_uv[0] - p0[0], p1_uv[1] - p0[1]])
        L = float(np.hypot(*d))
        if L < 1e-6:
            return
        e = d / L
        Lt = L + self.FLICK_OVER
        n_end = max(2, int(round(T * Lt / L / self.dt)))
        lo_f, hi_f = self.F_SWIPE
        rise0, h_end = self.FLICK_LIFT
        # no faster than the servos can follow (as every planned move, see _retime): a stroke commanded faster
        # trails ~15 mm behind its command and bounces on the glass
        qs, qq = [np.asarray(self.q, float)], self.q
        for i in range(1, n_end + 1):
            tau = i / n_end
            s_ = Lt * tau * tau * (2.0 - tau)
            lift = 0.0 if s_ < L - rise0 else h_end * (s_ - (L - rise0)) / rise0
            r = self.planner.ik_near(*(p0[:2] + e * s_), p0[2] + lift, qq)
            if r is None:
                break
            qq = r.q
            qs.append(np.asarray(qq, float))
        if len(qs) > 2:
            stretch = (len(self._retime(qs)) - 1) / (len(qs) - 1)
            if stretch > 1.0:
                n_end = int(math.ceil(n_end * stretch))
        dz, q = 0.0, self.q
        for i in range(1, n_end + 1):
            tau = i / n_end
            s_ = Lt * tau * tau * (2.0 - tau)
            lift = 0.0 if s_ < L - rise0 else h_end * (s_ - (L - rise0)) / rise0
            u, v = p0[:2] + e * s_
            r = self.planner.ik_near(u, v, p0[2] + dz + lift, q)
            if r is None:
                break
            q = r.q
            self.robot.command(q)
            self.robot.step(self.dt)
            if force is not None and s_ < L - rise0:
                # proportional depth trim toward the middle of F_SWIPE (pad ~1.6 N/mm: half the error per step).  Its
                # range must cover the glass's tilt error over the stroke: the phone estimate's ~1 deg tilt is
                # ~1 mm over a 60 mm stroke, and a 0.8 mm cap once let the force run up to 10 N
                f = force()
                f_mid = 0.5 * (lo_f + hi_f)
                dz = float(np.clip(dz + np.clip(0.5 * (f - f_mid) / self.PAD_K_N_MM, -0.12, 0.3), -3.0, 4.0))
        self.q = q
        self._n_contact = float(p0[2] + dz)

    def tap_native(self, x: float, y: float) -> TapReport:
        u, v = TR.native_px_to_mm(x, y)
        return self.tap(u, v)

    # ------------------------------------------------------------------ charging cable (pinch grasp)
    def _head_line(self, q4: np.ndarray, p0, p1, axis, phi: float, T: float,
                   axis_dead: Optional[float] = None, tol_mm: float = 0.5) -> Optional[List[np.ndarray]]:
        """Straight line of the cable head face p0 -> p1 (world) with its axis along `axis`."""
        from ..model import charger as CH
        k = max(2, int(round(T / self.dt)))
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        # the head's axis kept as in the grasp (axis_dead 0: exactly - within a slack the solution wanders and
        # takes the grip point mm off the line); if there is no such line, with the default slack
        for dead in ([axis_dead, None] if axis_dead is not None else [None]):
            out, q = [], np.asarray(q4, float)
            for i in range(1, k + 1):
                s_ = i / k
                b = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
                r = CH.solve_head(self.scene, p0 + (p1 - p0) * b, axis, phi=phi, seeds=[q], left_pts=self._left_pts(),
                                  axis_dead=dead, tol_mm=tol_mm)
                if not r.ok or np.max(np.abs(r.q4 - q)) > 8.0:
                    out = None
                    break
                q = r.q4
                out.append(np.r_[q, CH.PINCH_INDEX])
            if out is not None:
                return out
        return None

    def _left_pts(self):
        from ..model import charger as CH
        key = id(self.scene)
        if getattr(self, "_lp_key", None) != key:
            self._lp, self._lp_key = CH.left_hand_points(self.scene), key
        return self._lp

    def _swept_clear(self, traj: List[np.ndarray]) -> bool:
        from ..model import charger as CH
        L = self._left_pts()
        return all(float(np.max(CH.clearance_pen(self.scene, q[:4], L))) <= 0.5 for q in traj)   # every waypoint

    def _joint_to(self, q7: np.ndarray) -> bool:
        """Joint-space move with the pinch hand, via a posture in between if the direct sweep is not clear."""
        traj = self.planner.move(self.q, q7, self.planner.travel_time(self.q, q7, 90.0))
        if self._swept_clear(traj):
            self._run(traj)
            return True
        # via a posture between the two with the shoulder lifted, or (the pitch range ends 22.5 deg up, so a
        # lift from a raised arm is short) lowered or swung sideways
        via = 0.5 * (np.asarray(self.q) + q7)
        lo, hi = SC.right_index_limits()
        tried = []
        for dp, dy in ((12.0, 0.0), (22.0, 0.0), (-12.0, 0.0), (0.0, 12.0), (0.0, -12.0), (12.0, 12.0),
                       (12.0, -12.0), (-22.0, 0.0)):
            v = via.copy()
            v[0] += dy
            v[1] += dp
            v[:2] = np.clip(v[:2], lo[:2] + 0.5, hi[:2] - 0.5)
            if any(np.max(np.abs(v - t)) < 3.0 for t in tried):
                continue
            tried.append(v)
            a = self.planner.move(self.q, v, self.planner.travel_time(self.q, v, 90.0))
            b = self.planner.move(v, q7, self.planner.travel_time(v, q7, 90.0))
            if self._swept_clear(a) and self._swept_clear(b):
                self._run(a + b)
                return True
        # as a person does when the straight swing would brush the other hand: lift away from where the hand
        # is, swing across lifted, and come down onto the goal (three legs; with the phone held close to the palm the
        # port is close to the holding hand, and a cable carried from it to the dock needs this)
        q0 = np.asarray(self.q, float)
        q1 = np.asarray(q7, float)
        for dp, dy in ((15.0, 0.0), (25.0, 0.0), (15.0, 12.0), (15.0, -12.0), (25.0, 12.0), (25.0, -12.0),
                       (-15.0, 0.0), (0.0, 20.0), (0.0, -20.0)):
            u0, u1 = q0.copy(), q1.copy()
            for u in (u0, u1):
                u[0] += dy
                u[1] += dp
                u[:2] = np.clip(u[:2], lo[:2] + 0.5, hi[:2] - 0.5)
            legs = [self.planner.move(a_, b_, self.planner.travel_time(a_, b_, 90.0))
                    for a_, b_ in ((q0, u0), (u0, u1), (u1, q1))]
            if all(self._swept_clear(l) for l in legs):
                self._run(legs[0] + legs[1] + legs[2])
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

    def _glance_port(self) -> None:
        """Before the hand takes up the cable: hover the free fingertip over the bottom of the screen, next to
        the port, and see where it really is against the phone (both in the same frames, as for a tap).  The
        difference to where the joints and the phone estimate put it is the hand-to-phone error there: mostly
        the phone pose seen from the eyes, whose error grows toward the bottom edge, plus the arm's own aim
        error.  The port targets are shifted by it (self._port_b, phone frame)."""
        self._port_b = np.zeros(3)
        self._port_seen = False
        n = HOVER + 4.0
        for u, v in ((0.0, -P.PHONE.screen[1] / 2 + 6.0), (8.0, -P.PHONE.screen[1] / 2 + 10.0),
                     (-8.0, -P.PHONE.screen[1] / 2 + 10.0)):
            if not self.goto(u, v, n):
                continue
            e = self._measure_reliable(n, 12.0)
            if e is None:
                continue
            # seen - believed, both relative to the phone as it is believed now (_measure_reliable refreshed it)
            self._port_b = np.asarray(e.pad_phone, float) - self._believed_at_look
            self._port_seen = True
            break
        self.park()

    def _port_targets(self):
        """(pre, seat, axis) of the port as the hand must aim for it: the phone estimate, corrected by the
        hand-to-phone error the eyes measured next to it (_glance_port)."""
        from ..model import charger as CH
        pre, seat, ax = CH.plug_approach(self.scene)
        d = -self.scene.phone_world()[:3, :3] @ getattr(self, "_port_b", np.zeros(3))
        return pre + d, seat + d, ax

    def _grasp_reach(self, pre, seat, ax, rep: TapReport, what: str) -> bool:
        """Bring the open pinch onto a cable head lying at a known place (face at `seat`, axis `ax`: its dock,
        or the port it is on): solve the closing posture first with the grasp angle free and the head's axis
        met exactly (the sleeve's flag must end up between the pads), then come in along the head's axis from
        `pre` in that grasp.  The grasp angle is kept (self._grasp_phi): it is how the head sits in the hand
        until it is let go."""
        from ..model import charger as CH
        q0 = np.asarray(self.q)[:4]
        close = None
        for ph in dict.fromkeys((float(self._grasp_phi), float(CH.DOCK_PHI))):
            c = CH.solve_head(self.scene, seat, ax, phi=None, seeds=[q0], left_pts=self._left_pts(), axis_dead=0.0,
                              phi_seed=ph, axis_tol=1.0)
            if c.ok:
                close = c
                break
            close = close or c
        if not close.ok:
            # no exact closing posture from here: close with the axis free within the usual slack (the flag
            # then lies ~2 mm off the pads' centre, still between them) rather than not at all
            c = CH.solve_head(self.scene, seat, ax, phi=CH.DOCK_PHI, seeds=[q0], left_pts=self._left_pts())
            if not c.ok:
                rep.ok, rep.note = False, (f"{what} unreachable (no closing posture: {close.pos_err:.1f} mm, "
                                           f"{close.axis_err_deg:.1f} deg, clearance {close.clear_pen:.1f} mm)")
                return False
            close = c
            self._line_dead = None
        else:
            self._line_dead = 0.0                       # lines in and out keep the head's axis exactly
        phi = float(close.phi)
        g = CH.solve_head(self.scene, pre, ax, phi=phi, seeds=[close.q4, q0], left_pts=self._left_pts())
        if not g.ok:
            rep.ok, rep.note = False, f"{what} unreachable (no approach posture)"
            return False
        if not self._joint_to(np.r_[g.q4, CH.PINCH_INDEX]):
            rep.ok, rep.note = False, (f"{what} unreachable (no clear move from "
                                       f"{np.round(np.asarray(self.q), 1).tolist()})")
            return False
        leg = self._head_line(self.q[:4], pre, seat, ax, phi, 0.5, axis_dead=self._line_dead)
        if leg is None:
            rep.ok, rep.note = False, f"{what} path unreachable"
            return False
        self._run(leg)
        self._grasp_phi = phi
        return True

    PINCH_TRIES = 3
    # aim shifts of the re-tries after the pinch closed on nothing, round the first aim: the pads hold the sleeve
    # within 2.5 mm along their faces, so a first try misses when the aim is 2.5+ mm off (seen: 2.7-5 mm, the
    # phone estimate at the port); 8 directions at 2 mm, then 8 at 4 mm between them, leave at most ~2 mm
    # from anywhere within 5 mm (as a person feels about for the plug, nearer first)
    FUMBLE = tuple((r * math.cos(math.radians(a + off)), r * math.sin(math.radians(a + off)))
                   for r, off in ((2.0, 0.0), (4.0, 22.5)) for a in range(0, 360, 45))

    def _holding(self) -> bool:
        f = getattr(self.robot, "pinch_holding", None)
        return True if f is None else bool(f())

    def _lift_sunk_phone(self) -> bool:
        """The port is out of the pinch's reach because the phone has sunk in the hand (over a day the hold
        drifts: once 40 mm lower and nearer, the arm's last joint at its limit): bring the phone back to the
        usual hold, as a person lifts the phone toward the cable in their other hand (_hold_back), if the
        right hand is clear of the moving phone.  True if the phone was moved (and seen again)."""
        f = getattr(self.robot, "present", None)
        if f is None:
            return False
        cur = np.asarray(getattr(self, "_presented", np.zeros(4)), float)
        T_meas = self.scene.phone_world()
        back = self._hold_back(T_meas, cur)
        if back is None or np.max(np.abs(back - cur)) < 0.5:
            return False
        T_unpresented = T_meas @ np.linalg.inv(self._presentation_delta(cur))
        if not self._presentation_clear(self.q, T_unpresented, cur, back):
            return False
        f(back, 0.6)
        self._prior_presented(cur, back)
        self._settle(0.7)
        self._presented = back
        self.update_phone()
        return True

    def _unpresent(self) -> None:
        """Charging needs the phone in its everyday hold: undo any presentation made for a tap."""
        f = getattr(self.robot, "present", None)
        cur = np.asarray(getattr(self, "_presented", np.zeros(4)), float)
        if f is None or not np.any(np.abs(cur) > 0.5):
            return
        f(np.zeros(4), 0.6)
        self._settle(0.7)
        self._presented = np.zeros(4)
        self.update_phone()

    @_engaged
    def plug_charger(self) -> TapReport:
        """Pick the magnetic cable from its dock and snap it onto the phone's port, like a person does."""
        from ..model import charger as CH
        rep = TapReport((0.0, -P.PHONE.body[1] / 2))
        self.park()
        self._unpresent()
        self._glance_port()
        if not self._dock_pick(rep):
            self._finish_pinch()
            return rep
        self.update_phone()
        self._brace(4.0)
        pre, seat, ax = self._port_targets()
        g = self._head_goal(pre, ax, self._grasp_phi)
        if not g.ok and self._lift_sunk_phone():
            # the phone had sunk in the hand (the hold drifts over a day): brought back to the usual hold, aim again
            pre, seat, ax = self._port_targets()
            g = self._head_goal(pre, ax, self._grasp_phi)
        if not g.ok or not self._joint_to(np.r_[g.q4, CH.PINCH_INDEX]):
            rep.ok, rep.note = False, "port approach unreachable"
            return self._give_back(rep)
        # one more look at the phone (it is hand-held and moves), then straight in along the port axis
        self.update_phone()
        pre, seat, ax = self._port_targets()
        leg = self._head_line(self.q[:4], pre, seat + 0.5 * ax, ax, self._grasp_phi, 0.6, axis_dead=self._line_dead)
        if leg is None:
            rep.ok, rep.note = False, "insertion path unreachable"
            return self._give_back(rep)
        for k in range(self.PINCH_TRIES):
            self._run(leg)
            self._settle(0.2)
            cur = seat + 0.5 * ax                               # where the insertion stroke ended
            if self._lost_head():
                return self._slipped(rep, pre, seat, ax)
            caught = self._magnet_caught(cur, ax)
            if self._lost_head():                               # the head may slide out as it is pushed home
                return self._slipped(rep, pre, seat, ax)
            if caught:
                break
            cur = cur - self._tug_drawn * ax                    # where the tug test left the head
            # not on: feel for it, sliding the face over the port until the magnet clicks
            hit = self._feel_for_port(cur, seat, ax)
            caught = hit is not None and self._magnet_caught(hit, ax)
            if self._lost_head():
                return self._slipped(rep, pre, seat, ax)
            if caught:
                cur = hit
                break
            cur = self._head_cur
            # the magnet did not take it: draw the head back out along the port, look again and try again
            here = cur
            back = self._head_line(self.q[:4], here, pre, ax, self._grasp_phi, 0.4, axis_dead=self._line_dead)
            if back is not None:
                self._run(back)
            self.update_phone()
            pre, seat, ax = self._port_targets()
            leg = self._head_line(self.q[:4], pre, seat + 0.5 * ax, ax, self._grasp_phi, 0.6, axis_dead=self._line_dead)
            if leg is None or k == self.PINCH_TRIES - 1:
                # never let go of a cable that is not on the phone: it goes back in its dock
                rep.ok, rep.note = False, "magnet did not catch"
                return self._give_back(rep)
        # remember where the head went on, against where the eyes put the port (in the phone's frame, across
        # the port axis): the eyes' error at the port is mostly the same the next time they look at it, so
        # unplugging aims there, as a person reaches for the plug where they put it
        R = self.scene.phone_world()[:3, :3]
        off = cur - seat
        self._head_off = R.T @ (off - ax * float(off @ ax))
        self._set_thumb(CH.RELEASE_THUMB)                         # let go: the magnet keeps it
        back = self._head_line(self.q[:4], cur, pre + (cur - seat), ax, self._grasp_phi, 0.4, axis_dead=self._line_dead)
        if back is not None:
            self._run(back)
        self._finish_pinch()
        return rep

    TUG_STEP_MM = 0.3       # draw-back per step of the tug test
    TUG_MAX_MM = 6.0        # longest draw-back: the stroke may have pushed on past where the magnet took the head
    TUG_N = 0.4             # felt pull that means the magnet holds the head

    SEARCH_R = (4.5, 3.0)   # half-widths of the feel-for-it search over the port: along the bottom edge, across it
    SEARCH_PITCH = 2.4      # mm per turn of the spiral: under twice the 1.5 mm capture radius, so no gaps
    SEARCH_STEP = 0.6       # mm per move, a felt-for click checked after each
    SLIDE_MM_S = 15.0       # sliding speed (a person's slow fiddling)

    def _feel_for_port(self, cur: np.ndarray, seat: np.ndarray, ax: np.ndarray) -> Optional[np.ndarray]:
        """Search by feel, as a person finds a magnetic plug without looking closely: hold the face just short
        of the port and slide it round an outward spiral over the port until the magnet clicks (felt through
        the pinch: the thumb servo's load transient).  Returns where the head was when the click came (its
        believed position), or None; self._head_cur is where the head was left."""
        self._head_cur = np.asarray(cur, float)
        felt = getattr(self.robot, "pinch_felt_snap", None)
        if felt is None:
            return None
        felt()                                                  # forget anything earlier
        e1 = self.scene.phone_world()[:3, 0]
        e1 = e1 - ax * (e1 @ ax)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        h0 = np.asarray(seat, float) - 0.5 * ax                 # face 0.5 mm short of the tip
        pts = [h0]
        th, squash = 0.0, self.SEARCH_R[1] / self.SEARCH_R[0]
        while True:
            rho = 0.6 + self.SEARCH_PITCH * th / (2 * math.pi)
            if rho > self.SEARCH_R[0]:
                break
            pts.append(h0 + rho * (math.cos(th) * e1 + squash * math.sin(th) * e2))
            th += self.SEARCH_STEP / rho
        a = self._head_cur
        for b in pts:
            T = max(0.04, float(np.linalg.norm(b - a)) / self.SLIDE_MM_S)
            seg = self._head_line(self.q[:4], a, b, ax, self._grasp_phi, T, axis_dead=self._line_dead)
            if seg is None:
                continue
            self._run(seg)
            a = b
            self._head_cur = a
            if felt():
                return a
        return None

    def _magnet_caught(self, start: np.ndarray, ax: np.ndarray) -> bool:
        """Tug test, as a person feels the magnetic plug hold: with the pinch still closed draw the head back
        along the port a little at a time until the pinch feels the magnet pulling (it took the head somewhere
        along the stroke, and the stroke may have pushed on past that point - the head slides in the soft pads),
        then push it home again.  The pull grows from 0 to the 3 N break-away over 2 mm of draw-back, so the
        first step that feels >= TUG_N is at most ~0.6 mm behind the catch point: far from pulling it off.
        Nothing felt over the whole draw: it is not on.  Without a pull sensor the hand trusts the insertion."""
        from ..model import charger as CH
        f = getattr(self.robot, "pinch_pull_n", None)
        if f is None:
            return True
        start = np.asarray(start, float)              # where the head is now (end of the insertion stroke)
        drawn, felt = 0.0, 0.0
        self._tug_drawn = 0.0
        while drawn < self.TUG_MAX_MM - 1e-6:
            nxt = min(drawn + self.TUG_STEP_MM, self.TUG_MAX_MM)
            seg = self._head_line(self.q[:4], start - drawn * ax, start - nxt * ax, ax, self._grasp_phi, 0.06, axis_dead=self._line_dead)
            if seg is None:
                break
            self._run(seg)
            self._settle(0.04)
            drawn = nxt
            felt = f()
            if felt >= self.TUG_N:
                break
        self._tug_drawn = drawn
        if felt < self.TUG_N:
            return False
        self._tug_drawn = 0.0
        home = self._head_line(self.q[:4], start - drawn * ax, start, ax, self._grasp_phi, 0.2, axis_dead=self._line_dead)
        if home is not None:
            self._run(home)
        return True

    @_engaged
    def unplug_charger(self) -> TapReport:
        """Pinch the cable head on the phone, pull it off along the port axis and put it back in the dock.
        The port is aimed at with the hand-to-phone error the eyes measured next to it (_glance_port); the pinch
        is checked by feel (thumb servo), and a miss is retried from a fresh look at the phone with the aim
        shifted round the first one (2 mm, then 4 mm), as a person feels about for the plug."""
        from ..model import charger as CH
        rep = TapReport((0.0, -P.PHONE.body[1] / 2))
        self.park()
        self._unpresent()
        self._glance_port()
        self._brace(4.0)
        held = False
        lifted = False
        for k in range(1 + len(self.FUMBLE)):
            self.update_phone()
            pre, seat, ax = self._port_targets()
            if self._head_off is not None:
                d = self.scene.phone_world()[:3, :3] @ self._head_off
                pre, seat = pre + d, seat + d
            if k:
                # closed on nothing: shift the aim a little and feel again, round the first aim in the plane of
                # the pad faces (the sleeve flag missed the pads along them, which way is not felt)
                a_w = CH.right_palm(self.scene, self.q[:4])[:3, :3] @ CH.pinch_axis_in_palm()
                u1 = ax - a_w * (ax @ a_w)
                u1 /= np.linalg.norm(u1)
                u2 = np.cross(a_w, u1)
                c, s_ = self.FUMBLE[k - 1]
                d = c * u1 + s_ * u2
                pre, seat = pre + d, seat + d
            self._set_thumb(CH.RELEASE_THUMB)
            if not self._grasp_reach(pre, seat, ax, rep, "port approach"):
                # the port out of reach because the phone has sunk in the hand: lift it back, aim again (once)
                if k or lifted or not self._lift_sunk_phone():
                    break
                lifted = True
                pre, seat, ax = self._port_targets()
                if self._head_off is not None:
                    d = self.scene.phone_world()[:3, :3] @ self._head_off
                    pre, seat = pre + d, seat + d
                rep.ok, rep.note = True, ""
                if not self._grasp_reach(pre, seat, ax, rep, "port approach"):
                    break
            self._set_thumb(CH.PINCH_THUMB)
            if self._holding():
                held = True
                break
            # closed on nothing: open, back out along the port axis and look again
            self._set_thumb(CH.RELEASE_THUMB)
            back = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.3, axis_dead=self._line_dead)
            if back is not None:
                self._run(back)
            rep.note = f"pinch missed the cable head ({k + 1}x)"
        if not held:
            rep.ok = False
            if not rep.note:
                rep.note = "pinch missed the cable head"
            self._set_thumb(CH.RELEASE_THUMB)
            self._finish_pinch()
            return rep
        out = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.5, axis_dead=self._line_dead)   # the pull breaks it away
        if out is None:
            rep.ok, rep.note = False, "pull path unreachable"
            self._set_thumb(CH.RELEASE_THUMB)
            self._finish_pinch()
            return rep
        self._run(out)
        # felt as a person feels it: the head is still between the fingers, and no magnet pulls on it any more
        # (it snapped off on the way out); otherwise the cable is still on the phone - let go, report
        pull = getattr(self.robot, "pinch_pull_n", None)
        if not self._holding() or (pull is not None and pull() >= self.TUG_N):
            rep.ok = False
            rep.note = "cable head slipped out of the pinch" if not self._holding() else "cable did not come off"
            self._set_thumb(CH.RELEASE_THUMB)
            self._finish_pinch()
            return rep
        self._head_off = None
        if not self._put_away(rep):
            rep.ok = False
            rep.note = (rep.note + "; " if rep.note else "") + "the cable is still in the hand (not put back in the dock)"
            return rep
        self._finish_pinch()
        return rep

    def _lost_head(self) -> bool:
        """The thumb servo closed on past the sleeve flag: nothing is between the pads any more."""
        f = getattr(self.robot, "pinch_holding", None)
        return f is not None and not f()

    def _slipped(self, rep: TapReport, pre, seat, ax) -> TapReport:
        """The head slid out of the fingers at the port (the magnet pulled it on, or the push did): the hand does not
        know where it is now, so it says so - the brain looks at the phone (charging bolt) to find out."""
        from ..model import charger as CH
        rep.ok, rep.note = False, "head slipped out of the pinch at the port"
        self._cable_in_hand = False
        self._set_thumb(CH.RELEASE_THUMB)
        back = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.4, axis_dead=self._line_dead)
        if back is not None:
            self._run(back)
        self._finish_pinch()
        return rep

    def _give_back(self, rep: TapReport) -> TapReport:
        """Plugging failed with the cable in the hand: put it back in the dock, never drop it (if the dock is out
        of reach the hand keeps it and puts it away before anything else, _engaged)."""
        if self._put_away(TapReport(rep.target_mm)):
            self._finish_pinch()
        else:
            rep.note += "; the cable is still in the hand (not put back in the dock)"
        return rep

    def _put_away(self, rep: TapReport) -> bool:
        """The held cable into its dock: from where the arm is, else from it lifted or lowered first (a person
        holding a cable does not let go of it until it is in its place)."""
        note = rep.note
        for dp in (0.0, 12.0, -12.0):
            if dp:
                lo, hi = SC.right_index_limits()
                q = np.asarray(self.q, float).copy()
                q[1] = float(np.clip(q[1] + dp, lo[1] + 0.5, hi[1] - 0.5))
                if not self._joint_to(q):
                    continue
            if self._dock_place(rep):
                rep.note = note
                self._cable_in_hand = False
                return True
        self._cable_in_hand = True
        return False

    def _dock_pick(self, rep: TapReport) -> bool:
        from ..model import charger as CH
        pre, seat, ax = CH.dock_targets()
        self._set_thumb(CH.RELEASE_THUMB)
        if not self._grasp_reach(pre, seat, ax, rep, "dock"):
            return False
        self._set_thumb(CH.PINCH_THUMB)
        if not self._holding():
            self._set_thumb(CH.RELEASE_THUMB)
            back = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.3, axis_dead=self._line_dead)
            if back is not None:
                self._run(back)
            rep.ok, rep.note = False, "pinch missed the cable in the dock"
            return False
        # out along the head's axis in the same exact grasp posture the pinch closed in
        out = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.5, axis_dead=self._line_dead)
        if out is None:
            self._set_thumb(CH.RELEASE_THUMB)            # leave it in its dock rather than drop it
            rep.ok, rep.note = False, "dock exit unreachable"
            return False
        self._run(out)
        return True

    def _dock_place(self, rep: TapReport) -> bool:
        from ..model import charger as CH
        pre, seat, ax = CH.dock_targets()
        g = self._head_goal(pre, ax, self._grasp_phi)
        if not g.ok or not self._joint_to(np.r_[g.q4, CH.PINCH_INDEX]):
            rep.ok, rep.note = False, "dock unreachable"
            return False
        leg = self._head_line(self.q[:4], pre, seat, ax, self._grasp_phi, 0.5, axis_dead=self._line_dead)
        if leg is None:
            leg = self._dock_line_back(pre, seat, ax)
        if leg is None:
            # the dock cup is a funnel (it captures a head released within 4 mm / 20 deg, sim/charger.py) and the
            # hand lets go only with the head felt within SEAT_TOL of the seat (below): a line whose points are
            # met within 1.2 mm will do.  With the phone held close to the palm the holding hand is nearer the dock,
            # and some grasp angles from an unplug (-106 deg once) reach the seat only within ~0.6 mm.
            leg = self._head_line(self.q[:4], pre, seat, ax, self._grasp_phi, 0.5, axis_dead=self._line_dead,
                                  tol_mm=1.2)
        if leg is None:
            rep.ok, rep.note = False, "dock path unreachable"
            return False
        self._run(leg)
        # let go only with the head felt seated: where the servo ENCODERS say the arm is (not where it was told to
        # go), through the grasp model.  A head that jams short of the seat stalls the arm short of its goal, and
        # a person does not open their fingers on a plug that has not clicked into its place.
        self._settle(0.15)
        qm = np.asarray(self.robot.measured_q7(), float)
        H = CH.head_world(self.scene, qm[:4], self._grasp_phi)
        d = float(np.linalg.norm(H[:3, 3] - seat))
        a = math.degrees(math.acos(float(np.clip(H[:3, 2] @ ax, -1.0, 1.0))))
        self._seat_err = (d, a)
        if d > self.SEAT_TOL_MM or a > self.SEAT_TOL_DEG:
            out = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.5, axis_dead=self._line_dead)
            if out is not None:
                self._run(out)
            rep.ok, rep.note = False, f"head not seated ({d:.1f} mm, {a:.0f} deg): kept in hand"
            return False
        self._set_thumb(CH.RELEASE_THUMB)
        back = self._head_line(self.q[:4], seat, pre, ax, self._grasp_phi, 0.4, axis_dead=self._line_dead)
        if back is not None:
            self._run(back)
        return True

    # planner tolerance 0.5 mm / 10 deg + encoder quantisation (0.088 deg/step, ~0.5 mm at the hand), well inside
    # the dock cup's capture (4 mm / 20 deg in sim/charger.py)
    SEAT_TOL_MM, SEAT_TOL_DEG = 1.5, 14.0

    def _dock_line_back(self, pre, seat, ax) -> Optional[List[np.ndarray]]:
        """The line into the dock planned backwards, as for a tap (_down_from_goal): the arm posture that holds
        the head seated first, then the straight line out of the dock from it; the arm goes to that line's top
        and runs it in reverse.  The arm posture reached at the pre-dock point can be one whose straight line
        ends against a joint limit just short of the seat (with a cable grasped at -108 deg after an unplug the
        last 0.5 mm went astray), while another arm posture holds the seated head with room to spare.  None if
        there is no such line, or no swept-clear way to its top."""
        from ..model import charger as CH
        seen = []
        for seed in (np.asarray(self.q, float)[:4], None):
            g = CH.solve_head(self.scene, seat, ax, phi=self._grasp_phi, seeds=[] if seed is None else [seed],
                              left_pts=self._left_pts(), axis_dead=self._line_dead)
            if not g.ok or any(np.max(np.abs(g.q4 - s_)) < 2.0 for s_ in seen):
                continue
            seen.append(g.q4)
            out = self._head_line(g.q4, seat, pre, ax, self._grasp_phi, 0.5, axis_dead=self._line_dead)
            if out is None:
                continue
            if not self._joint_to(out[-1]):
                continue
            return [np.asarray(x) for x in out[-2::-1]] + [np.r_[g.q4, CH.PINCH_INDEX]]
        return None

    def _finish_pinch(self) -> None:
        """Back to the tapping hand: thumb into the fist, index back to its rest curl, then park."""
        q = np.asarray(self.q, float).copy()
        q[1] = min(q[1] + 10.0, SC.SHOULDER_PITCH[1] - 0.5)            # lift away first (within the joint range)
        q[4:7] = (0.0, 40.0, 45.0)
        # swept-checked against the glass and the holding hand (with a lifted via if needed); if no such
        # move exists the index stays where it is and only the thumb folds in before park() plans the way out
        self._joint_to(q)
        # still in the pinch shape: back to where the hand parked before the skill, the way a hand retraces
        # its way from the charger (down at the dock the curled fist would sit beside the holding hand's
        # wrist, where no move planned for the fist starts clear)
        qp = getattr(self, "_q_parked", None)
        if qp is not None:
            self._joint_to(qp)
        self._set_thumb(None)
        self.park()

    def park(self) -> bool:
        """Lift the hand away from the screen so the eyes see the whole display: below the screen's bottom
        edge, else lower or nearer the edge, else at least drawn well up from the glass where it is."""
        Hs = P.PHONE.screen[1]
        for u, v, n in ((0.0, -Hs / 2 - 25.0, 45.0), (0.0, -Hs / 2 - 25.0, 30.0), (0.0, -Hs / 2 - 10.0, 35.0)):
            if self.goto(u, v, n):
                self._q_parked = np.asarray(self.q, float).copy()
                return True
        # from far off the screen (down at the charger dock, the cable put back from an unusual posture) no
        # straight way up may exist: back in joint space to where the hand last parked, as one retraces the
        # way one came (swept-checked against the glass and the holding hand, via a posture in between)
        qp = getattr(self, "_q_parked", None)
        if qp is not None and np.max(np.abs(np.asarray(self.q) - qp)) > 1.0:
            traj = self.planner.move(self.q, qp, self.planner.travel_time(self.q, qp, 90.0))
            # as from rest (see _goto): no clearance term may get worse than where the hand starts
            tol = np.maximum(0.5, np.asarray(SC.right_clearance(self.scene, self.q), float) + 0.05)
            if all(np.all(np.asarray(SC.right_clearance(self.scene, q), float) <= tol) for q in traj[::2]):
                self._run(traj)
                return True
        w = self._withdraw(rise=30.0, max_side=8.0)
        if w is not None:
            self._run(w)
            self.goto(0.0, -Hs / 2 - 25.0, max(30.0, float(self.planner.pad_unv(self.q)[2])))
            return True                                 # up and clear of the glass, if not beside the screen
        return False
