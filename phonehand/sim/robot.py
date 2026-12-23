"""Simulated operating arm: joint commands -> ArmMap -> Feetech packets -> MockBus servos (slew, quantisation,
backlash, calibration error) -> forward kinematics of the *true* (perturbed) world -> touch events on the phone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ..model import params as P
from ..model import scene as SC
from ..model.kinematics import HandKin, HandPose, rx, ry, rz, tr
from ..model.tactile import SKIN
from ..motion.feetech import MockBus, ServoModel
from ..motion.tendon import JOINTS, SERVO_IDS, ArmMap, full_joints, q7_from_full  # noqa: F401
from ..vision.tracking import mm_to_native_px
from .phone_ui import Phone
from .tactile import SkinSim, TouchReading

FIST = SC.FIST_POSE
TOUCH_RELEASE_MM = 0.4


@dataclass
class SimRightArm:
    scene: SC.Scene                                   # nominal model (what the controller believes)
    phone: Phone
    phone_err: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)   # true phone pose error: dx, dy, dz mm, rx, ry, rz deg
    calib_err_steps: int = 0                          # +/- servo zero error (steps), random per servo
    seed: int = 0
    t: float = 0.0
    contact: bool = False
    touches: List[Tuple[str, float, float, float]] = field(default_factory=list)
    hold: Optional[object] = None                     # motion.hold.LiveHold: the phone is held in mid-air
    pad_k_n_mm: float = SKIN.pad_stiffness_n_mm       # cast silicone fingertip pad (close to finger pulp)
    # stick-slip of the pad on the glass (like finger pulp): once in contact, the contact patch stays where it
    # landed and the pad shears; it slides only when the shear force exceeds friction (mu * normal force)
    pad_k_t_n_mm: float = 0.25                        # tangential (shear) stiffness of pad + fabric
    pad_mu: float = SKIN.pad_mu                       # conductive silicone skin on glass
    pad_centroid_shift: float = 0.15                  # touch centroid follows this share of the shear
    _anchor: Optional[np.ndarray] = None
    cable: Optional[object] = None                    # sim.charger.CableSim (magnetic charging cable)
    thumb: Optional[Tuple[float, float, float, float]] = None   # None = fist; else e.g. the cable pinch
    # fingertip touch: the magnetic-skin sensor (model/tactile.py, sim/tactile.py) - noise, gain error, drift,
    # detection threshold and late slip flags as the decoded sensor has them
    skin: Optional[SkinSim] = None
    _shear: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        if self.skin is None:
            self.skin = SkinSim(seed=self.seed)
        models = {}
        for n, sid in SERVO_IDS.items():
            if n in ("index_abd", "little_abd"):
                models[sid] = ServoModel("big", 1024, 360.0, 1.0)
            else:
                models[sid] = ServoModel("little", 4096, 270.0, 0.5)
        self.bus = MockBus(models)
        self.map = ArmMap("right", shoulder=True)
        # the true servo zeros differ from the calibration by a few steps (re-assembly, creep)
        self.true_map = ArmMap("right", shoulder=True,
                               offsets={n: int(rng.integers(-self.calib_err_steps, self.calib_err_steps + 1))
                                        for n in SERVO_IDS} if self.calib_err_steps else {})
        dx, dy, dz, ax, ay, az = self.phone_err
        self.true_scene = self.scene.with_phone(self.scene.phone_world() @ tr(dx, dy, dz) @ rz(az) @ ry(ay) @ rx(ax))
        for sid in models:
            self.bus.torque(sid, True)
        # boot into the rest pose: hand parked below the phone's bottom edge, 45 mm off the glass
        from ..motion.planner import Planner
        r = Planner(self.scene).ik(0.0, -P.PHONE.screen[1] / 2 - 25.0, 45.0)
        q0 = r.q if r.ok else np.array([0, 0, 20, 0, 0, 20, 30.0])
        self.command(q0)
        for s in self.bus.servos.values():
            s.pos = s.motor = s.goal
        self.q_cmd = q0

    # ------------------------------------------------------------------ control interface (same as hardware)
    def command(self, q7: np.ndarray) -> None:
        self.q_cmd = np.asarray(q7, float)
        self.bus.sync_goal(self.map.to_servo(full_joints(self.q_cmd, self.thumb)))

    def set_thumb(self, thumb: Optional[Tuple[float, float, float, float]]) -> None:
        """Thumb posture for the pinch (None = back into the fist); takes effect with the next command."""
        self.thumb = None if thumb is None else tuple(thumb)
        self._thumb_t = self.t
        self.command(self.q_cmd)

    def pinch_holding(self) -> bool:
        """Proprioception of the pinch: on the hardware the thumb servo stops short of its closing goal (present
        position vs goal, plus load) when the pads close on the 9 mm sleeve flag, and runs through to the goal
        when they close on nothing.  Simulated by whether the pads actually hold the sleeve."""
        return self.cable is not None and self.cable.state == "held"

    def pinch_felt_snap(self) -> bool:
        """The click of the magnet taking the head, felt through the pinch: on the hardware a short load
        transient on the thumb servo (present load register) as the head is yanked the last few mm through
        the soft pads.  True once per capture since the last call."""
        if self.cable is None:
            return False
        v, self.cable.snapped = self.cable.snapped, False
        return bool(v)

    def pinch_pull_n(self) -> float:
        """What the pinch feels pulling the cable head along its axis (N): on the hardware the thumb servo's
        load reading (present load register) while the pads hold the sleeve.  Simulated from the cable model:
        the magnetic joint resisting a small draw-back, 0 when the head is free in the fingers."""
        if self.cable is None or self.cable.state != "held":
            return 0.0
        return float(self.cable.pull_n)


    def _pinch_physics(self) -> None:
        """The pads close on / open from the cable sleeve once the thumb has had 0.2 s to get there."""
        from ..model.charger import PINCH_THUMB
        if self.cable is None or self.t - getattr(self, "_thumb_t", -1.0) < 0.2:
            return
        closed = self.thumb is not None and tuple(self.thumb) == tuple(PINCH_THUMB)
        if closed and self.cable.state != "held" and not getattr(self, "_pinch_done", False):
            self.cable.pinch(self)
            self._pinch_done = True
        elif not closed:
            self._pinch_done = False
            if self.cable.state == "held":
                self.cable.release(self)

    def palm_world(self) -> np.ndarray:
        q = self.true_q7()
        hk = HandKin("right", SC.right_mount_q(self.true_scene, q[0], q[1]))
        return hk.palm_world(HandPose(wrist=(q[2], q[3])))

    def step(self, dt: float) -> None:
        self.bus.step(dt)
        self.t += dt
        if self.hold is not None:
            # the holding hand moves the phone meanwhile; the press force of this pad pushes it away
            # through the holding arm's compliance (pad and arm springs in series)
            pr = self._pad_rel_static()
            z_rel = pr[2]
            Wp, Hp, _ = P.PHONE.body
            # the pad presses on the phone only where it is over the glass / bumper (and not from far below)
            over = abs(pr[0]) <= Wp / 2 + P.BUMPER_WALL and abs(pr[1]) <= Hp / 2 + P.BUMPER_WALL and z_rel > -3.0
            pull = None
            if self.cable is not None and self.cable.pull_n > 0:
                Fv = self.cable.pull_n                 # the cable pulls the phone out along -v (port axis)
                pull = lambda xy, F=Fv: (0.0, -F)
            self.hold.advance(self.t, (lambda dip: self.pad_k_n_mm * max(0.0, -(z_rel + dip))) if over else None, pull)
        if self.cable is not None:
            self._pinch_physics()
            self.cable.update(self, self.t)
        self.peak_pad_n = max(getattr(self, "peak_pad_n", 0.0), self.true_pad_force())   # scoring only
        if hasattr(self.phone, "tick"):
            self.phone.tick(self.t)
        self._touch()
        self._monitor_clearance()

    # true-world clearance monitor (scored by sim/e2e): the fist's closest approach to the glass (mm, from the
    # palm-surface probes and the curled digits' joint axes less their ~6.5 mm flesh) and the worst overlap
    # of the tapping hand with the holding hand (mm, flesh radii as in model/scene.right_clearance)
    fist_glass_min_mm: float = float("inf")
    hands_overlap_max_mm: float = 0.0

    def _monitor_clearance(self) -> None:
        self._n_mon = getattr(self, "_n_mon", 0) + 1
        if self.thumb is not None or self._n_mon % 3:
            return                                   # the cable pinch has its own geometry (model/charger.py)
        sc = self.true_scene.with_phone(self.true_phone_world())
        q = self.true_q7()
        c = SC.right_clearance(sc, q, hands_margin=0.0, truth=True)
        g = SC.N_GLASS_TERMS
        d_palm, d_dig, _ = SC.right_fist_glass_gap(sc, q)          # measured skin gaps, not capped penalties
        if min(d_palm, d_dig) < self.fist_glass_min_mm:
            self.fist_glass_min_mm = min(d_palm, d_dig)
            self.fist_glass_at = (round(self.t, 2), "palm" if d_palm <= d_dig else "digits", np.round(q, 1).tolist())
        h = float(c[g:-1].max())
        self.step_hands_overlap_mm = max(getattr(self, "step_hands_overlap_mm", 0.0), h)
        if h > self.hands_overlap_max_mm:
            self.hands_overlap_max_mm = h
            self.hands_overlap_at = (round(self.t, 2), int(np.argmax(c[g:-1])), np.round(self.true_q7(), 1).tolist())

    def present(self, offset, T: float = 0.6) -> None:
        """Ask the holding arm to bring part of the screen toward this hand (holding-joint offsets, deg)."""
        if self.hold is not None:
            self.hold.present(offset, T)

    def engage(self, on: bool) -> None:
        """Tell the holding hand that this hand starts / stops working on the screen."""
        if self.hold is not None:
            self.hold.engage(on)

    def brace(self, t0: float, t1: float, load: Optional[tuple] = None) -> None:
        """Tell the holding hand that this hand will touch the screen between t0 and t1 (absolute time), and
        where / which way (load: ("tap", u, v) or ("swipe", u0, v0, u1, v1)) so it can grip for it."""
        if self.hold is not None:
            self.hold.brace(t0, t1, load)

    def true_phone_world(self) -> np.ndarray:
        T = self.true_scene.phone_world()
        return T if self.hold is None else T @ self.hold.delta()

    def _pad_rel_static(self) -> np.ndarray:
        """Pad in the phone frame, with the phone at its held pose but before this step's tap dip."""
        q = self.true_q7()
        p, _ = SC.right_index_fk(self.true_scene, q)
        T = self.true_scene.phone_world()
        if self.hold is not None:
            D = self.hold.delta()
            D[:3, 3] += D[:3, 2] * self.hold.x         # remove the dip: it is integrated against this point
            T = T @ D
        Tinv = np.linalg.inv(T)
        return Tinv[:3, :3] @ p + Tinv[:3, 3]

    def measured_q7(self) -> np.ndarray:
        """What the servo encoders report, through the controller's calibration."""
        pos = {sid: int(round(s.pos)) for sid, s in self.bus.servos.items()}
        return q7_from_full(self.map.from_servo(pos))

    def true_q7(self) -> np.ndarray:
        pos = {sid: int(round(s.pos)) for sid, s in self.bus.servos.items()}
        return q7_from_full(self.true_map.from_servo(pos))

    # ------------------------------------------------------------------ physics of the touch
    def pad_phone(self) -> Tuple[np.ndarray, np.ndarray]:
        q = self.true_q7()
        p, n = SC.right_index_fk(self.true_scene, q)
        Tinv = np.linalg.inv(self.true_phone_world())
        return Tinv[:3, :3] @ p + Tinv[:3, 3], Tinv[:3, :3] @ n

    def true_pad_force(self) -> float:
        """Contact force of the pad on the glass (N): pad compression (the phone as it is held now)."""
        p, _ = self.pad_phone()
        Wp, Hp, _ = P.PHONE.body
        if abs(p[0]) > Wp / 2 or abs(p[1]) > Hp / 2:
            return 0.0
        return float(self.pad_k_n_mm * max(0.0, -p[2]))

    def touch_reading(self) -> TouchReading:
        """What the fingertip's magnetic skin reports now: normal force, shear (in the glass plane), where on
        the pad (relative to the pad centre; the simulation puts every touch at the centre), and slip."""
        f = self.true_pad_force()
        sh = self._shear if f > 0 else (0.0, 0.0)
        return self.skin.read(self.t, f, sh, (0.0, 0.0) if f > 0 else None)

    def pad_force(self) -> float:
        """Fingertip normal force (N) as the controller reads it from the skin sensor: zero below its
        detection threshold (~12 mN, like a human fingertip's ~10 mN), calibrated with noise above it."""
        return self.touch_reading().normal_n

    def finger_frames_world(self):
        q = self.true_q7()
        Fr = SC.right_mount_q(self.true_scene, q[0], q[1])
        hk = HandKin("right", Fr)
        pose = HandPose(wrist=(q[2], q[3]), index=(q[4], q[5], q[6]), **FIST)
        return hk.digit_frames("index", pose.index, hk.palm_world(pose))

    def _touch(self) -> None:
        p, _ = self.pad_phone()
        sw, sh = P.PHONE.screen
        on_glass = abs(p[0]) <= sw / 2 and abs(p[1]) <= sh / 2
        # capacitive contact with the touch controller's hysteresis: a touch starts when the conductive skin of
        # the pad is within 0.05 mm of the glass and ends only once the pad has lifted past 0.4 mm (the panel's
        # release threshold) - a pad hovering at the threshold does not chatter down/up/down
        touching = on_glass and (p[2] <= 0.05 or (self.contact and p[2] <= TOUCH_RELEASE_MM))
        xy = np.asarray(p[:2], float)
        if touching:
            if self._anchor is None:
                self._anchor = xy.copy()
            off = xy - self._anchor
            slip = self.pad_mu * self.pad_k_n_mm * max(0.0, -p[2]) / self.pad_k_t_n_mm   # largest stuck shear
            d = float(np.hypot(*off))
            if d > slip:
                self._anchor = xy - off * (slip / d)
                off = xy - self._anchor
                if d - slip > 0.02:                        # the patch let go: the skin feels the slip
                    self.skin.note_slip(self.t)
            self._shear = (float(self.pad_k_t_n_mm * off[0]), float(self.pad_k_t_n_mm * off[1]))
            xy = self._anchor + self.pad_centroid_shift * off
            self._last_xy = xy
        else:
            self._anchor = None
            self._shear = (0.0, 0.0)
            if self.contact:                              # the lift-off is reported where the patch was
                xy = getattr(self, "_last_xy", xy)
        x, y = mm_to_native_px(xy[0], xy[1])
        if touching and not self.contact:
            self.phone.touch("down", x, y, self.t)
            self.touches.append(("down", x, y, self.t))
        elif touching:
            self.phone.touch("move", x, y, self.t)
        elif self.contact:
            self.phone.touch("up", x, y, self.t)
            self.touches.append(("up", x, y, self.t))
        self.contact = touching
