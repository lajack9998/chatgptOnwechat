"""Holding the phone in mid-air like a person, and what the phone's own sensors feel.

A phone held in a human hand is never still, and its IMU shows it: Android/iOS apps read the gyroscope,
accelerometer, gravity and rotation-vector sensors continuously.  The holding arm therefore reproduces
the human hold as five superposed layers, each produced by the actuator that can physically make it:

0. session posture   how the phone is held this time: a random offset of the holding joints per session.
1. reading posture   the nominal hold (scene) plus slow re-orientations every few seconds (0.5-3 deg
                     min-jerk moves of the wrist, and screen tilts).
2. postural sway     0.1-2 Hz band-limited wander of the hand, shoulder (12 V STS3215 + 3:1) and wrist
                     servos.  Amplitudes of a few tenths of a degree are 10-100 servo steps: smooth.
3. physiological     8-12 Hz, ~0.01-0.05 deg.  This is below one servo step (0.03-0.06 deg at the
   tremor            joints), so - like the human forearm muscles that make it - it is generated across the
                     wrist: two piezo stacks (5x5x18 mm, 15 um at 150 V, DRV2700 driver), one in series
                     with the wrist-flexion sheath stop, one inline in the deviation pushrod.  A palm IMU
                     closes the loop (the transmission resonance sits near 20 Hz).
4. tap interaction   a steadier hold while the other hand works on the screen (sway x0.5, no re-orientation),
                     anticipatory bracing just before each touch (sway x0.4, as people do) and
                     the reactive dip of the hand under the tap force through the arm compliance.

Axes: the holding arm has no elbow and no forearm pronation/supination, the joints with which a person
mostly pitches a phone (tilts the screen toward or away from the eyes).  Its wrist flexion turns the phone
about its own long axis (roll), deviation and shoulder yaw mostly about the screen normal; a pure pitch is
possible only together with some bodily motion of the phone.  Screen tilt is therefore made through the
joint combination that pitches the phone with the least such motion (pitch_joint_vec: ~7 mm and ~0.6 deg of
turn per degree of tilt), with smaller amplitudes than roll and turn; the phone gyro's sway stays
roll-dominated (out/analysis.json, hold/gyro_axis_share) where a person's would carry more pitch.

The *true* phone pose follows from the kinematic chain (scene.with_left_pose), the phone IMU model then
samples it like a smartphone MEMS IMU (noise, bias, quantisation, 200 Hz output).

The reference human ranges below are literature-informed engineering bands (physiological postural tremor
peaks at 8-12 Hz; hand-held reading posture), not measurements of a specific person: record your own hand
with a sensor-logger app (e.g. phyphox gyroscope + accelerometer CSV) and fit the profile with
``HoldProfile.from_recording`` before relying on the absolute amplitudes.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from ..model import scene as SC

G = 9.80665

# approximate human hand-held phone ranges (see module docstring)
HUMAN_REF = {
    "tremor_peak_hz": (8.0, 12.0),
    "tremor_gyro_rms_dps": (0.3, 3.0),      # 4-15 Hz band, |gyro|
    "tremor_acc_rms_ms2": (0.005, 0.10),    # 4-15 Hz band, |acc| (gravity removed)
    "sway_angle_rms_deg": (0.2, 2.0),       # 0.1-2 Hz band, orientation wander
    "sway_pos_rms_mm": (0.3, 4.0),          # 0.1-2 Hz band, phone centre wander
    "screen_tilt_deg": (20.0, 70.0),        # screen to horizontal while reading
}


@dataclass
class HoldProfile:
    sway_rms_deg: float = 0.5               # phone orientation wander, 0.1-2 Hz
    sway_band: Tuple[float, float] = (0.1, 2.0)
    tremor_f0: float = 9.5                  # Hz
    tremor_q: float = 3.0                   # resonance quality (bandwidth ~ f0 / q)
    tremor_rms_deg: float = 0.008           # wrist-angle tremor RMS per axis
    reorient_every_s: Tuple[float, float] = (4.0, 20.0)
    reorient_deg: Tuple[float, float] = (0.5, 3.0)
    brace_factor: float = 0.4               # sway scale while bracing for a tap
    engage_factor: float = 0.5              # sway scale while the other hand works on the screen
    brace_lead_s: float = 0.35
    hold_stiffness_n_mm: float = 1.2        # hold stiffness along the screen normal, arm + grip (N/mm): 1 N -> ~0.8 mm
    # how the phone is held this session (a person does not hold it the same way every time): offsets of the
    # holding joints (shoulder yaw, pitch, wrist flex, deviation; deg), drawn uniformly within +/- these per
    # session - the wrist flex rolls the phone about its long axis (see the module docstring on pitch)
    session_posture_deg: Tuple[float, float, float, float] = (1.0, 1.0, 5.0, 2.0)
    # screen tilt (pitch about the phone's x axis) through the joint combination that pitches the phone with
    # the least bodily motion (pitch_joint_vec): sway RMS, re-orientation steps and per-session offset, deg
    pitch_sway_rms_deg: float = 0.15
    pitch_reorient_deg: Tuple[float, float] = (0.3, 1.2)
    session_tilt_deg: float = 1.5

    @classmethod
    def from_recording(cls, path: str, fs_hint: float = 0.0) -> "HoldProfile":
        """Fit the tremor / sway amplitudes and the tremor peak to a recording of a real hand holding a
        phone (CSV with a time column and gyroscope x, y, z in rad/s, e.g. phyphox 'Gyroscope rotation rate')."""
        t, w = [], []
        with open(path, newline="") as f:
            rd = csv.reader(f)
            next(rd)
            for row in rd:
                try:
                    vals = [float(x) for x in row[:4]]
                except ValueError:
                    continue
                t.append(vals[0])
                w.append(vals[1:4])
        t, w = np.asarray(t), np.degrees(np.asarray(w))
        fs = fs_hint or 1.0 / float(np.median(np.diff(t)))
        m = imu_metrics_from_gyro(w, fs)
        p = cls()
        # amplitudes scale linearly with the fitted gyro RMS in each band
        sim = simulate_hold(p, duration=30.0, seed=1)
        ms = imu_metrics_from_gyro(sim["gyro_dps"], sim["fs"])
        return replace(p, tremor_f0=m["tremor_peak_hz"],
                       tremor_rms_deg=p.tremor_rms_deg * m["tremor_gyro_rms_dps"] / max(ms["tremor_gyro_rms_dps"], 1e-9),
                       sway_rms_deg=p.sway_rms_deg * m["sway_rate_rms_dps"] / max(ms["sway_rate_rms_dps"], 1e-9))


# ----------------------------------------------------------------------------- signal generators
def band_noise(n: int, fs: float, band: Tuple[float, float], rng: np.random.Generator, order: int = 2) -> np.ndarray:
    """Unit-RMS band-limited Gaussian noise."""
    sos = signal.butter(order, [band[0], band[1]], btype="bandpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, rng.normal(size=n + 2000))[1000:-1000]
    return x / (np.std(x) + 1e-12)


def resonant_noise(n: int, fs: float, f0: float, q: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS noise through a 2nd-order resonator (physiological tremor: narrow peak at f0)."""
    w0 = 2 * math.pi * f0
    b, a = signal.bilinear([w0 / q, 0.0], [1.0, w0 / q, w0 ** 2], fs=fs)
    x = signal.lfilter(b, a, rng.normal(size=n + int(5 * fs)))[int(5 * fs):]
    return x / (np.std(x) + 1e-12)


def min_jerk_steps(n: int, fs: float, every: Tuple[float, float], amp: Tuple[float, float],
                   rng: np.random.Generator, dur: Tuple[float, float] = (0.6, 1.2), lim: float = 4.0) -> np.ndarray:
    """Occasional slow re-orientations (sum of min-jerk steps), deg."""
    x = np.zeros(n)
    t = rng.uniform(*every)
    level = 0.0
    while t * fs < n:
        T = rng.uniform(*dur)
        target = float(np.clip(level + rng.choice([-1, 1]) * rng.uniform(*amp), -lim, lim))
        i0, i1 = int(t * fs), min(n, int((t + T) * fs))
        s = np.linspace(0, 1, max(2, i1 - i0))
        x[i0:i1] = level + (target - level) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)[: i1 - i0]
        x[i1:] = target
        level = target
        t += T + rng.uniform(*every)
    return x


# ----------------------------------------------------------------------------- actuator models
SERVO_STEP_DEG = {"sh_yaw": 360 / 4096 / 3, "sh_pitch": 360 / 4096 / 3, "w_flex": 360 / 4096 * 10 / 14,
                  "w_dev": 360 / 4096 / 1.85}


def servo_track(cmd: np.ndarray, fs: float, step_deg: float, fn: float = 6.0, zeta: float = 0.8) -> np.ndarray:
    """Position servo: setpoint quantised to encoder steps, 2nd-order tracking response."""
    q = np.round(cmd / step_deg) * step_deg
    w = 2 * math.pi * fn
    b, a = signal.bilinear([w * w], [1.0, 2 * zeta * w, w * w], fs=fs)
    return signal.lfilter(b, a, q - q[0]) + q[0]


@dataclass
class PiezoAxis:
    """Piezo-in-transmission tremor actuator on one wrist axis, closed loop on the palm IMU.

    Plant: joint angle responds to the piezo displacement through the transmission stiffness and the
    hand + phone inertia (2nd-order resonance fn, damping zeta).  Controller: model-based feedforward
    (with +-15 % plant error) plus rate feedback from the palm gyro (noise 0.004 dps/sqrt(Hz)).
    """
    fn: float = 19.7
    zeta: float = 0.12
    stroke_deg: float = 0.06                 # piezo stroke at the joint (15 um at the moment arm)
    model_err: float = 0.15

    def realise(self, theta_d: np.ndarray, fs: float, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
        w = 2 * math.pi * self.fn
        # the command is band-limited (muscle tremor has no content far above its peak, and the inverse
        # plant would otherwise amplify the high-frequency tail into the piezo's stroke limit)
        theta_d = signal.sosfiltfilt(signal.butter(4, 16.0, fs=fs, output="sos"), theta_d)
        # feedforward: invert the (mis-modelled) plant
        wm = w * (1 + rng.uniform(-self.model_err, self.model_err))
        zm = self.zeta * (1 + rng.uniform(-self.model_err, self.model_err))
        d1 = np.gradient(theta_d) * fs
        d2 = np.gradient(d1) * fs
        u = theta_d + (2 * zm / wm) * d1 + d2 / wm ** 2
        sat = float(np.mean(np.abs(u) > self.stroke_deg))
        u = np.clip(u, -self.stroke_deg, self.stroke_deg)
        # plant with rate feedback (adds damping around the resonance; gyro noise enters here)
        dt = 1.0 / fs
        kd = 2 * 0.3 / w                     # rate feedback worth +0.3 damping ratio
        noise = rng.normal(0, 0.004 * math.sqrt(fs / 2), len(u))
        x, v = 0.0, 0.0
        out = np.empty_like(u)
        for i in range(len(u)):
            uu = u[i] - kd * (v - d1[i] + noise[i])
            acc = w * w * (uu - x) - 2 * self.zeta * w * v
            v += acc * dt
            x += v * dt
            out[i] = x
        return out, sat


# ----------------------------------------------------------------------------- the hold
def _sway_gain(sc: SC.Scene, eps: float = 0.2) -> np.ndarray:
    """Phone orientation change (deg) per degree of each holding joint (shoulder yaw, pitch, wrist flex, dev)."""
    R0 = sc.phone_world()[:3, :3]
    g = []
    for k in range(4):
        d = np.zeros(4)
        d[k] = eps
        s2 = sc.with_left_pose((d[0], d[1]), (d[2], d[3]))
        dR = R0.T @ s2.phone_world()[:3, :3]
        g.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) / eps)
    return np.array(g)


def _twist_jacobian(sc: SC.Scene, eps: float = 0.05) -> np.ndarray:
    """6 x 4: phone body twist (rad, mm) per degree of shoulder yaw, pitch, wrist flex, dev."""
    T0 = sc.phone_world()
    J = []
    for k in range(4):
        d = np.zeros(4)
        d[k] = eps
        dT = np.linalg.inv(T0) @ sc.with_left_pose((d[0], d[1]), (d[2], d[3])).phone_world()
        w = np.array([dT[2, 1] - dT[1, 2], dT[0, 2] - dT[2, 0], dT[1, 0] - dT[0, 1]]) / 2 / eps
        J.append(np.r_[w, dT[:3, 3] / eps])
    return np.array(J).T


def pitch_joint_vec(J: np.ndarray, lam: float = 0.002) -> np.ndarray:
    """Holding-joint offsets (deg) that pitch the phone by 1 deg about its x axis: the regularised least-squares
    combination (rotation about x, little rotation about y / z, translation weighted by lam rad/mm).  With no
    elbow or forearm rotation a pitch costs some bodily motion: ~7 mm and ~0.6 deg of turn per degree."""
    A = np.r_[J[:3], lam * J[3:]]
    b = np.zeros(6)
    b[0] = math.radians(1.0)
    q = np.linalg.lstsq(A, b, rcond=None)[0]
    return q / max(math.degrees(float(J[0] @ q)), 1e-6)


def _twist_to_T(tw: np.ndarray, dip: float, xy=None) -> np.ndarray:
    w, v = tw[:3], tw[3:]
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    D = np.eye(4)
    D[:3, :3] = np.eye(3) + (K if th < 1e-12 else math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * K @ K)
    D[:3, 3] = v
    D[:3, 3] -= D[:3, 2] * dip                         # pushed along -screen normal by the tap force
    if xy is not None:
        D[:3, 3] += D[:3, 0] * xy[0] + D[:3, 1] * xy[1]
    return D


JOINTS4 = ("sh_yaw", "sh_pitch", "w_flex", "w_dev")


class LiveHold:
    """The holding arm running in (simulated) real time.

    The same engine serves the offline hold study (simulate_hold) and the closed-loop simulation, where the
    phone the right hand touches and the eyes see moves with it:

    * slow layers (sway, re-orientations) are servo set-points, quantised to encoder steps and tracked by
      the servo's 2nd-order position loop at 1 kHz; bracing scales the sway set-point down online;
    * tremor is the piezo-in-transmission layer (pre-realised in blocks, closed loop, see PiezoAxis);
    * the tap force of the other hand pushes the phone along -screen normal through the arm/grip
      compliance with the hand's ~6 Hz dynamics; the force can depend on the dip (pad in series).

    Long runs are produced in blocks of `block_s`, cross-faded (cos/sin, variance preserving) over 2 s.
    """

    def __init__(self, profile: HoldProfile = HoldProfile(), sc: Optional[SC.Scene] = None, seed: int = 0,
                 fs: float = 1000.0, block_s: float = 60.0, human_like: bool = True, record: bool = True):
        self.p, self.fs, self.human_like, self.record = profile, fs, human_like, record
        self.sc = sc or SC.build_scene()
        self.rng = np.random.default_rng(seed)
        self.J = _twist_jacobian(self.sc)
        self.pitch_vec = pitch_joint_vec(self.J)
        self.T0 = self.sc.phone_world()
        gain = _sway_gain(self.sc)
        # a person steadies a phone mostly from the wrist and forearm; the shoulder's share is small because
        # its long lever turns every degree into ~7 mm of phone translation
        share = np.array([0.12, 0.24, 0.40, 0.31])
        self.amp = profile.sway_rms_deg * share / np.maximum(gain, 1e-3) / math.sqrt(np.sum(share ** 2))
        # re-orientations are wrist movements: mostly roll about the phone's long axis and turn about the screen
        # normal (this arm cannot pitch the screen without moving it bodily, see the module docstring)
        self.reo_gain = np.array([0.0, 0.0, 0.7 / max(gain[2], 1e-3), 0.5 / max(gain[3], 1e-3)])
        self.block_n, self.fade_n = int(block_s * fs), int(2.0 * fs)
        self.blocks: List[Dict[str, np.ndarray]] = []
        self.sat = 0.0
        self.i = 0                                    # sample index (t = i / fs)
        # servo position loops (6 Hz, zeta 0.8), discretised once
        w = 2 * math.pi * 6.0
        self.sb, self.sa = signal.bilinear([w * w], [1.0, 2 * 0.8 * w, w * w], fs=fs)
        self.step_deg = np.array([SERVO_STEP_DEG[n] for n in JOINTS4])
        self.zi = np.zeros((4, 2))
        self.env, self.env_tgt = 1.0, 1.0
        self.reo_now = np.zeros(4)                    # re-orientation actually commanded (held while braced)
        self.reo_v = np.zeros(4)                      # its rate (deg/s)
        self._pres = (np.zeros(4), np.zeros(4), 0.0, 1.0)     # presentation move: from, to, t0, T
        self.braces: List[Tuple[float, float]] = []
        self.engaged = False                          # the other hand is working on the phone
        # grip squeeze (motion/grip): HOLD, ENGAGED while the other hand works, a BRACE solved for each touch
        self.grip_ctl = None
        self.squeeze_log: List[dict] = []
        self.x, self.v = 0.0, 0.0                     # tap dip along -normal (mm) and its rate
        self.xy, self.vxy = np.zeros(2), np.zeros(2)  # in-plane displacement (u, v) under a pull (mm)
        self.q4 = np.zeros(4)
        # this session's way of holding the phone (own random stream: the other layers do not change with it)
        rs = np.random.default_rng(seed + 7919)
        self.posture = (rs.uniform(-1.0, 1.0, 4) * np.asarray(profile.session_posture_deg, float)
                        + rs.uniform(-1.0, 1.0) * profile.session_tilt_deg * self.pitch_vec) if human_like else np.zeros(4)
        self.hist_q: List[np.ndarray] = []
        self.hist_dip: List[float] = []
        self.hist_xy: List[np.ndarray] = []
        self.hist_F: List[float] = []

    @property
    def t(self) -> float:
        return self.i / self.fs

    # ---------------------------------------------------------------- pre-generated layers
    def _block(self, k: int) -> Dict[str, np.ndarray]:
        while len(self.blocks) <= k:
            n = self.block_n + self.fade_n
            if not self.human_like:
                self.blocks.append({"sway": np.zeros((n, 4)), "reo": np.zeros((n, 4)), "trem": np.zeros((n, 2))})
                continue
            rng = self.rng
            sway = np.stack([self.amp[j] * band_noise(n, self.fs, self.p.sway_band, rng, order=4)
                             for j in range(4)], 1)
            sway += np.outer(self.p.pitch_sway_rms_deg * band_noise(n, self.fs, self.p.sway_band, rng, order=4),
                             self.pitch_vec)
            reo = np.zeros((n, 4))
            for j in (2, 3):
                reo[:, j] = min_jerk_steps(n, self.fs, self.p.reorient_every_s, self.p.reorient_deg, rng) \
                    * self.reo_gain[j]
            # tilting the screen toward the eyes now and then
            reo += np.outer(min_jerk_steps(n, self.fs, self.p.reorient_every_s, self.p.pitch_reorient_deg, rng,
                                           lim=2.0), self.pitch_vec)
            trem = np.zeros((n, 2))
            for j in range(2):
                th_d = self.p.tremor_rms_deg * resonant_noise(n, self.fs, self.p.tremor_f0, self.p.tremor_q, rng)
                trem[:, j], s_ = PiezoAxis(fn=19.7 if j == 0 else 27.0).realise(th_d, self.fs, rng)
                self.sat = max(self.sat, s_)
            self.blocks.append({"sway": sway, "reo": reo, "trem": trem})
        return self.blocks[k]

    def _layers(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, j = divmod(i, self.block_n)
        B = self._block(k)
        sway, reo, trem = B["sway"][j], B["reo"][j], B["trem"][j]
        if k > 0 and j < self.fade_n:                 # cross-fade from the previous block's overlap
            P_ = self.blocks[k - 1]
            jj = self.block_n + j
            a = 0.5 * math.pi * (j + 0.5) / self.fade_n
            c, s_ = math.cos(a), math.sin(a)
            sway = c * P_["sway"][jj] + s_ * sway
            trem = c * P_["trem"][jj] + s_ * trem
            reo = (c * c) * P_["reo"][jj] + (s_ * s_) * reo
        return sway, reo, trem

    # ---------------------------------------------------------------- online interface
    def brace(self, t0: float, t1: float, load: Optional[tuple] = None) -> None:
        """The other hand is about to touch the phone between t0 and t1: stiffen (sway down) from
        brace_lead_s before until 0.15 s after, as people do - and grip harder for this touch (load: where it
        lands and which way it drags), from the same moment (motion/grip.GripController.for_touch: the squeeze
        torques that hold the phone against this touch; written to the finger servos as torque limits)."""
        self.braces.append((t0 - self.p.brace_lead_s, t1 + 0.15))
        self.braces = [b for b in self.braces if b[1] > self.t - 1.0]
        if load is not None:
            ctl = self._grip()
            if ctl is not None:
                sq = ctl.for_touch(load)
                self.squeeze_log.append({"t0": round(t0 - self.p.brace_lead_s, 3), "t1": round(t1 + 0.15, 3),
                                         "load": list(load), "use": round(sq.use, 3), "ok": sq.ok})

    def _grip(self):
        if self.grip_ctl is None:
            from . import grip as GR
            try:
                self.grip_ctl = GR.GripController()
            except (OSError, ValueError):             # no contact model yet (analysis.checks writes it)
                self.grip_ctl = False
        return self.grip_ctl or None

    def engage(self, on: bool) -> None:
        """The other hand starts / stops working on the screen (a tap, a swipe, the cable).  While it does, a
        person holds the phone steadier (co-contraction: sway down) and does not turn the screen to read;
        a re-orientation that falls due waits and is caught up smoothly afterwards."""
        self.engaged = bool(on)

    def present(self, offset: Sequence[float], T: float = 0.6) -> None:
        """Bring part of the screen toward the operating finger: move the holding joints (shoulder yaw,
        pitch, wrist flex, dev) by `offset` deg from the hold, min-jerk over T s, and stay there."""
        self._pres = (self.presentation_now(), np.asarray(offset, float), self.t, max(T, 1e-3))

    def presentation_now(self) -> np.ndarray:
        a, b, t0, T = self._pres
        s_ = min(1.0, max(0.0, (self.t - t0) / T))
        return a + (b - a) * (10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5)

    def advance(self, t_to: float, force=None, pull=None) -> None:
        """Run the holding arm up to time t_to.  force(dip_mm) -> N pressing on the screen (or None);
        pull(xy_mm) -> (Fu, Fv) N in the screen plane (e.g. the charging cable being pulled off)."""
        p, fs = self.p, self.fs
        dt = 1.0 / fs
        wh = 2 * math.pi * 6.0
        a_env = 1.0 - math.exp(-2 * math.pi * 3.0 * dt)
        while self.i < int(round(t_to * fs)):
            t = self.t
            touch = any(a <= t < b for a, b in self.braces)
            braced = touch or self.engaged
            self.env_tgt = p.brace_factor if touch else (p.engage_factor if self.engaged else 1.0)
            if self.i == 0:
                self.env = self.env_tgt                   # a hold that starts already steadied starts so
            self.env += a_env * (self.env_tgt - self.env)
            sway, reo, trem = self._layers(self.i)
            # a person does not turn the screen while the other hand is about to touch it: a re-orientation
            # due then waits until the touch is over, and is caught up smoothly afterwards
            # the turn is followed like a reach: critically damped, 0.7 Hz - a reading turn passes through with
            # ~0.4 s lag; while braced the target is held (a turn under way comes smoothly to rest) and a turn
            # deferred meanwhile is caught up as one smooth ~1 s move, its rate starting from zero (a first-order
            # catch-up started at full speed gave gyro peaks twice the free hold's)
            if self.i == 0:
                self.reo_now, self.reo_tgt = reo.copy(), reo.copy()
            else:
                if not braced:
                    self.reo_tgt = reo
                    wr = 2 * math.pi * 0.7
                else:
                    # the other hand is about to work on the phone: a turn under way is stopped promptly (in
                    # ~0.2 s, smoothly) where it has got to - a slow follower let it drift on for ~1 s and carried
                    # the port 4 mm sideways under a cable being plugged in
                    if not getattr(self, "_was_braced", False):
                        self.reo_tgt = self.reo_now + self.reo_v / (2 * math.pi * 2.5)
                    wr = 2 * math.pi * 2.5
                self._was_braced = braced
                self.reo_v = self.reo_v + (wr * wr * (self.reo_tgt - self.reo_now) - 2 * wr * self.reo_v) * dt
                self.reo_now = self.reo_now + self.reo_v * dt
            cmd = self.posture + self.reo_now + self.env * sway + self.presentation_now()
            qz = np.round(cmd / self.step_deg) * self.step_deg
            if self.i == 0:                           # the servos start settled at the first set-point
                self.zi = np.outer(qz, signal.lfilter_zi(self.sb, self.sa))
            y = self.sb[0] * qz + self.zi[:, 0]
            self.zi[:, 0] = self.sb[1] * qz - self.sa[1] * y + self.zi[:, 1]
            self.zi[:, 1] = self.sb[2] * qz - self.sa[2] * y
            q4 = y.copy()
            q4[2:] += trem
            F = float(force(self.x)) if force is not None else 0.0
            acc = wh * wh * (F / p.hold_stiffness_n_mm - self.x) - 2 * 0.5 * wh * self.v
            self.v += acc * dt
            self.x += self.v * dt
            if pull is not None or np.any(self.xy != 0) or np.any(self.vxy != 0):
                Fp = np.asarray(pull(self.xy), float) if pull is not None else np.zeros(2)
                # the grip is stiffer in the plane of the phone than across it (fingers + palm vs. thumb side)
                axy = wh * wh * (Fp / (2.0 * p.hold_stiffness_n_mm) - self.xy) - 2 * 0.5 * wh * self.vxy
                self.vxy = self.vxy + axy * dt
                self.xy = self.xy + self.vxy * dt
            self.q4 = q4
            if self.record:
                self.hist_q.append(q4)
                self.hist_dip.append(self.x)
                self.hist_xy.append(self.xy.copy())
                self.hist_F.append(F)
            self.i += 1

    def delta(self) -> np.ndarray:
        """Current phone motion relative to the nominal hold, in the phone frame (4x4)."""
        return _twist_to_T(self.J @ self.q4, self.x, self.xy)

    def offsets(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        q = self.q4
        return (float(q[0]), float(q[1])), (float(q[2]), float(q[3])), float(self.x)

    # ---------------------------------------------------------------- what the phone felt
    def trajectory(self) -> "HoldTrajectory":
        q = np.array(self.hist_q) if self.hist_q else np.zeros((0, 4))
        return HoldTrajectory(self.fs, np.arange(len(q)) / self.fs, q[:, :2], q[:, 2:],
                              np.array(self.hist_dip), self.sat)

    def poses(self, T_base: Optional[np.ndarray] = None) -> np.ndarray:
        T0 = self.T0 if T_base is None else T_base
        tw = np.array(self.hist_q) @ self.J.T
        return np.array([T0 @ _twist_to_T(w, d, xy) for w, d, xy in zip(tw, self.hist_dip, self.hist_xy)])

    def phone_imu(self, T_base: Optional[np.ndarray] = None, seed: int = 0) -> Dict:
        poses = self.poses(T_base)
        out = PhoneIMU().sense(poses, self.fs, np.random.default_rng(seed + 7))
        return {"fs": self.fs, "t": np.arange(len(poses)) / self.fs, "traj": self.trajectory(),
                "poses": poses, **out}


@dataclass
class HoldTrajectory:
    fs: float
    t: np.ndarray
    sh: np.ndarray            # (n, 2) shoulder yaw, pitch offsets (deg, realised)
    wr: np.ndarray            # (n, 2) wrist flex, dev offsets incl. tremor (deg, realised)
    dip_mm: np.ndarray        # (n,) phone displacement along -screen normal under tap force
    piezo_saturation: float

    def offsets(self, t: float) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        i = int(np.clip(round(t * self.fs), 0, len(self.t) - 1))
        return (float(self.sh[i, 0]), float(self.sh[i, 1])), (float(self.wr[i, 0]), float(self.wr[i, 1])), \
            float(self.dip_mm[i])


def simulate_hold(profile: HoldProfile = HoldProfile(), duration: float = 20.0, fs: float = 1000.0,
                  seed: int = 0, sc: Optional[SC.Scene] = None,
                  taps: Sequence[Tuple[float, float, float]] = (), human_like: bool = True) -> Dict:
    """Simulate the holding arm for `duration` s.  taps: (t_contact, duration, force N) of the other hand
    (each announced to the holding arm, which braces for it).

    Returns the realised joint offsets, the true phone poses and the phone IMU streams.
    human_like=False gives the comparison case of a rigidly held phone (stand / clamp)."""
    h = LiveHold(profile, sc, seed, fs, block_s=max(10.0, min(60.0, duration)), human_like=human_like)
    for (tc, dur, _f) in taps:
        if human_like:
            h.brace(tc, tc + dur)
    def force(_x, h=h):
        t = h.t
        return sum(F for (tc, dur, F) in taps if tc <= t < tc + dur)
    h.advance(duration, force)
    return h.phone_imu(seed=seed)


def phone_pose_at(sc: SC.Scene, traj: HoldTrajectory, t: float) -> np.ndarray:
    sh, wr, dip = traj.offsets(t)
    T = sc.with_left_pose(sh, wr).phone_world().copy()
    T[:3, 3] -= T[:3, 2] * dip
    return T


@dataclass
class PhoneIMU:
    """Smartphone MEMS IMU (LSM6DSO / ICM-42688 class), body frame = phone frame (x right, y up, z out of
    the screen, as Android's sensor coordinate system)."""
    gyro_nd_dps: float = 0.0038              # noise density, dps/sqrt(Hz)
    acc_nd_ug: float = 70.0                  # ug/sqrt(Hz)
    gyro_bias_dps: float = 0.05
    acc_bias_mg: float = 5.0
    gyro_lsb_dps: float = 0.0076             # +-250 dps / 16 bit
    acc_lsb_ms2: float = 0.061e-3 * G        # +-2 g / 16 bit
    out_hz: float = 200.0                    # Android SENSOR_DELAY_GAME / FASTEST class

    def sense(self, poses: np.ndarray, fs: float, rng: np.random.Generator) -> Dict:
        R = poses[:, :3, :3]
        p = poses[:, :3, 3] / 1000.0
        # angular velocity in the body frame: R^T dR/dt (vee)
        dR = np.gradient(R, axis=0) * fs
        W = np.einsum("nji,njk->nik", R, dR)
        w = np.degrees(np.stack([W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]], 1) / 2)
        a_w = np.gradient(np.gradient(p, axis=0) * fs, axis=0) * fs
        f_w = a_w + np.array([0, 0, G])                   # specific force (what an accelerometer reads)
        f_b = np.einsum("nji,nj->ni", R, f_w)
        dec = int(round(fs / self.out_hz))
        sos = signal.butter(4, 0.4 * self.out_hz, fs=fs, output="sos")      # on-chip digital low-pass
        w = signal.sosfiltfilt(sos, w, axis=0)[::dec]
        f_b = signal.sosfiltfilt(sos, f_b, axis=0)[::dec]
        m = len(w)
        bw = self.out_hz / 2
        w = w + rng.normal(0, self.gyro_bias_dps, 3) + rng.normal(0, self.gyro_nd_dps * math.sqrt(bw), (m, 3))
        f_b = f_b + rng.normal(0, self.acc_bias_mg * 1e-3 * G, 3) + \
            rng.normal(0, self.acc_nd_ug * 1e-6 * G * math.sqrt(bw), (m, 3))
        w = np.round(w / self.gyro_lsb_dps) * self.gyro_lsb_dps
        f_b = np.round(f_b / self.acc_lsb_ms2) * self.acc_lsb_ms2
        return {"imu_hz": self.out_hz, "gyro_dps": w, "acc_ms2": f_b}


# ----------------------------------------------------------------------------- metrics
def _band_rms(x: np.ndarray, fs: float, band: Tuple[float, float]) -> float:
    sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x - x.mean(0), axis=0)
    return float(np.sqrt(np.mean(np.sum(y ** 2, axis=1))))


def imu_metrics_from_gyro(gyro_dps: np.ndarray, fs: float) -> Dict[str, float]:
    f, P = signal.welch(gyro_dps - gyro_dps.mean(0), fs=fs, nperseg=min(len(gyro_dps), int(4 * fs)), axis=0)
    Ps = P.sum(1)
    sel = (f >= 4) & (f <= 15)
    return {"tremor_peak_hz": float(f[sel][np.argmax(Ps[sel])]),
            "tremor_gyro_rms_dps": _band_rms(gyro_dps, fs, (4.0, 15.0)),
            "sway_rate_rms_dps": _band_rms(gyro_dps, fs, (0.1, 2.0))}


def imu_metrics(sim: Dict) -> Dict[str, float]:
    fs = sim["imu_hz"]
    g, a = sim["gyro_dps"], sim["acc_ms2"]
    m = imu_metrics_from_gyro(g, fs)
    m["tremor_acc_rms_ms2"] = _band_rms(a, fs, (4.0, 15.0))
    # orientation wander from the true poses (0.1-2 Hz), in degrees
    R = sim["poses"][:, :3, :3]
    R0 = R[0]
    rv = []
    for Ri in R[:: int(sim["fs"] / fs)]:
        dR = R0.T @ Ri
        rv.append(np.degrees([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2)
    m["sway_angle_rms_deg"] = _band_rms(np.array(rv), fs, (0.1, 2.0))
    # share of the sway-band gyro RMS about each phone axis (x: pitch / screen tilt, y: roll about the long
    # axis, z: turn about the screen normal)
    sos = signal.butter(2, [0.1, 2.0], btype="bandpass", fs=fs, output="sos")
    ax = np.sqrt(np.mean(signal.sosfiltfilt(sos, g - g.mean(0), axis=0) ** 2, axis=0))
    m["gyro_axis_share"] = [float(x) for x in ax / max(float(np.sum(ax)), 1e-12)]
    pos = sim["poses"][:: int(sim["fs"] / fs), :3, 3]
    m["sway_pos_rms_mm"] = _band_rms(pos, fs, (0.1, 2.0))
    gm = a.mean(0)
    m["screen_tilt_deg"] = float(np.degrees(np.arccos(abs(gm[2]) / np.linalg.norm(gm))))
    return m


def tap_response(sim: Dict, taps: Sequence[Tuple[float, float, float]]) -> Dict[str, float]:
    """How the held phone answers the other hand's taps: peak dip, accelerometer transient, settling."""
    fs, hz = sim["fs"], sim["imu_hz"]
    dip = sim["traj"].dip_mm
    a = np.linalg.norm(sim["acc_ms2"] - np.median(sim["acc_ms2"], 0), axis=1)
    peaks, settle = [], []
    for (tc, dur, _f) in taps:
        i0, i1 = int(tc * hz), int((tc + dur + 0.5) * hz)
        peaks.append(float(a[i0:i1].max()))
        j1 = int((tc + dur) * fs)
        tail = np.abs(dip[j1:j1 + int(0.5 * fs)])
        k = np.nonzero(tail > 0.05)[0]
        settle.append(float((k[-1] + 1) / fs) if len(k) else 0.0)
    return {"tap_dip_mm": float(np.max(np.abs(dip))) if taps else 0.0,
            "tap_acc_peak_ms2": max(peaks) if peaks else 0.0,
            "tap_settle_s": max(settle) if settle else 0.0}


def compare_to_human(m: Dict[str, float], ref: Dict[str, Tuple[float, float]] = HUMAN_REF) -> Dict[str, dict]:
    return {k: {"value": round(m[k], 4), "human": list(v), "ok": v[0] <= m[k] <= v[1]} for k, v in ref.items()}
