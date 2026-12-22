"""Simulated magnetic-skin fingertip (model/tactile.py): what the controller reads from the fingertip.

The true contact state comes from the robot simulation (pad compression -> normal force, pad shear against
the stuck contact patch -> shear force, the patch position on the pad, the moment the patch lets go = slip).
This module turns it into what the decoded sensor reports: noise, a calibration gain error, a slowly drifting
baseline that is re-zeroed whenever the pad is off contact (as the firmware does), a detection threshold,
saturation, a position error, and slip flags a few samples late.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..model.tactile import SKIN, SkinSensor


@dataclass
class TouchReading:
    t: float
    contact: bool
    normal_n: float                       # decoded normal force (0 when below the detection threshold)
    shear_n: Tuple[float, float]          # decoded shear in the pad's own (along finger, across finger) axes
    where_mm: Optional[Tuple[float, float]]   # contact centre on the pad (pad frame), None without contact
    slipping: bool                        # the contact patch let go and is sliding (flag held 30 ms)


@dataclass
class SkinSim:
    seed: int = 0
    spec: SkinSensor = SKIN
    _rng: np.random.Generator = field(init=False, repr=False)
    _gain: float = field(init=False, default=1.0)
    _drift: float = field(init=False, default=0.0)
    _t_last: float = field(init=False, default=0.0)
    _slip_t: float = field(init=False, default=-1.0)

    def __post_init__(self):
        self._rng = np.random.default_rng((self.seed, 7101))
        self._gain = float(1.0 + self._rng.uniform(-self.spec.gain_err, self.spec.gain_err))

    def note_slip(self, t: float) -> None:
        """The simulation saw the contact patch let go at time t."""
        self._slip_t = t

    def read(self, t: float, normal_true: float, shear_true: Tuple[float, float] = (0.0, 0.0),
             where_true: Optional[Tuple[float, float]] = None) -> TouchReading:
        s, rng = self.spec, self._rng
        dt = max(0.0, t - self._t_last)
        self._t_last = t
        if normal_true <= 0.0:
            self._drift = 0.0                          # firmware re-zeroes the baseline off contact
        else:
            self._drift += rng.normal(0.0, s.drift_n_per_min * np.sqrt(max(dt, 1e-6) / 60.0))
        f = min(s.range_n, normal_true * self._gain + self._drift + rng.normal(0.0, s.noise_n))
        contact = f >= s.detect_n
        if not contact:
            return TouchReading(t, False, 0.0, (0.0, 0.0), None, False)
        sh = tuple(float(np.clip(v * self._gain + rng.normal(0.0, s.shear_noise_n), -s.range_n, s.range_n))
                   for v in shear_true)
        where = None
        if where_true is not None:
            where = (float(where_true[0] + rng.normal(0.0, s.locate_mm)), float(where_true[1] + rng.normal(0.0, s.locate_mm)))
        slipping = self._slip_t >= 0 and s.slip_latency_s <= t - self._slip_t <= s.slip_latency_s + 0.030
        return TouchReading(t, True, float(max(0.0, f)), sh, where, bool(slipping))
