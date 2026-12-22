"""Human-grade fingertip touch: what a human fingertip feels, and the sensor this project uses to come close.

A human fingertip (reference values from the touch physiology literature, e.g. Johansson & Flanagan, "Coding
and use of tactile signals from the fingertips in object manipulation tasks", Nat Rev Neurosci 2009; Abraira &
Ginty, Neuron 2013) feels:

    * forces down to about 10 mN on the fingertip pad (detection threshold for a static press);
    * where it is touched to about 1-2 mm (two-point discrimination 2-3 mm on the fingertip);
    * the direction of the force (normal and shear: the skin stretches sideways under a sliding object);
    * the start of a slip within 50-100 ms (fast-adapting FA-I afferents) - the grip is tightened before the
      object actually slides away;
    * vibration from a few Hz up to about 400 Hz (FA-II / Pacinian, most sensitive near 250 Hz): a tap, a click.

The sensor: a magnetic elastomer skin read by magnetometers (the lineage of ReSkin, Bhirangi et al., CoRL 2021,
and AnySkin, Bhirangi et al., 2024, both open source): the fingertip pad is cast from soft silicone mixed with
magnetised NdFeB micro-powder; when the pad is pressed or sheared, its field changes, and two 3-axis
magnetometers (Melexis MLX90393) in line on a small board under the pad measure that change (a human-sized
distal phalanx is only ~18 mm long and 11 mm thick: two fit, three do not).  A small learned or
calibrated model turns the 6 readings into normal force, shear force and contact position along the finger.  The pad's outer
0.3 mm skin is carbon-black-loaded conductive silicone, grounded through the existing PhotoMOS switch, so the
capacitive touchscreen sees the finger like a human finger.

The numbers below are design targets for that sensor after calibration (ReSkin / AnySkin report forces in this
range with similar parts); they must be checked on the built fingertip (docs/TOUCH.md has the procedure).
The simulator (sim/tactile.py) uses exactly these numbers, so the motion code is tested against them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class HumanTouch:
    """Reference: the human fingertip (adult, index finger pad)."""
    detect_n: float = 0.010                # static press detection threshold
    locate_mm: float = 1.5                 # localisation of a point touch
    slip_ms: float = 70.0                  # time from slip onset to a grip reaction
    vib_band_hz: Tuple[float, float] = (5.0, 400.0)
    pad_stiffness_n_mm: float = 1.5        # finger pulp, low-force range (non-linear, stiffens with load)
    tap_force_n: Tuple[float, float] = (0.2, 1.0)    # what people use on a touchscreen


@dataclass(frozen=True)
class SkinSensor:
    """The fingertip sensor this project uses (one per sensing fingertip)."""
    magnetometer: str = "Melexis MLX90393 (3-axis, I2C), x 2 in line on an 8 x 4.4 x 0.8 mm board under the pad"
    elastomer: str = ("Smooth-On Ecoflex 00-50 + 30 wt% MQFP-B NdFeB powder (5 um), magnetised through the pad "
                      "thickness after curing; outer 0.3 mm skin: the same silicone + 8 wt% conductive carbon black")
    rate_hz: float = 400.0                  # both sensors, burst mode, fast-mode-plus I2C
    noise_n: float = 0.003                  # 1-sigma noise of the decoded normal force
    shear_noise_n: float = 0.004            # 1-sigma noise of each decoded shear component
    detect_n: float = 0.012                 # contact is reported above this (4 sigma)
    gain_err: float = 0.05                  # +-5 % gain error left after calibration
    drift_n_per_min: float = 0.004          # baseline drift (temperature), removed by re-zeroing off contact
    locate_mm: float = 1.5                  # contact position error (1-sigma) along the finger (across: ~3 mm)
    range_n: float = 8.0                    # saturates above this
    slip_latency_s: float = 0.010           # slip flagged within 4 samples of the shear patch letting go
    pad_stiffness_n_mm: float = 1.6         # cast pad on the printed core (close to finger pulp)
    pad_mu: float = 0.6                     # conductive silicone skin on glass (finger: 0.5-1.0)


HUMAN = HumanTouch()
SKIN = SkinSensor()


def comparison() -> list:
    """Rows (what, human fingertip, this fingertip) for the docs."""
    return [
        ("最小能感到的力", f"{HUMAN.detect_n * 1000:.0f} mN", f"{SKIN.detect_n * 1000:.0f} mN"),
        ("触点位置", f"约 {HUMAN.locate_mm} mm", f"约 {SKIN.locate_mm} mm"),
        ("力的方向（压 + 侧向剪切）", "能", "能（3 轴）"),
        ("开始打滑到反应", f"{HUMAN.slip_ms:.0f} ms", f"{SKIN.slip_latency_s * 1000:.0f} ms 内发现"),
        ("振动 / 敲击", f"{HUMAN.vib_band_hz[0]:.0f}–{HUMAN.vib_band_hz[1]:.0f} Hz", f"采样 {SKIN.rate_hz:.0f} Hz（可感到 200 Hz 以下）"),
        ("指腹软硬", f"约 {HUMAN.pad_stiffness_n_mm} N/mm", f"约 {SKIN.pad_stiffness_n_mm} N/mm"),
        ("触屏", "导电皮肤", "导电硅胶外皮，接地开关控制"),
    ]
