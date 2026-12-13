"""Human charging habits: when a person plugs the phone in and when they pull the cable out.

Field studies of smartphone charging (e.g. Ferreira et al., "Understanding human-smartphone concerns: a
study of battery life", Pervasive 2011; Banerjee et al., "Users and batteries: interactions and adaptive
energy management in mobile systems", UbiComp 2007) report that:
  * charging is started at widely spread battery levels, typically around 30-50 %, rarely waiting for
    the low-battery warning, and many sessions are short opportunistic top-ups;
  * a large share of sessions run to (or past) full, others are interrupted at a random level because
    the person has to go;
  * the low-battery warning makes most people plug in soon after.

`ChargingHabit` turns that into a seeded stochastic policy.  It only sees what a person sees (battery
percentage and the charging bolt in the status bar, a low-battery dialog) and returns a decision; the hand
then physically plugs or unplugs the magnetic cable.  Nothing here touches the phone's software.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ChargingHabit:
    seed: int = 0
    plug_level_mean: float = 0.40          # level at which this person usually reaches for the cable
    plug_level_sd: float = 0.15
    full_charge_p: float = 0.55            # share of sessions left until full
    topup_range: Tuple[float, float] = (0.60, 0.95)
    opportunistic_per_h: float = 0.15      # random "cable is right here" top-ups while not low
    leave_per_h: float = 0.30              # random unplugging while charging ("have to go")
    warn_plug_p: Tuple[float, float] = (0.85, 0.97)   # plug after the 20 % / 10 % warning
    linger_full_min: Tuple[float, float] = (2.0, 40.0)  # left on the charger after 100 % (minutes)
    log: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._new_cycle()
        self._t = None
        self._full_since: Optional[float] = None

    def _new_cycle(self) -> None:
        r = self.rng
        self.plug_at = float(np.clip(r.normal(self.plug_level_mean, self.plug_level_sd), 0.08, 0.85))
        self.unplug_at = 1.0 if r.random() < self.full_charge_p else float(r.uniform(*self.topup_range))
        self.linger_s = 60.0 * float(r.uniform(*self.linger_full_min))

    def decide(self, t_battery_s: float, level: float, charging: bool, dialog: Optional[str] = None) -> Optional[str]:
        """t_battery_s: battery-clock time (s, includes any simulation time scale); level 0..1 as read from
        the status bar; charging: bolt visible.  Returns 'plug', 'unplug' or None."""
        dt_h = 0.0 if self._t is None else max(0.0, t_battery_s - self._t) / 3600.0
        self._t = t_battery_s
        r = self.rng
        if not charging:
            self._full_since = None
            if dialog and "low" in dialog.lower():
                p = self.warn_plug_p[1] if "10%" in dialog else self.warn_plug_p[0]
                if r.random() < p:
                    return self._go("plug", f"low-battery warning at {level:.0%}")
            if level <= self.plug_at:
                return self._go("plug", f"battery {level:.0%} <= personal threshold {self.plug_at:.0%}")
            if level < 0.85 and r.random() < 1.0 - math.exp(-self.opportunistic_per_h * dt_h):
                return self._go("plug", f"opportunistic top-up at {level:.0%}")
            return None
        if level >= 0.995:
            self._full_since = t_battery_s if self._full_since is None else self._full_since
            if self.unplug_at >= 1.0 and t_battery_s - self._full_since >= self.linger_s:
                return self._go("unplug", "full, picked the phone up")
        if self.unplug_at < 1.0 and level >= self.unplug_at:
            return self._go("unplug", f"top-up to {level:.0%} is enough")
        if r.random() < 1.0 - math.exp(-self.leave_per_h * dt_h):
            return self._go("unplug", f"has to go, unplugged at {level:.0%}")
        return None

    def _go(self, what: str, why: str) -> str:
        self.log.append(f"{what}: {why}")
        if what == "unplug":
            self._new_cycle()
        return what
