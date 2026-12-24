"""Human charging habits: when a person plugs the phone in and when they pull the cable out.

Field studies of smartphone charging (e.g. Ferreira et al., "Understanding human-smartphone concerns: a
study of battery life", Pervasive 2011; Banerjee et al., "Users and batteries: interactions and adaptive
energy management in mobile systems", UbiComp 2007) report that:
  * charging is started at widely spread battery levels, typically around 30-50 % when the person sets
    out to charge, rarely waiting for the low-battery warning, and many sessions are short opportunistic
    top-ups (with those included the median plug level of this policy is ~60 %, 10-90 % range ~35-80 %);
  * a large share of sessions run to (or past) full, others are interrupted at a random level because
    the person has to go;
  * the low-battery warning makes most people plug in soon after;
  * the dominant session is the long overnight charge: most people plug in at bedtime and pull the cable
    out in the morning when they pick the phone up.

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
    overnight_p: float = 0.8               # plugs in at bedtime
    bedtime_h: Tuple[float, float] = (22.5, 24.5)
    wake_h: Tuple[float, float] = (6.5, 8.0)
    log: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._new_cycle()
        self._t = None
        self._full_since: Optional[float] = None
        self._dialog_seen: Optional[str] = None      # the alert currently on screen (decided once per alert)
        self._night_charge = False                   # plugged in for the night
        self._night_decided: Optional[int] = None    # which night the bedtime decision was drawn for
        self._night_yes = False                      # and what it was
        self._retry_after = -1e18                    # after a fumbled plug / unplug, wait before trying again
        self._last_night_plug = False                # the last 'plug' was the bedtime one
        self._night_plug_due = False                 # the bedtime plug failed: plug at the next glance

    def _new_cycle(self) -> None:
        r = self.rng
        self.plug_at = float(np.clip(r.normal(self.plug_level_mean, self.plug_level_sd), 0.08, 0.85))
        self.unplug_at = 1.0 if r.random() < self.full_charge_p else float(r.uniform(*self.topup_range))
        self.linger_s = 60.0 * float(r.uniform(*self.linger_full_min))

    def night(self, day: int) -> Tuple[float, float]:
        """(bedtime, wake time) in hours for this day; they vary a little from day to day."""
        r = np.random.default_rng((self.seed, 7, day))
        return float(r.uniform(*self.bedtime_h)), float(r.uniform(*self.wake_h))

    def decide(self, t_battery_s: float, level: float, charging: bool, dialog: Optional[str] = None,
               day: int = 0, bedtime: bool = False, hour: Optional[float] = None) -> Optional[str]:
        """t_battery_s: battery-clock time (s, includes any simulation time scale); level 0..1 as read from
        the status bar; charging: bolt visible; dialog: a system alert seen on screen; bedtime: the person is
        about to put the phone away for the night (day: which night); hour: local time of day, if known (a
        glance in the middle of the night does not take the phone off its overnight charge).
        Returns 'plug', 'unplug' or None."""
        dt_h = 0.0 if self._t is None else max(0.0, t_battery_s - self._t) / 3600.0
        self._t = t_battery_s
        r = self.rng
        if t_battery_s < self._retry_after and not bedtime:
            return None
        if not charging:
            self._full_since = None
            self._night_charge = False
            if self._night_plug_due:
                # the bedtime plug was fumbled: the person tries again (at the next glance, a few minutes on)
                self._night_charge = True
                return self._go("plug", f"bedtime plug failed earlier, trying again at {level:.0%}", level,
                                night=True)
            if bedtime:
                if self._night_decided != day:
                    self._night_decided = day
                    self._night_yes = r.random() < self.overnight_p
                    if self._night_yes:
                        self._night_charge = True
                        return self._go("plug", f"bedtime, charging overnight from {level:.0%}", level,
                                        night=True)
                elif self._night_yes and level < 0.95:
                    self._night_charge = True
                    return self._go("plug", f"charging stopped in the night at {level:.0%}, back on", level, night=True)
                if level <= 0.20:                            # never let it run down until the morning
                    self._night_charge = True
                    return self._go("plug", f"low at night ({level:.0%})", level, night=True)
                return None
            if dialog and "low" in dialog.lower():
                if dialog != self._dialog_seen:              # a person reacts to the alert once
                    self._dialog_seen = dialog
                    p = self.warn_plug_p[1] if "10%" in dialog else self.warn_plug_p[0]
                    if r.random() < p:
                        return self._go("plug", f"low-battery warning at {level:.0%}", level)
            else:
                self._dialog_seen = None
            if level <= self.plug_at:
                return self._go("plug", f"battery {level:.0%} <= personal threshold {self.plug_at:.0%}", level)
            if level < 0.85 and r.random() < 1.0 - math.exp(-self.opportunistic_per_h * dt_h):
                return self._go("plug", f"opportunistic top-up at {level:.0%}", level)
            return None
        if bedtime:
            self._night_charge = True                       # already on the cable: leave it for the night
            return None
        if self._night_charge:
            if hour is not None and self._is_night(hour):
                return None                                 # a glance at 2 am: the phone stays on the charger
            # first pick-up in the morning: the phone comes off the charger
            self._night_charge = False
            self._full_since = None
            return self._go("unplug", f"morning, took the phone off the charger at {level:.0%}")
        if level >= 0.995:
            self._full_since = t_battery_s if self._full_since is None else self._full_since
            if self.unplug_at >= 1.0 and t_battery_s - self._full_since >= self.linger_s:
                return self._go("unplug", "full, picked the phone up")
        if self.unplug_at < 1.0 and level >= self.unplug_at:
            return self._go("unplug", f"top-up to {level:.0%} is enough")
        if r.random() < 1.0 - math.exp(-self.leave_per_h * dt_h):
            return self._go("unplug", f"has to go, unplugged at {level:.0%}")
        return None

    def on_failed(self, what: str, t_battery_s: float, wait_s: Tuple[float, float] = (300.0, 1200.0)) -> None:
        """The hand could not do it (cable fumbled, port out of reach): try again a few minutes later, as a
        person would, rather than at once."""
        self._retry_after = t_battery_s + float(self.rng.uniform(*wait_s))
        self.log.append(f"{what} failed, will try again later")
        if what == "unplug":
            self._night_charge = False
        elif what == "plug":
            self._night_charge = False
            self._night_plug_due = self._last_night_plug

    def _is_night(self, hour: float) -> bool:
        h = hour % 24.0
        return h >= self.bedtime_h[0] or h < self.wake_h[0]

    def _go(self, what: str, why: str, level: Optional[float] = None, night: bool = False) -> str:
        self.log.append(f"{what}: {why}")
        if what == "plug":
            self._last_night_plug, self._night_plug_due = night, False
        if what == "unplug":
            self._new_cycle()
        elif level is not None and self.unplug_at < 1.0:
            # a person who plugs in for a top-up means to gain something: the level they will be content with
            # is decided now, at least 10-30 points above where they plug in (never "plug in, pull out")
            gain = float(self.rng.uniform(0.10, 0.30))
            self.unplug_at = min(1.0, max(self.unplug_at, level + gain))
            if self.unplug_at >= 0.995:
                self.unplug_at = 1.0
        return what
