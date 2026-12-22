"""Physical model of the magnetic charging cable for the closed-loop simulation.

States of the cable head:
    docked      held by the dock's steel disc (fixed pose)
    held        pinched by the right hand (pose follows the hand; the grasp offset is what the pinch
                actually achieved, not the nominal one)
    attached    snapped onto the phone's magnetic tip (follows the moving, hand-held phone); it may be
                held at the same time
    dropped     released anywhere else: it hangs on its cable (the task has failed)

Magnetic capture: face within CAPTURE_MM of the port tip and axis within CAPTURE_DEG -> the magnet pulls
the head home and power flows (the phone then negotiates and shows charging).  Break-away: pulling the
held head more than PULL_MM back along the port axis needs BREAKAWAY_N, which also tugs the phone in the
holding hand.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..model import charger as CH


@dataclass
class CableSim:
    state: str = "docked"
    T_palm_head: Optional[np.ndarray] = None       # grasp, while held
    attached: bool = False
    log: List[str] = field(default_factory=list)
    pull_n: float = 0.0                            # current pull on the phone (N, along the port axis)
    _dropped: Optional[np.ndarray] = None
    T_port_head: np.ndarray = field(default_factory=lambda: np.eye(4))   # roll of the head about the port axis
    _rearm: bool = True                            # capture possible (False right after a break-away)
    snapped: bool = False                          # a capture since the hand last felt for one
    slip_mm: float = 0.0                           # largest distance of the pinch point from the pads' centre so far

    def head_pose(self, arm) -> np.ndarray:
        if self.attached:                       # the magnet holds it on the port (the hand may hold it too)
            return self._port_frame(arm) @ self.T_port_head
        if self.state == "held":
            return arm.palm_world() @ self.T_palm_head
        if self.state == "docked":
            return CH.DOCK_HEAD.copy()
        return self._dropped

    @staticmethod
    def _port_frame(arm) -> np.ndarray:
        T = arm.true_phone_world()
        p, out = T[:3, :3] @ CH.PORT + T[:3, 3], T[:3, :3] @ CH.PORT_OUT
        z = -out
        x = T[:3, 0]
        H = np.eye(4)
        H[:3, 0], H[:3, 1], H[:3, 2], H[:3, 3] = x, np.cross(z, x), z, p
        return H

    # ------------------------------------------------------------------ hand events
    def pinch(self, arm) -> bool:
        """The pinch closes: grasps the head if the sleeve is between the pads."""
        if self.state == "held":
            return True
        H = self.head_pose(arm)
        Pm = arm.palm_world()
        want = Pm @ CH.head_in_palm(self._phi_guess(Pm, H))
        # the sleeve must lie between the pads: pinch point within 2.5 mm along the pads' faces (3 mm in all) and the
        # head axis within 20 deg of the intended one (soft silicone pads and the sleeve flats centre it)
        g = CH.grip_point_in_head()
        mid_now = H[:3, :3] @ g + H[:3, 3]
        mid_want = want[:3, :3] @ g + want[:3, 3]
        a = want[:3, 0]
        lateral = (mid_now - mid_want) - a * ((mid_now - mid_want) @ a)
        off = np.linalg.norm(mid_now - mid_want)
        ang = math.degrees(math.acos(np.clip(H[:3, 2] @ want[:3, 2], -1, 1)))
        if off > 3.0 or np.linalg.norm(lateral) > 2.5 or ang > 20.0:
            self.log.append(f"pinch missed the sleeve (offset {off:.1f} mm, along the pad faces {np.linalg.norm(lateral):.1f} mm, "
                            f"{ang:.0f} deg)")
            return False
        self.T_palm_head = np.linalg.inv(Pm) @ H        # the grasp is wherever the sleeve actually was
        prev = self.state
        self.state = "held"
        self.log.append(f"pinched the head ({prev}, offset {off:.1f} mm, along the pad faces {np.linalg.norm(lateral):.1f} mm)")
        return True

    @staticmethod
    def _phi_guess(Pm: np.ndarray, H: np.ndarray) -> float:
        """Grasp angle about the pinch axis that best matches the head's current axis."""
        best, bphi = None, 0.0
        for phi in np.arange(-180.0, 180.0, 2.0):
            z = (Pm @ CH.head_in_palm(phi))[:3, 2]
            d = -(z @ H[:3, 2])
            if best is None or d < best:
                best, bphi = d, phi
        return float(bphi)

    def release(self, arm) -> str:
        """The pinch opens."""
        if self.state != "held":
            return self.state
        H = arm.palm_world() @ self.T_palm_head
        self.T_palm_head = None
        if self.attached:
            self.state = "attached"
        elif self._near(H, CH.DOCK_HEAD, 4.0, 20.0):
            self.state = "docked"
        else:
            self.state = "dropped"
            self._dropped = H
        self.log.append(f"released -> {self.state}")
        return self.state

    def _check_slip(self) -> bool:
        """The pads can only slide as far as the sleeve's flag reaches (9 mm behind the pinch point, 16 mm ahead,
        7 mm to either side, less the pads' contact margin): beyond, the head has been pushed out of the pinch (it
        stays on the magnet, if attached, but the hand no longer holds it)."""
        if self.state != "held" or self.T_palm_head is None:
            return False
        on, w, v = CH.pads_on_flag(self.T_palm_head)
        d = math.hypot(w, v)
        self.slip_mm = max(self.slip_mm, d)
        if on:
            return False
        self.T_palm_head = None
        self.state = "attached"                    # only ever called with the head on the magnet
        self.log.append(f"slid out of the pinch (pads {w:+.1f} mm along / {v:+.1f} mm across the flag) -> {self.state}")
        return True

    @staticmethod
    def _near(H: np.ndarray, T: np.ndarray, d_mm: float, a_deg: float) -> bool:
        d = np.linalg.norm(H[:3, 3] - T[:3, 3])
        a = math.degrees(math.acos(np.clip(H[:3, 2] @ T[:3, 2], -1, 1)))
        return d <= d_mm and a <= a_deg

    # ------------------------------------------------------------------ physics per step
    def update(self, arm, t: float) -> None:
        # plugged in and let go: the cable's own weight hangs from the port (a light, steady tug along the
        # port axis that the holding hand takes up, as with a real cable)
        self.pull_n = CH.DRAPE_N if self.attached else 0.0
        if self.state != "held":
            return
        Hh = arm.palm_world() @ self.T_palm_head
        port = self._port_frame(arm)
        d_axis = float((port[:3, 3] - Hh[:3, 3]) @ port[:3, 2])        # >0: face short of the tip
        lat = np.linalg.norm((port[:3, 3] - Hh[:3, 3]) - port[:3, 2] * d_axis)
        ang = math.degrees(math.acos(np.clip(Hh[:3, 2] @ port[:3, 2], -1, 1)))
        if not self.attached:
            if not self._rearm:
                # just pulled off: the hand is carrying the head away; the magnet cannot win against the
                # pinch until the head comes back from beyond its reach
                if d_axis > CH.CAPTURE_MM + 1.0 or lat > 3.0:
                    self._rearm = True
                return
            if -1.0 <= d_axis <= CH.CAPTURE_MM and lat <= 1.5 and ang <= CH.CAPTURE_DEG:
                self.attached = True
                # the magnet pulls the face onto the tip and lines the axis up; the round head keeps the
                # roll it arrived with (so the sleeve's flag stays where the hand left it)
                xr = port[:3, :3].T @ Hh[:3, 0]
                roll = math.atan2(xr[1], xr[0])
                c, s_ = math.cos(roll), math.sin(roll)
                self.T_port_head = np.eye(4)
                self.T_port_head[:2, :2] = [[c, -s_], [s_, c]]
                # the last few mm the magnet pulls the head home: the soft silicone pads let it slide in the
                # pinch, so the grasp is now wherever the seated head is
                self.T_palm_head = np.linalg.inv(arm.palm_world()) @ (port @ self.T_port_head)
                arm.phone.set_power(True, t)
                self.snapped = True
                self.log.append(f"magnet captured (gap {d_axis:.1f} mm, lateral {lat:.1f} mm, {ang:.0f} deg)")
                self._check_slip()
        else:
            # held and attached: pulling back loads the joint until it breaks away
            back = d_axis                          # face pulled back behind the port tip
            if back < 0:
                # pushed on into the port's stop: the head cannot go further, it slides back in the soft pinch
                # pads (as the magnet seat comes home) - the grasp moves, not the phone
                Hs = Hh.copy()
                Hs[:3, 3] = Hh[:3, 3] + port[:3, 2] * back
                self.T_palm_head = np.linalg.inv(arm.palm_world()) @ Hs
                back = 0.0
                if self._check_slip():
                    return
            if back > 0:
                self.pull_n = min(CH.BREAKAWAY_N, CH.BREAKAWAY_N * back / CH.PULL_MM)
            if back > CH.PULL_MM or lat > 4.0:
                self.attached = False
                self._rearm = False
                arm.phone.set_power(False, t)
                self.log.append(f"broke away (pulled {back:.1f} mm, lateral {lat:.1f} mm)")
