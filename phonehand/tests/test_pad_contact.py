"""The fingertip contact (kinematics.pad_contact) is the CAD pad's lowest point along the pressing direction."""
import os

import numpy as np
import pytest
import trimesh

from phonehand.model.kinematics import DIGITS, pad_contact

STL = os.path.join(os.path.dirname(os.path.dirname(__file__)), "out", "stl", "right")


@pytest.mark.parametrize("digit", DIGITS)
def test_contact_is_the_lowest_point_of_the_built_pad(digit):
    m = trimesh.load(os.path.join(STL, f"{digit}_pad.stl"))
    V = np.asarray(m.vertices, float)
    for tilt in (0.0, 20.0, 45.0, 60.0, 80.0, 95.0, 105.0):     # the grip presses the edge at up to ~100 deg
        for side in (-40.0, 0.0, 40.0):
            t, s = np.radians(tilt), np.radians(side)
            g = np.array([np.sin(t) * np.cos(s), np.sin(s), -np.cos(t) * np.cos(s)])
            p = pad_contact(digit, g)
            # as low along g as the built pad goes (a stale model/pad_surface.npz fails this)
            assert abs((V @ g).max() - p @ g) < 0.06, (digit, tilt, side)


def test_a_steep_tap_lands_on_the_rounded_tip():
    # the pulp's lowest point (x = 0.62 L) is the contact only for a nearly flat finger; at 55 deg the index
    # meets the glass with its rounded tip, ~6 mm further out
    t = np.radians(55.0)
    p = pad_contact("index", [np.sin(t), 0.0, -np.cos(t)])
    assert p[0] > 16.5
