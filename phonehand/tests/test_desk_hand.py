"""Desk edition human hand (desk/hand.py, desk/hand_cad.py): kinematics, CAD, and what the arm can do with it."""
import math

import numpy as np
import pytest

from phonehand.desk import hand as HD


def test_index_servo_travel_fits_scs0009():
    for name, (lo, hi) in HD.servo_travel().items():
        assert hi - lo <= 300.0, (name, lo, hi)          # an SCS0009 turns 300 deg


def test_hand_poses_inside_joint_limits():
    (lo_m, hi_m), (lo_p, hi_p) = HD.LIMITS["index_mcp"], HD.LIMITS["index_pip"]
    for name, (mcp, pip) in HD.POSES.items():
        assert lo_m <= mcp <= hi_m and lo_p <= pip <= hi_p, name


def test_servo_angles_follow_the_loops():
    a0 = HD.servo_angles(0.0, 0.0)
    a1 = HD.servo_angles(30.0, 0.0)
    a2 = HD.servo_angles(30.0, 40.0)
    assert a0 == {"index_mcp": 0.0, "index_pip": 0.0}
    assert math.isclose(a1["index_mcp"], HD.INDEX.joints[0].r_tendon / HD.SPOOL_R * 30.0)
    assert a1["index_pip"] > 0                            # the PIP loop wraps the MCP pass groove too
    assert a2["index_pip"] > a1["index_pip"] and a2["index_mcp"] == a1["index_mcp"]


@pytest.mark.slow
def test_desk_hand_parts_are_valid_single_solids():
    from phonehand.desk import hand_cad as HC
    for name, wp in HC.parts().items():
        sols = wp.solids().vals()
        assert len(sols) == 1 and sols[0].isValid(), name


@pytest.mark.slow
def test_tap_reaches_every_screen_point_on_the_pulp():
    import trimesh
    from phonehand.desk import build as Bd
    from phonehand.model import params as P
    G = Bd.tap_frame()
    F3 = HD.palm_in_flange() @ HD.index_frames(*HD.POSES["tap"])[3]
    pad = Bd.part_mesh("desk_index_pad").copy()
    pad.apply_transform(F3)
    assert abs(float(trimesh.proximity.signed_distance(pad, [G[:3, 3]])[0])) < 0.3   # contact on the silicone pad
    qh, Tp = Bd.hold_pose()
    n, yp, xp, c = Tp[:3, 2], Tp[:3, 1], Tp[:3, 0], Tp[:3, 3]
    sw, sh = P.PHONE.screen
    for i in np.linspace(-sw / 2 + 4, sw / 2 - 4, 3):
        for j in np.linspace(-sh / 2 + 4, sh / 2 - 4, 5):
            r = Bd.tap_q(c + xp * i + yp * j, n, yp, hover=3.0)
            assert r.ok and r.tilt_err < 0.3, (i, j, r.why, r.tilt_err)


@pytest.mark.slow
def test_pinch_on_the_cable_flag_at_port_and_dock():
    from phonehand.desk import analysis as An
    from phonehand.desk import build as Bd
    from phonehand.desk import kin as K
    qh, Tp = Bd.hold_pose()
    for scene, H in (("plug", Bd.port_frame(Tp)), ("dock", Bd.dock_frame())):
        r, g = Bd.grip_head_q(H, return_frame=True)
        assert r.ok and r.tilt_err < 0.3, (scene, r.why, r.tilt_err)
        Hr = H @ K.rotz(math.radians(g["rho_deg"]))
        gc = An.grip_contact(Bd.desk_items(scene, head_out=0.0), Hr)
        assert gc["ok"], (scene, gc)
        assert An.desk_collisions(Bd.desk_items(scene, head_out=0.5)) == [], scene


@pytest.mark.slow
def test_unplug_by_peeling():
    from phonehand.desk import analysis as An
    from phonehand.desk import build as Bd
    qh, Tp = Bd.hold_pose()
    u = An.unplug_check(Tp)
    assert u["ok"], u
    assert An.desk_collisions(Bd.desk_items("peel", head_out=0.5)) == []


@pytest.mark.slow
def test_palm_screws_reachable_with_a_driver():
    """Every shell screw and hub radial screw has a straight 80 mm screwdriver path (desk/analysis.screw_access)."""
    from phonehand.desk import analysis as DA
    for pose in ("rest", "pinch"):
        assert DA.screw_access(pose) == [], pose


@pytest.mark.slow
def test_hand_parts_do_not_collide():
    from phonehand.desk import analysis as DA
    for pose in ("tap", "pinch", "open", "rest"):
        assert DA.hand_self_check(pose) == [], pose


def test_spool_line_anchor_walls():
    from phonehand.desk import analysis as A
    w = A.spool_walls()
    assert w["ok"] and min(w["to_skin_mm"], w["to_spline_bore_mm"], w["to_horn_screw_mm"]) >= 0.8
