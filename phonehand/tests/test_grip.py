"""Grip squeeze of the holding hand (motion/grip): the controller's numbers and the servo commands it writes."""
import os

import numpy as np
import pytest

from phonehand.analysis import checks as C
from phonehand.model import params as P
from phonehand.motion import grip as GR

HAVE_MODEL = os.path.exists(GR.MODEL_PATH)


def test_tendon_constants_match_the_analysis():
    assert GR.MU_SHEATH == C.MU_SHEATH and GR.MU_GROOVE == C.MU_GROOVE
    assert GR.SHEATH_BEND_DEG == sum(C.SHEATH_BEND_DEG.values())


def test_loop_tensions_reproduce_the_joint_torques():
    M = {"fingers": ["index"]}
    T = GR.loop_tensions(M, [0.2, 0.1])
    f = P.FINGERS["index"]
    sheath = np.exp(-GR.MU_SHEATH * np.radians(GR.SHEATH_BEND_DEG))
    groove = np.exp(-GR.MU_GROOVE * np.radians(f.joints[0].hi))
    tau_pip = T["index_pip"] * sheath * groove * f.joints[1].r_tendon / 1000
    tau_mcp = sheath * (T["index_mcp"] * f.joints[0].r_tendon + T["index_pip"] * f.r_pass) / 1000
    assert tau_pip == pytest.approx(0.1) and tau_mcp == pytest.approx(0.2)


def test_servo_commands_overtravel_with_a_capped_torque_limit():
    from phonehand.motion.tendon import SERVO_IDS
    M = {"fingers": ["index", "middle"]}
    contact = {SERVO_IDS[k]: 2048 for k in ("index_mcp", "index_pip", "middle_mcp", "middle_pip")}
    cmd = GR.servo_commands(M, [0.1, 0.05, -0.02, 5.0], contact)        # the last one far above the cap
    over = round(GR.OVERTRAVEL_DEG / 360 * P.STS3215.steps_per_rev)
    for loop, T in GR.loop_tensions(M, [0.1, 0.05, -0.02, 5.0]).items():
        frac, goal = cmd[SERVO_IDS[loop]]
        assert 0 <= frac <= P.TENDON_TORQUE_FRAC
        assert goal == 2048 + (over if T >= 0 else -over)
    assert cmd[SERVO_IDS["middle_pip"]][0] == P.TENDON_TORQUE_FRAC


@pytest.mark.skipif(not HAVE_MODEL, reason="out/grip_model.json is written by analysis.checks")
def test_the_controller_grips_harder_for_a_far_corner_than_for_the_middle():
    ctl = GR.GripController()
    hold = ctl.level("hold")
    assert hold.ok and hold.use <= GR.USE_LIMIT["hold"]
    mid = ctl.for_touch(("tap", 0.0, 0.0))
    corner = ctl.for_touch(("tap", 29.0, 66.5))
    assert mid.ok and corner.ok and corner.use > mid.use > hold.use
    sw = ctl.for_touch(("swipe", 29.0, 66.5, 29.0, 46.5))
    assert sw.ok and sw.use <= 1.0


@pytest.mark.skipif(not HAVE_MODEL, reason="out/grip_model.json is written by analysis.checks")
def test_a_brace_with_a_touch_logs_its_squeeze():
    from phonehand.motion.hold import LiveHold
    h = LiveHold(record=False)
    h.brace(1.0, 1.4, ("tap", 10.0, 20.0))
    h.brace(2.0, 2.4)                                   # no touch info: sway brace only
    assert len(h.squeeze_log) == 1 and h.squeeze_log[0]["ok"]
