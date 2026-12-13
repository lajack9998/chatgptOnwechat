import numpy as np

from phonehand.model import params as P
from phonehand.motion.tendon import JOINTS, SERVO_IDS, ArmMap, DevLinkage, coupling_matrix, joint_limits


def test_servo_ids_unique():
    ids = list(SERVO_IDS.values())
    assert len(ids) == len(set(ids))


def test_arm_map_round_trip():
    rng = np.random.default_rng(1)
    m = ArmMap("right", shoulder=True)
    lo, hi = joint_limits(with_shoulder=True)
    worst = 0.0
    for _ in range(100):
        q = lo + (hi - lo) * rng.random(len(lo))
        q2 = m.from_servo(m.to_servo(q))
        worst = max(worst, float(np.max(np.abs(q2 - q))))
    assert worst < 0.5          # quantisation of 4096-step / 1024-step servos through the tendon ratios


def test_coupling_is_upper_triangular_per_finger():
    names, C = coupling_matrix()
    i = names.index("index_mcp")
    assert C[i, JOINTS.index("index_pip")] == 0.0       # the MCP loop does not see the PIP


def test_dev_linkage_monotonic_and_strong():
    d = DevLinkage()
    devs = np.linspace(P.WRIST.dev_lo, P.WRIST.dev_hi, 41)
    a = np.array([d.servo_angle(x) for x in devs])
    assert np.all(np.isfinite(a)) and np.all(np.abs(a) <= 90)
    r = np.gradient(a, devs)
    assert np.all(r > 1.5)      # >= 1.5 x servo torque at the wrist everywhere in the range
