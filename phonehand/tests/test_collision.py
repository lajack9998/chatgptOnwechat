import numpy as np

from phonehand.motion.collision import collisions, seg_seg_dist, thumb_ok


def test_segment_distance():
    a = np.array([0.0, 0, 0]); b = np.array([10.0, 0, 0])
    c = np.array([5.0, 3, 0]); d = np.array([5.0, 3, 10])
    assert abs(seg_seg_dist(a, b, c, d) - 3.0) < 1e-9


def test_rest_hand_is_collision_free():
    q = {d: (0.0, 0.0, 0.0) for d in ("index", "middle", "ring", "little")}
    q["thumb"] = (20.0, 0.0, 10.0, 10.0)
    assert collisions(q) == []
    assert thumb_ok((20.0, 0.0, 10.0, 10.0))
