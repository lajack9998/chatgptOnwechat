"""Stereo calibration recovers known intrinsics and baseline from synthetic ChArUco views."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from phonehand.vision import calibrate as C


def _rot(rx, ry, rz):
    return cv2.Rodrigues(np.array([rx, ry, rz], float))[0]


def _view(img, ppm, K, R, t, size):
    S = np.diag([1.0 / ppm, 1.0 / ppm, 1.0])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_AREA, borderValue=255)


def test_stereo_calibration_recovers_rig():
    size = (1280, 720)
    f = 1000.0
    K = np.array([[f, 0, 640.0], [0, f, 360.0], [0, 0, 1]])
    ppm = 8000.0
    img = C.board_image(px_per_m=ppm)
    bw, bh = C.SQUARES[0] * C.SQUARE_M, C.SQUARES[1] * C.SQUARE_M
    R_rl = _rot(0.0, math.radians(-2.0), 0.0)
    t_rl = np.array([-0.063, 0.0, 0.0])
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(14):
        Rb = _rot(*rng.uniform(-0.45, 0.45, 2), rng.uniform(-0.3, 0.3))
        c = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.02, 0.02), rng.uniform(0.40, 0.55)])
        tb = c - Rb @ np.array([bw / 2, bh / 2, 0.0])          # board centre at c
        il = _view(img, ppm, K, Rb, tb, size)
        ir = _view(img, ppm, K, R_rl @ Rb, R_rl @ tb + t_rl, size)
        pairs.append((il, ir))
    res = C.calibrate_stereo(pairs, size)
    assert res["views"]["both"] >= 8
    for side in ("left", "right"):
        Ke = np.array(res[side]["K"])
        assert abs(Ke[0, 0] / f - 1) < 0.01 and abs(Ke[1, 1] / f - 1) < 0.01, Ke
        assert abs(Ke[0, 2] - 640) < 5 and abs(Ke[1, 2] - 360) < 5, Ke
        assert res[side]["rms_px"] < 0.5
    assert abs(res["baseline_mm"] - 63.0) < 1.0, res["baseline_mm"]
    assert res["stereo_rms_px"] < 0.5


def test_calibration_file_loads_into_the_eye_models(tmp_path):
    """eyes_calib.json -> two Camera models with the measured intrinsics and the measured baseline."""
    import json
    import numpy as np
    from phonehand.vision.camera import stereo_from_calibration
    K = [[3000.0, 0, 1920.0], [0, 3000.0, 1080.0], [0, 0, 1]]
    c = {"image_size": [3840, 2160], "left": {"K": K, "dist": [0.01, 0, 0, 0, 0]},
         "right": {"K": K, "dist": [0.02, 0, 0, 0, 0]}, "R_left_right": np.eye(3).tolist(),
         "t_left_right_m": [-0.063, 0.0, 0.0]}
    p = tmp_path / "eyes_calib.json"
    p.write_text(json.dumps(c))
    l, r = stereo_from_calibration(str(p), np.eye(4))
    assert np.allclose(l.K, K) and np.allclose(r.K, K)
    assert np.allclose(r.T_world_cam[:3, 3], [63.0, 0.0, 0.0])
