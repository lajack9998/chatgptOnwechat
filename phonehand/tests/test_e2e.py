import pytest

from phonehand.sim import e2e


@pytest.mark.slow
def test_calculator_task_closed_loop():
    s = e2e.run(seed=1, calib=5, tasks=e2e.TASKS[:1], verbose=False)
    assert s["tasks_ok"] == 1
    assert s["stray_touches"] == 0
    # bounds from the 8-world run in DESIGN §5 (all worlds: mean 0.96 mm, max 2.62 mm; a person's own touch
    # offsets are 2-4 mm).  The mean of one world's single task carries that world's phone-pose estimation
    # error: this world's calculator keys (bottom of the screen) land 1.5-2.5 mm off, mean 1.78 mm, while the
    # 8-world mean is under 1 mm - so the single-world mean is bounded at 2.0 mm, the max at 3.0 mm
    assert s["tap_err_max_mm"] < 3.0
    assert s["tap_err_mean_mm"] < 2.0
