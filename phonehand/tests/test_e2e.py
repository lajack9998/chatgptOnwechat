import pytest

from phonehand.sim import e2e


@pytest.mark.slow
def test_calculator_task_closed_loop():
    s = e2e.run(seed=1, calib=5, tasks=e2e.TASKS[:1], verbose=False)
    assert s["tasks_ok"] == 1
    assert s["stray_touches"] == 0
    # bounds from the 8-world run in DESIGN §5 (all worlds: mean 0.84 mm, max 2.52 mm; a person's own touch
    # offsets are 2-4 mm); this world's calculator task alone: mean 0.99 mm, max 2.24 mm
    assert s["tap_err_max_mm"] < 3.0
    assert s["tap_err_mean_mm"] < 1.5
