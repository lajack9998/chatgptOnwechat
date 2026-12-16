import pytest

from phonehand.sim import e2e


@pytest.mark.slow
def test_calculator_task_closed_loop():
    s = e2e.run(seed=1, calib=5, tasks=e2e.TASKS[:1], verbose=False)
    assert s["tasks_ok"] == 1
    assert s["stray_touches"] == 0
    # the bound documented in DESIGN §5 for the 8-world run (max 2.95 mm; a person's own touch offsets are
    # 2-4 mm): one world's first icon tap from rest lands 1.9-2.4 mm off; the mean must stay near 1 mm
    assert s["tap_err_max_mm"] < 3.0
    assert s["tap_err_mean_mm"] < 1.5
