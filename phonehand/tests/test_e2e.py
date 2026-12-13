import pytest

from phonehand.sim import e2e


@pytest.mark.slow
def test_calculator_task_closed_loop():
    s = e2e.run(seed=1, calib=5, tasks=e2e.TASKS[:1], verbose=False)
    assert s["tasks_ok"] == 1
    assert s["tap_err_max_mm"] < 1.5
