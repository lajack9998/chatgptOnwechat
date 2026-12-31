"""The real STS3215 (model/sts3215.py) against what the editions are built around."""
import pytest

from phonehand.model import sts3215 as SV


def test_datasheet_relations():
    assert SV.NEAR + SV.FAR == pytest.approx(SV.L)
    assert SV.PLATE < SV.TABS < SV.FRONT_LOW < SV.REAR_LOW < SV.REAR_TABS < SV.REAR_PLATE < SV.POST < SV.PLUG_BACK
    assert SV.HORN_T > SV.PLATE                      # the horn's rear is inside the relief around the shaft


@pytest.mark.slow
def test_desk_arm_takes_the_real_servo():
    from phonehand.desk import fit
    r = fit.run()
    assert r["ok"], r["bad"]
