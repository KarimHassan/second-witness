import numpy as np
import pytest

from ht.hx import calc_Cr


def test_documented_example():
    # Ch = 22*2200 = 48400; Cc = 5.5*4400 = 24200; Cr = 24200/48400 = 0.5
    assert calc_Cr(mh=22.0, mc=5.5, Cph=2200, Cpc=4400.0) == pytest.approx(0.5, rel=1e-12)


def test_hot_stream_is_minimum():
    # Ch = 5.5*4400 = 24200; Cc = 22*2200 = 48400; Cr = 24200/48400 = 0.5
    assert calc_Cr(mh=5.5, mc=22.0, Cph=4400.0, Cpc=2200.0) == pytest.approx(0.5, rel=1e-12)


def test_cold_stream_is_minimum():
    # Ch = 2*4000 = 8000; Cc = 3*1000 = 3000; Cr = 3000/8000 = 0.375
    assert calc_Cr(mh=2.0, mc=3.0, Cph=4000.0, Cpc=1000.0) == pytest.approx(0.375, rel=1e-12)


def test_widely_different_capacity_rates():
    # Ch = 1.5*1000 = 1500; Cc = 4*4180 = 16720; Cr = 1500/16720
    assert calc_Cr(mh=1.5, mc=4.0, Cph=1000.0, Cpc=4180.0) == pytest.approx(1500.0 / 16720.0, rel=1e-12)


def test_non_integer_cold_heat_capacity():
    # Ch = 1*1000 = 1000; Cc = 2*1250.75 = 2501.5; Cr = 1000/2501.5
    assert calc_Cr(mh=1.0, mc=2.0, Cph=1000.0, Cpc=1250.75) == pytest.approx(1000.0 / 2501.5, rel=1e-12)


def test_equal_capacity_rates_give_unity():
    # Ch = 2*3000 = 6000; Cc = 4*1500 = 6000; Cr = 6000/6000 = 1
    assert calc_Cr(mh=2.0, mc=4.0, Cph=3000.0, Cpc=1500.0) == pytest.approx(1.0, rel=1e-12)


def test_swapping_streams_does_not_change_result():
    # C1 = 3*2000 = 6000; C2 = 7*1100 = 7700; Cr = 6000/7700 in either order
    expected = 6000.0 / 7700.0
    assert calc_Cr(mh=3.0, mc=7.0, Cph=2000.0, Cpc=1100.0) == pytest.approx(expected, rel=1e-12)
    assert calc_Cr(mh=7.0, mc=3.0, Cph=1100.0, Cpc=2000.0) == pytest.approx(expected, rel=1e-12)


def test_matches_definition_over_random_inputs():
    rng = np.random.default_rng(12345)
    for _ in range(200):
        mh, mc = rng.uniform(0.01, 100.0, size=2)
        Cph, Cpc = rng.uniform(100.0, 10000.0, size=2)
        # C = m*Cp for each stream; Cr = smaller C / larger C
        C = np.array([mh * Cph, mc * Cpc])
        expected = np.min(C) / np.max(C)
        result = calc_Cr(float(mh), float(mc), float(Cph), float(Cpc))
        assert result == pytest.approx(expected, rel=1e-12)

# LOOKS WRONG: the signature annotates `Cpc` as `int`, I would expect `float`, because the docstring calls it a float in J/kg/K, `Cph` is annotated `float`, and the example passes 4400.0.
