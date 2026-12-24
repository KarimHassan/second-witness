import numpy as np
import pytest

from ht.hx import calc_Cr


def test_documented_example():
    # Ch = 22*2200 = 48400; Cc = 5.5*4400 = 24200; Cr = 24200/48400 = 0.5
    assert calc_Cr(mh=22.0, mc=5.5, Cph=2200.0, Cpc=4400.0) == pytest.approx(0.5, rel=1e-12)


def test_cold_stream_is_minimum():
    # Ch = 1.5*4180 = 6270; Cc = 2*1005 = 2010; Cr = 2010/6270 = 67/209
    assert calc_Cr(mh=1.5, mc=2.0, Cph=4180.0, Cpc=1005.0) == pytest.approx(67 / 209, rel=1e-12)


def test_hot_stream_is_minimum():
    # Ch = 2*1005 = 2010; Cc = 1.5*4180 = 6270; Cr = 2010/6270 = 67/209
    assert calc_Cr(mh=2.0, mc=1.5, Cph=1005.0, Cpc=4180.0) == pytest.approx(67 / 209, rel=1e-12)


def test_equal_capacity_rates():
    # Ch = 2*3000 = 6000; Cc = 3*2000 = 6000; Cr = 6000/6000 = 1
    assert calc_Cr(mh=2.0, mc=3.0, Cph=3000.0, Cpc=2000.0) == pytest.approx(1.0, rel=1e-12)


def test_non_integer_heat_capacities():
    # Ch = 3*2000.5 = 6001.5; Cc = 2*4000.75 = 8001.5; Cr = 6001.5/8001.5
    assert calc_Cr(mh=3.0, mc=2.0, Cph=2000.5, Cpc=4000.75) == pytest.approx(6001.5 / 8001.5, rel=1e-12)


def test_integer_inputs_give_true_division():
    # Ch = 1*1000 = 1000; Cc = 3*1000 = 3000; Cr = 1000/3000 = 1/3
    assert calc_Cr(mh=1, mc=3, Cph=1000, Cpc=1000) == pytest.approx(1 / 3, rel=1e-12)


def test_very_large_capacity_rate_tends_to_zero():
    # Ch = 1*1e15 = 1e15; Cc = 1*1000 = 1000; Cr = 1000/1e15 = 1e-12
    assert calc_Cr(mh=1.0, mc=1.0, Cph=1e15, Cpc=1000.0) == pytest.approx(1e-12, rel=1e-12, abs=0.0)


def test_one_stationary_stream():
    # Ch = 0*4000 = 0; Cc = 2*1000 = 2000; Cr = 0/2000 = 0
    assert calc_Cr(mh=0.0, mc=2.0, Cph=4000.0, Cpc=1000.0) == 0.0


def test_swapping_streams_leaves_ratio_unchanged():
    # C1 = 0.7*2300 = 1610; C2 = 1.9*4100 = 7790; Cr = 1610/7790 = 161/779
    forward = calc_Cr(mh=0.7, mc=1.9, Cph=2300.0, Cpc=4100.0)
    swapped = calc_Cr(mh=1.9, mc=0.7, Cph=4100.0, Cpc=2300.0)
    assert forward == pytest.approx(161 / 779, rel=1e-12)
    assert swapped == pytest.approx(161 / 779, rel=1e-12)


def test_ratio_is_independent_of_common_flow_scaling():
    # Ch = k*2*3000 = 6000k; Cc = k*1*1500 = 1500k; Cr = 1500/6000 = 0.25
    scales = np.array([1e-3, 1.0, 1e3])
    results = [calc_Cr(mh=2.0 * k, mc=1.0 * k, Cph=3000.0, Cpc=1500.0) for k in scales]
    np.testing.assert_allclose(results, 0.25, rtol=1e-12)

# NOT SETTLED: When both flow rates are zero, Cmin/Cmax is 0/0; should the function raise, return NaN, or return a chosen limiting value?
