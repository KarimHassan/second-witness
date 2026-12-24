import numpy as np
import pytest

from ht.hx import calc_Cr


def test_documented_example():
    # Ch = 22*2200 = 48400; Cc = 5.5*4400 = 24200; Cr = 24200/48400 = 0.5
    assert calc_Cr(mh=22.0, mc=5.5, Cph=2200.0, Cpc=4400.0) == pytest.approx(0.5, rel=1e-12)


def test_hot_stream_is_minimum():
    # Ch = 2*1000 = 2000; Cc = 10*4000 = 40000; Cr = 2000/40000 = 0.05
    assert calc_Cr(mh=2.0, mc=10.0, Cph=1000.0, Cpc=4000.0) == pytest.approx(0.05, rel=1e-12)


def test_cold_stream_is_minimum():
    # Ch = 10*4000 = 40000; Cc = 2*1000 = 2000; Cr = 2000/40000 = 0.05
    assert calc_Cr(mh=10.0, mc=2.0, Cph=4000.0, Cpc=1000.0) == pytest.approx(0.05, rel=1e-12)


def test_non_integer_heat_capacity():
    # Ch = 1.5*4180 = 6270; Cc = 2*1005.5 = 2011; Cr = 2011/6270
    assert calc_Cr(mh=1.5, mc=2.0, Cph=4180.0, Cpc=1005.5) == pytest.approx(2011.0/6270.0, rel=1e-12)


def test_balanced_streams():
    # Ch = 2*3000 = 6000; Cc = 3*2000 = 6000; Cr = 6000/6000 = 1
    assert calc_Cr(mh=2.0, mc=3.0, Cph=3000.0, Cpc=2000.0) == pytest.approx(1.0, rel=1e-12)


def test_integer_inputs_do_not_truncate():
    # Ch = 1*1000 = 1000; Cc = 3*1000 = 3000; Cr = 1000/3000 = 1/3
    assert calc_Cr(mh=1, mc=3, Cph=1000, Cpc=1000) == pytest.approx(1.0/3.0, rel=1e-12)


def test_swapping_streams_gives_same_ratio():
    # C1 = 0.7*2300 = 1610; C2 = 1.3*4100 = 5330; Cr = 1610/5330
    expected = 1610.0/5330.0
    assert calc_Cr(mh=0.7, mc=1.3, Cph=2300.0, Cpc=4100.0) == pytest.approx(expected, rel=1e-12)
    assert calc_Cr(mh=1.3, mc=0.7, Cph=4100.0, Cpc=2300.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("scale", [1e-6, 1e-2, 1e3, 1e6])
def test_ratio_independent_of_common_flow_scale(scale):
    # Ch = 2s*1500 = 3000s; Cc = 5s*2400 = 12000s; Cr = 3000/12000 = 0.25
    result = calc_Cr(mh=2.0*scale, mc=5.0*scale, Cph=1500.0, Cpc=2400.0)
    assert result == pytest.approx(0.25, rel=1e-12)


def test_very_large_capacity_ratio():
    # Ch = 1*1000 = 1e3; Cc = 1e9*1000 = 1e12; Cr = 1e3/1e12 = 1e-9
    assert calc_Cr(mh=1.0, mc=1e9, Cph=1000.0, Cpc=1000.0) == pytest.approx(1e-9, rel=1e-12, abs=0.0)


def test_one_stream_with_zero_flow():
    # Ch = 0*4000 = 0; Cc = 2*1000 = 2000; Cr = 0/2000 = 0
    assert calc_Cr(mh=0.0, mc=2.0, Cph=4000.0, Cpc=1000.0) == pytest.approx(0.0, abs=1e-15)


def test_ratio_lies_between_zero_and_one():
    # Cmin/Cmax with positive capacity rates must satisfy 0 < Cr <= 1
    for mh in np.logspace(-2, 2, 5):
        for mc in np.logspace(-2, 2, 5):
            result = calc_Cr(mh=float(mh), mc=float(mc), Cph=4180.0, Cpc=1005.0)
            assert 0.0 < result <= 1.0

# NOT SETTLED: With both flows zero, Cmin/Cmax is 0/0; should the function raise, return NaN, or return a particular limiting value?
# NOT SETTLED: The signature annotates Cpc as int but the docstring says float; I expect float with no truncation (as tested), so should the annotation be corrected?
