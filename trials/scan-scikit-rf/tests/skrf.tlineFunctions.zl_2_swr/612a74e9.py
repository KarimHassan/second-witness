import numpy as np
import pytest

from skrf.tlineFunctions import zl_2_swr


def test_matched_load_gives_unity():
    # Gamma = (50-50)/(50+50) = 0, SWR = (1+0)/(1-0) = 1
    assert zl_2_swr(50, 50) == pytest.approx(1.0)


def test_resistive_load_above_z0():
    # Gamma = (100-50)/(100+50) = 1/3, SWR = (4/3)/(2/3) = 2
    assert zl_2_swr(50, 100) == pytest.approx(2.0)


def test_resistive_load_below_z0_uses_magnitude_of_gamma():
    # Gamma = (25-50)/(25+50) = -1/3, |Gamma| = 1/3, SWR = (4/3)/(2/3) = 2
    assert zl_2_swr(50, 25) == pytest.approx(2.0)


def test_non_50_ohm_reference():
    # Gamma = (50-75)/(50+75) = -0.2, SWR = 1.2/0.8 = 1.5
    assert zl_2_swr(75, 50) == pytest.approx(1.5)


def test_complex_load():
    # Gamma = (-20+40j)/(80+40j), |Gamma|^2 = 2000/8000 = 1/4
    # |Gamma| = 0.5, SWR = 1.5/0.5 = 3
    assert zl_2_swr(50, 30 + 40j) == pytest.approx(3.0)


def test_complex_load_irrational_result():
    # Gamma = 50j/(100+50j), |Gamma| = 50/sqrt(12500) = 1/sqrt(5)
    # SWR = (sqrt(5)+1)/(sqrt(5)-1) = (3+sqrt(5))/2
    expected = (3 + np.sqrt(5)) / 2
    assert zl_2_swr(50, 50 + 50j) == pytest.approx(expected)


def test_conjugate_loads_give_same_swr_for_real_z0():
    # |Gamma| = 0.5 for both 30+40j and 30-40j, SWR = 1.5/0.5 = 3
    assert zl_2_swr(50, 30 - 40j) == pytest.approx(3.0)


def test_complex_z0():
    # zl = 2*z0, so Gamma = z0/(3*z0) = 1/3, SWR = (4/3)/(2/3) = 2
    assert zl_2_swr(50 + 10j, 100 + 20j) == pytest.approx(2.0)


def test_result_is_real_for_complex_input():
    # SWR is built from |Gamma|, so it is real; here it equals 1.5/0.5 = 3
    result = zl_2_swr(50, 30 + 40j)
    assert np.isrealobj(result)
    assert result == pytest.approx(3.0)


def test_array_load():
    zl = np.array([50, 100, 25, 150, 30 + 40j])
    # |Gamma| = 0, 1/3, 1/3, 100/200 = 0.5, 0.5
    # SWR = 1, 2, 2, 3, 3
    expected = np.array([1.0, 2.0, 2.0, 3.0, 3.0])
    result = zl_2_swr(50, zl)
    assert result.shape == zl.shape
    np.testing.assert_allclose(result, expected)


def test_array_z0():
    z0 = np.array([50.0, 100.0, 300.0])
    # Gamma = 50/150 = 1/3, 0/200 = 0, -200/400 = -0.5
    # SWR = 2, 1, 1.5/0.5 = 3
    expected = np.array([2.0, 1.0, 3.0])
    np.testing.assert_allclose(zl_2_swr(z0, 100.0), expected)


def test_elementwise_arrays():
    z0 = np.array([50.0, 75.0])
    zl = np.array([150.0, 50.0])
    # Gamma = 100/200 = 0.5 -> SWR 3; Gamma = -25/125 = -0.2 -> SWR 1.5
    np.testing.assert_allclose(zl_2_swr(z0, zl), np.array([3.0, 1.5]))


def test_list_input_is_accepted_as_array_like():
    # Gamma = 1/3 -> SWR 2; Gamma = 0.5 -> SWR 3
    np.testing.assert_allclose(zl_2_swr(50, [100, 150]), np.array([2.0, 3.0]))
