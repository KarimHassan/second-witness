import numpy as np
import pytest

from fluids.geometry import SA_partial_cylindrical_body


def test_documented_example():
    # 200*96*acos((96 - 44)/96) = 19200*acos(13/24); documented as 19168.852890279868
    result = SA_partial_cylindrical_body(L=200.0, D=96.0, h=22.0)
    assert result == pytest.approx(19168.852890279868, rel=1e-12)


def test_empty_vessel():
    # 5*2*acos((2 - 0)/2) = 10*acos(1) = 0
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=0.0) == pytest.approx(0.0, abs=1e-12)


def test_quarter_height():
    # 5*2*acos((2 - 1)/2) = 10*acos(0.5) = 10*pi/3
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=0.5) == pytest.approx(10.0 * np.pi / 3.0, rel=1e-12)


def test_half_full():
    # 5*2*acos((2 - 2)/2) = 10*acos(0) = 5*pi
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=1.0) == pytest.approx(5.0 * np.pi, rel=1e-12)


def test_three_quarter_height():
    # 5*2*acos((2 - 3)/2) = 10*acos(-0.5) = 20*pi/3
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=1.5) == pytest.approx(20.0 * np.pi / 3.0, rel=1e-12)


def test_completely_full():
    # 5*2*acos((2 - 4)/2) = 10*acos(-1) = 10*pi
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=2.0) == pytest.approx(10.0 * np.pi, rel=1e-12)


def test_level_above_diameter_returns_full_body_area():
    # h > D gives the full body area: pi*D*L = pi*2*5 = 10*pi
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=3.0) == pytest.approx(10.0 * np.pi, rel=1e-12)


def test_negative_level_returns_zero():
    # h < 0 is documented to give zero
    assert SA_partial_cylindrical_body(L=5.0, D=2.0, h=-0.5) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("h", [0.01, 0.3, 0.9, 1.2, 1.99])
def test_general_levels(h):
    # L*D*acos((D - 2h)/D) with L = 7, D = 2
    expected = 7.0 * 2.0 * np.arccos((2.0 - 2.0 * h) / 2.0)
    assert SA_partial_cylindrical_body(L=7.0, D=2.0, h=h) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("h", [0.1, 0.5, 0.8])
def test_complementary_levels_sum_to_full_area(h):
    # acos(x) + acos(-x) = pi, so SA(h) + SA(D - h) = pi*D*L = pi*2*5 = 10*pi
    total = (SA_partial_cylindrical_body(L=5.0, D=2.0, h=h)
             + SA_partial_cylindrical_body(L=5.0, D=2.0, h=2.0 - h))
    assert total == pytest.approx(10.0 * np.pi, rel=1e-12)
