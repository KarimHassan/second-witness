# generated: haiku / informed / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross

# The documented equation is T_C = T_a + (NOCT - 20)/80 * S, with S in mW/cm^2.
# 1 W/m^2 = 0.1 mW/cm^2, so for S in W/m^2: T_C = T_a + (NOCT - 20)/800 * S.
# The k form, T_C = T_a + k * S with S in W/m^2, therefore has k = (NOCT - 20)/800.
# The current noct branch divides by 100 rather than 80, so the noct-branch tests
# below are expected to fail against the present implementation.


def test_k_branch_documented_example():
    # T = 20 + 0.02 * 800 = 20 + 16 = 36
    assert ross(800, 20, k=0.02) == pytest.approx(36.0)


def test_k_branch_high_irradiance():
    # T = 25 + 0.0563 * 1000 = 25 + 56.3 = 81.3
    assert ross(1000, 25, k=0.0563) == pytest.approx(81.3)


def test_noct_at_reference_conditions_returns_noct():
    # NOCT is the cell temperature at S = 800 W/m^2 and T_a = 20 C.
    # T = 20 + (NOCT - 20)/80 * (800 * 0.1) = 20 + (NOCT - 20)/80 * 80 = NOCT
    for noct in (38.0, 45.0, 48.0, 55.0):
        assert ross(800, 20, noct=noct) == pytest.approx(noct)


def test_noct_branch_unit_conversion():
    # S = 1000 W/m^2 = 100 mW/cm^2, T_a = 25 C, NOCT = 45 C
    # T = 25 + (45 - 20)/80 * 100 = 25 + 0.3125 * 100 = 25 + 31.25 = 56.25
    assert ross(1000, 25, noct=45) == pytest.approx(56.25)


def test_noct_branch_matches_k_branch_with_equivalent_k():
    # NOCT = 50 gives k = (50 - 20)/800 = 30/800 = 0.0375
    # T = 30 + 0.0375 * 600 = 30 + 22.5 = 52.5
    # noct branch: 30 + (50 - 20)/80 * 60 = 30 + 0.375 * 60 = 52.5
    assert ross(600, 30, k=0.0375) == pytest.approx(52.5)
    assert ross(600, 30, noct=50) == pytest.approx(ross(600, 30, k=0.0375))


def test_zero_irradiance_returns_air_temperature():
    # T = T_a + coefficient * 0 = 15
    assert ross(0, 15, k=0.05) == pytest.approx(15.0)
    assert ross(0, 15, noct=50) == pytest.approx(15.0)


def test_temperature_rise_is_linear_in_irradiance():
    # k branch, T_a = 10, k = 0.03:
    # rise(1000) = 0.03 * 1000 = 30; rise(500) = 0.03 * 500 = 15; 30 = 2 * 15
    t1000 = ross(1000, 10, k=0.03)
    t500 = ross(500, 10, k=0.03)
    assert (t1000 - 10) == pytest.approx(2 * (t500 - 10))
    # noct branch, T_a = 10, NOCT = 60:
    # rise(1000) = 40/80 * 100 = 50; rise(500) = 40/80 * 50 = 25; 50 = 2 * 25
    n1000 = ross(1000, 10, noct=60)
    n500 = ross(500, 10, noct=60)
    assert (n1000 - 10) == pytest.approx(2 * (n500 - 10))


def test_k_branch_array_inputs():
    poa = np.array([0.0, 400.0, 800.0, 1000.0])
    ta = np.array([10.0, 20.0, 25.0, 30.0])
    # expected = ta + 0.02 * poa
    # 10 + 0 = 10; 20 + 8 = 28; 25 + 16 = 41; 30 + 20 = 50
    expected = np.array([10.0, 28.0, 41.0, 50.0])
    np.testing.assert_allclose(ross(poa, ta, k=0.02), expected)


def test_noct_branch_array_inputs():
    poa = np.array([0.0, 400.0, 800.0, 1000.0])
    ta = np.array([10.0, 20.0, 25.0, 30.0])
    # NOCT = 45: T = ta + (25/80) * 0.1 * poa = ta + 0.03125 * poa
    # 10 + 0 = 10; 20 + 12.5 = 32.5; 25 + 25 = 50; 30 + 31.25 = 61.25
    expected = np.array([10.0, 32.5, 50.0, 61.25])
    np.testing.assert_allclose(ross(poa, ta, noct=45), expected)


def test_requires_noct_or_k():
    with pytest.raises(ValueError):
        ross(800, 20)


def test_rejects_both_noct_and_k():
    with pytest.raises(ValueError):
        ross(800, 20, noct=45, k=0.02)
