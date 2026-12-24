import numpy as np
import pytest

from fluids.core import Stanton


def test_documented_example():
    # 5000 / (5 * 800 * 2000) = 5000 / 8_000_000 = 0.000625
    assert Stanton(5000, 5, 800, 2000.) == pytest.approx(0.000625, rel=1e-12)


@pytest.mark.parametrize(
    "h, V, rho, Cp, expected",
    [
        # 1000 / (2 * 1000 * 4000) = 1000 / 8_000_000 = 1.25e-4
        (1000.0, 2.0, 1000.0, 4000.0, 1.25e-4),
        # 50 / (10 * 1.25 * 1000) = 50 / 12_500 = 0.004
        (50.0, 10.0, 1.25, 1000.0, 0.004),
        # 25 / (4 * 1.25 * 1000) = 25 / 5000 = 0.005
        (25.0, 4.0, 1.25, 1000.0, 0.005),
        # 0.5 / (0.25 * 0.5 * 8) = 0.5 / 1 = 0.5
        (0.5, 0.25, 0.5, 8.0, 0.5),
        # 100_000 / (100 * 8000 * 500) = 100_000 / 400_000_000 = 2.5e-4
        (1e5, 100.0, 8000.0, 500.0, 2.5e-4),
        # 3 / (7 * 11 * 13) = 3 / 1001
        (3.0, 7.0, 11.0, 13.0, 3.0 / 1001.0),
    ],
)
def test_matches_equation(h, V, rho, Cp, expected):
    assert Stanton(h, V, rho, Cp) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_keyword_arguments():
    # 60 / (3 * 2 * 500) = 60 / 3000 = 0.02
    result = Stanton(Cp=500.0, rho=2.0, V=3.0, h=60.0)
    assert result == pytest.approx(0.02, rel=1e-12)


def test_integer_inputs_use_true_division():
    # 1 / (2 * 1 * 1) = 0.5
    assert Stanton(1, 2, 1, 1) == pytest.approx(0.5, rel=1e-12)


def test_zero_heat_transfer_coefficient():
    # 0 / (5 * 800 * 2000) = 0
    assert Stanton(0.0, 5.0, 800.0, 2000.0) == 0.0


def test_proportional_to_h():
    # base: 100 / (2 * 4 * 5) = 2.5; tripled h: 300 / 40 = 7.5
    assert Stanton(100.0, 2.0, 4.0, 5.0) == pytest.approx(2.5, rel=1e-12)
    assert Stanton(300.0, 2.0, 4.0, 5.0) == pytest.approx(7.5, rel=1e-12)


@pytest.mark.parametrize(
    "V, rho, Cp",
    [
        (4.0, 4.0, 5.0),  # 100 / (4 * 4 * 5) = 100 / 80 = 1.25
        (2.0, 8.0, 5.0),  # 100 / (2 * 8 * 5) = 100 / 80 = 1.25
        (2.0, 4.0, 10.0),  # 100 / (2 * 4 * 10) = 100 / 80 = 1.25
    ],
)
def test_inversely_proportional_to_each_denominator_term(V, rho, Cp):
    assert Stanton(100.0, V, rho, Cp) == pytest.approx(1.25, rel=1e-12)


def test_consistent_with_nusselt_reynolds_prandtl():
    h, V, rho, Cp = 20.0, 5.0, 1.2, 1000.0
    L, k, mu = 0.5, 0.025, 1.8e-5
    Nu = h * L / k  # 20 * 0.5 / 0.025 = 400
    Re = rho * V * L / mu  # 1.2 * 5 * 0.5 / 1.8e-5 = 166_666.666...
    Pr = Cp * mu / k  # 1000 * 1.8e-5 / 0.025 = 0.72
    # St = Nu / (Re * Pr) = 400 / 120_000 = 1/300
    assert Nu / (Re * Pr) == pytest.approx(1.0 / 300.0, rel=1e-12)
    assert Stanton(h, V, rho, Cp) == pytest.approx(1.0 / 300.0, rel=1e-12)


def test_numpy_scalar_inputs():
    # 50 / (10 * 1.25 * 1000) = 0.004
    result = Stanton(np.float64(50.0), np.float64(10.0), np.float64(1.25), np.float64(1000.0))
    np.testing.assert_allclose(result, 0.004, rtol=1e-12)

# NOT SETTLED: The equation is undefined at V = 0 (still fluid), a value a caller could pass; should the function raise an error, return infinity, or do something else?
