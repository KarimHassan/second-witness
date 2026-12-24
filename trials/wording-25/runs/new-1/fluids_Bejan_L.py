import numpy as np
import pytest

from fluids.core import Bejan_L


def test_documented_example():
    # 1e4 * 1**2 / (1e-3 * 1e-6) = 1e4 / 1e-9 = 1e13
    assert Bejan_L(1E4, 1, 1E-3, 1E-6) == pytest.approx(1e13, rel=1e-12)


def test_distinct_values():
    # 200 * 3**2 / (0.5 * 0.25) = 1800 / 0.125 = 14400
    assert Bejan_L(200.0, 3.0, 0.5, 0.25) == pytest.approx(14400.0, rel=1e-12)


def test_keyword_arguments_match_documented_names():
    # 50 * 4**2 / (2 * 5) = 800 / 10 = 80
    assert Bejan_L(alpha=5.0, mu=2.0, L=4.0, dP=50.0) == pytest.approx(80.0, rel=1e-12)


def test_length_below_one_is_squared():
    # 1000 * 0.1**2 / (0.01 * 0.001) = 10 / 1e-5 = 1e6
    assert Bejan_L(1000.0, 0.1, 0.01, 0.001) == pytest.approx(1e6, rel=1e-12)


def test_water_like_properties():
    # 500 * 0.02**2 / (1e-3 * 1.4e-7) = 0.2 / 1.4e-10 = 1.4285714285714286e9
    assert Bejan_L(500.0, 0.02, 1e-3, 1.4e-7) == pytest.approx(1.4285714285714286e9, rel=1e-12)


def test_integer_inputs():
    # 7 * 3**2 / (2 * 4) = 63 / 8 = 7.875
    assert Bejan_L(7, 3, 2, 4) == pytest.approx(7.875, rel=1e-12)


@pytest.mark.parametrize(
    "factors, expected_ratio",
    [
        ((2.0, 1.0, 1.0, 1.0), 2.0),        # linear in dP: 2**1 = 2
        ((1.0, 2.0, 1.0, 1.0), 4.0),        # quadratic in L: 2**2 = 4
        ((1.0, 1.0, 2.0, 1.0), 0.5),        # inverse in mu: 1/2
        ((1.0, 1.0, 1.0, 2.0), 0.5),        # inverse in alpha: 1/2
    ],
)
def test_scaling_with_each_argument(factors, expected_ratio):
    base = (300.0, 0.7, 0.003, 2e-5)
    scaled = [value * factor for value, factor in zip(base, factors)]
    assert Bejan_L(*scaled) / Bejan_L(*base) == pytest.approx(expected_ratio, rel=1e-12)


def test_matches_equation_over_range_of_magnitudes():
    for dP, L, mu, alpha in zip(
        np.logspace(0, 6, 7),
        np.logspace(-3, 2, 7),
        np.logspace(-5, 1, 7),
        np.logspace(-8, -4, 7),
    ):
        # dP * L**2 / (mu * alpha), taken directly from the documented equation
        expected = dP * L**2 / (mu * alpha)
        assert Bejan_L(float(dP), float(L), float(mu), float(alpha)) == pytest.approx(expected, rel=1e-12)


# WORDING: "mu : float, optional" labels mu as optional although the signature gives it no default, and it should read "mu : float".
# WORDING: "Termed a dimensionless number by someone in 1988" does not name the person, and it should name the originator of the term.
