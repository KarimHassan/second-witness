# generated: astra / undocumented / thom-ratio
import numpy as np
import pytest

from fluids.two_phase_voidage import Thom


@pytest.mark.parametrize("x", [0.001, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0])
def test_equal_phase_properties(x):
    assert Thom(x, 1000.0, 1000.0, 0.001, 0.001) == pytest.approx(
        x, rel=1e-14, abs=0.0
    )


@pytest.mark.parametrize(
    "x, expected",
    [
        (0.25, np.sqrt(32.0) / (np.sqrt(32.0) + 3.0)),
        (0.5, np.sqrt(32.0) / (np.sqrt(32.0) + 1.0)),
        (0.75, 3.0 * np.sqrt(32.0) / (3.0 * np.sqrt(32.0) + 1.0)),
    ],
)
def test_analytically_simplified_property_ratios(x, expected):
    # (1/4)**0.89 * (1/16)**0.18 = 2**(-2.5) = 1/sqrt(32).
    actual = Thom(x, 1000.0, 250.0, 0.0016, 0.0001)
    assert actual == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug",
    [
        (0.4, 800.0, 2.5, 0.001, 0.00001),
        (0.01, 998.2, 1.204, 0.001002, 0.0000181),
        (0.95, 950.0, 5.0, 0.0003, 0.000015),
        (0.3, 1000.0, 10.0, 0.001, 0.001),
        (0.6, 500.0, 500.0, 0.01, 0.00001),
        (0.2, 750.0, 15.0, 0.00002, 0.00004),
        (1e-10, 1000.0, 1.0, 0.001, 0.00001),
        (1.0 - 1e-10, 850.0, 3.0, 0.002, 0.00002),
    ],
)
def test_reference_values_from_log_odds(x, rhol, rhog, mul, mug):
    log_odds = (
        np.log(x)
        - np.log1p(-x)
        + 0.89 * (np.log(rhol) - np.log(rhog))
        + 0.18 * (np.log(mul) - np.log(mug))
    )
    expected = np.exp(-np.logaddexp(0.0, -log_odds))
    actual = Thom(x, rhol, rhog, mul, mug)
    assert actual == pytest.approx(expected, rel=1e-13, abs=0.0)


@pytest.mark.parametrize(
    "rhol, rhog, mul, mug",
    [
        (1000.0, 1.0, 0.001, 0.00001),
        (800.0, 20.0, 0.005, 0.00002),
        (500.0, 500.0, 0.001, 0.001),
    ],
)
def test_pure_gas_limit(rhol, rhog, mul, mug):
    assert Thom(1.0, rhol, rhog, mul, mug) == 1.0


@pytest.mark.parametrize(
    "density_scale, viscosity_scale",
    [(1000.0, 1.0), (1.0, 1000.0), (0.001, 1e6)],
)
def test_invariance_to_property_units(density_scale, viscosity_scale):
    reference = Thom(0.35, 850.0, 4.0, 0.002, 0.000015)
    actual = Thom(
        0.35,
        850.0 * density_scale,
        4.0 * density_scale,
        0.002 * viscosity_scale,
        0.000015 * viscosity_scale,
    )
    assert actual == pytest.approx(reference, rel=1e-14)


def test_void_fraction_increases_with_quality():
    qualities = np.linspace(0.001, 1.0, 101)
    void_fractions = np.array(
        [Thom(x, 900.0, 3.0, 0.001, 0.000012) for x in qualities]
    )
    assert np.all(void_fractions > 0.0)
    assert np.all(void_fractions <= 1.0)
    assert np.all(np.diff(void_fractions) > 0.0)
    assert np.all(void_fractions[:-1] > qualities[:-1])
