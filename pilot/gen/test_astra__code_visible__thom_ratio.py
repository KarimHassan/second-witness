# generated: astra / code-visible / thom-ratio
import numpy as np
import pytest

from fluids.two_phase_voidage import Thom


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug",
    [
        (0.4, 800.0, 2.5, 1e-3, 1e-5),
        (0.1, 1000.0, 1.2, 8.9e-4, 1.8e-5),
        (0.5, 950.0, 10.0, 2e-4, 1e-5),
        (0.85, 600.0, 30.0, 1.5e-4, 1.2e-5),
        (0.25, 100.0, 100.0, 1e-3, 1e-5),
        (0.7, 800.0, 8.0, 1e-5, 1e-4),
        (1e-9, 1000.0, 1.0, 1e-3, 1e-5),
        (1.0 - 1e-7, 900.0, 5.0, 5e-4, 1e-5),
    ],
)
def test_thom_documented_correlation(x, rhol, rhog, mul, mug):
    log_odds = (
        np.log(x)
        - np.log1p(-x)
        + 0.89 * (np.log(rhol) - np.log(rhog))
        + 0.18 * (np.log(mug) - np.log(mul))
    )
    expected = np.exp(-np.logaddexp(0.0, -log_odds))
    actual = Thom(x, rhol, rhog, mul, mug)
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("x", [1e-8, 0.01, 0.2, 0.5, 0.9, 0.999999, 1.0])
def test_thom_equal_phase_properties(x):
    assert Thom(x, 500.0, 500.0, 1e-4, 1e-4) == pytest.approx(
        x, rel=1e-13, abs=0.0
    )


@pytest.mark.parametrize(
    "rhol, rhog, mul, mug",
    [
        (800.0, 2.5, 1e-3, 1e-5),
        (1000.0, 1.0, 1e-4, 1e-4),
        (500.0, 50.0, 1e-5, 1e-4),
    ],
)
def test_thom_pure_gas(rhol, rhog, mul, mug):
    assert Thom(1.0, rhol, rhog, mul, mug) == 1.0


def test_thom_density_exponent():
    actual = Thom(0.5, 1000.0, 10.0, 1e-4, 1e-4)
    expected = 1.0 / (1.0 + 10.0**-1.78)
    assert actual == pytest.approx(expected, rel=1e-13)


def test_thom_viscosity_exponent_and_ratio_direction():
    actual = Thom(0.5, 100.0, 100.0, 1e-3, 1e-5)
    expected = 1.0 / (1.0 + 10.0**0.36)
    assert actual == pytest.approx(expected, rel=1e-13)


def test_thom_increases_with_quality():
    qualities = np.linspace(1e-6, 1.0, 101)
    fractions = np.array(
        [Thom(float(x), 800.0, 2.5, 1e-3, 1e-5) for x in qualities]
    )
    assert np.all(fractions > 0.0)
    assert np.all(fractions <= 1.0)
    assert np.all(np.diff(fractions) > 0.0)


def test_thom_density_dependence():
    baseline = Thom(0.3, 800.0, 5.0, 1e-3, 1e-5)
    assert Thom(0.3, 900.0, 5.0, 1e-3, 1e-5) > baseline
    assert Thom(0.3, 800.0, 10.0, 1e-3, 1e-5) < baseline


def test_thom_viscosity_dependence():
    baseline = Thom(0.3, 800.0, 5.0, 1e-3, 1e-5)
    assert Thom(0.3, 800.0, 5.0, 2e-3, 1e-5) < baseline
    assert Thom(0.3, 800.0, 5.0, 1e-3, 2e-5) > baseline


@pytest.mark.parametrize(
    "density_scale, viscosity_scale",
    [(1e3, 1.0), (1.0, 1e6), (0.01, 100.0), (7.5, 0.25)],
)
def test_thom_invariant_under_common_property_scaling(
    density_scale, viscosity_scale
):
    baseline = Thom(0.35, 850.0, 4.0, 7e-4, 1.5e-5)
    scaled = Thom(
        0.35,
        850.0 * density_scale,
        4.0 * density_scale,
        7e-4 * viscosity_scale,
        1.5e-5 * viscosity_scale,
    )
    assert scaled == pytest.approx(baseline, rel=1e-13)
