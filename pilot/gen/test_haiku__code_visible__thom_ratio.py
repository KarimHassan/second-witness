# generated: haiku / code-visible / thom-ratio
import numpy as np
import pytest

from fluids.two_phase_voidage import Thom


def _documented_thom(x, rhol, rhog, mul, mug):
    # Equation as written in the function's docstring (LaTeX block):
    # alpha = [1 + ((1-x)/x) * (rhog/rhol)^0.89 * (mul/mug)^0.18]^-1
    x = np.float64(x)
    return 1.0 / (1.0 + (1.0 - x) / x * (rhog / rhol) ** 0.89 * (mul / mug) ** 0.18)


def test_docstring_example_value():
    # Value stated in the function's Examples section.
    assert Thom(0.4, 800, 2.5, 1e-3, 1e-5) == pytest.approx(0.9801482164042417, rel=1e-9)


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug",
    [
        (0.1, 800.0, 2.5, 1e-3, 1e-5),
        (0.4, 800.0, 2.5, 1e-3, 1e-5),
        (0.5, 1000.0, 1.2, 1e-3, 1.8e-5),
        (0.9, 800.0, 2.5, 1e-3, 1e-5),
        (0.25, 600.0, 10.0, 2e-4, 1.5e-5),
    ],
)
def test_matches_documented_equation(x, rhol, rhog, mul, mug):
    expected = _documented_thom(x, rhol, rhog, mul, mug)
    assert Thom(x, rhol, rhog, mul, mug) == pytest.approx(expected, rel=1e-10)


def test_equal_properties_reduce_to_quality():
    # With rhog == rhol and mul == mug, the density and viscosity ratios are 1,
    # so the void fraction equals the quality.
    for x in (0.05, 0.3, 0.5, 0.8, 0.95):
        assert Thom(x, 900.0, 900.0, 5e-4, 5e-4) == pytest.approx(x, rel=1e-12)


def test_full_quality_gives_unit_void_fraction():
    assert Thom(1.0, 800.0, 2.5, 1e-3, 1e-5) == pytest.approx(1.0, rel=1e-12)


def test_result_is_in_unit_interval_for_valid_inputs():
    for x in np.linspace(0.01, 0.99, 25):
        alpha = Thom(float(x), 800.0, 2.5, 1e-3, 1e-5)
        assert 0.0 < alpha < 1.0


def test_void_fraction_increases_with_quality():
    xs = np.linspace(0.05, 0.95, 19)
    alphas = [Thom(float(x), 800.0, 2.5, 1e-3, 1e-5) for x in xs]
    assert all(a2 > a1 for a1, a2 in zip(alphas, alphas[1:]))


def test_void_fraction_decreases_with_liquid_viscosity_per_documented_equation():
    # The documented equation has (mul/mug)^0.18 in the denominator bracket,
    # so raising the liquid viscosity should lower the void fraction.
    low = Thom(0.4, 800.0, 2.5, 1e-3, 1e-5)
    high = Thom(0.4, 800.0, 2.5, 2e-3, 1e-5)
    assert high < low


def test_returns_scalar_float():
    result = Thom(0.4, 800.0, 2.5, 1e-3, 1e-5)
    assert np.isscalar(result)
    assert isinstance(float(result), float)
