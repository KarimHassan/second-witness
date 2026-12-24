import numpy as np
import pytest

from fluids.two_phase_voidage import Armand

# Equation: alpha = 0.833 * alpha_h
# Homogeneous void fraction: alpha_h = 1 / (1 + (1 - x)/x * rhog/rhol)


def test_documented_example():
    # (0.6/0.4)*(2.5/800) = 3/640; alpha = 0.833*640/643 = 533.12/643
    assert Armand(0.4, 800.0, 2.5) == pytest.approx(533.12 / 643.0, rel=1e-12)


def test_moderate_void_fraction():
    # (0.8/0.2)*(50/1000) = 0.2; alpha = 0.833/1.2 = 0.6941666666666667
    assert Armand(0.2, 1000.0, 50.0) == pytest.approx(0.833 / 1.2, rel=1e-12)


def test_low_quality():
    # (0.99/0.01)*(10/1000) = 0.99; alpha = 0.833/1.99 = 0.41859296482...
    assert Armand(0.01, 1000.0, 10.0) == pytest.approx(0.833 / 1.99, rel=1e-12)


def test_low_void_fraction():
    # (0.9/0.1)*(150/750) = 1.8; alpha = 0.833/2.8 = 0.2975
    assert Armand(0.1, 750.0, 150.0) == pytest.approx(0.2975, rel=1e-12)


def test_homogeneous_void_fraction_of_point_nine():
    # (0.5/0.5)*(100/900) = 1/9; alpha_h = 0.9; alpha = 0.833*0.9 = 0.7497
    assert Armand(0.5, 900.0, 100.0) == pytest.approx(0.7497, rel=1e-12)


@pytest.mark.parametrize(
    "x, expected",
    [
        (0.1, 0.0833),  # equal densities: alpha_h = x; 0.833*0.1
        (0.3, 0.2499),  # 0.833*0.3
        (0.5, 0.4165),  # 0.833*0.5
        (0.8, 0.6664),  # 0.833*0.8
    ],
)
def test_equal_densities_reduce_to_scaled_quality(x, expected):
    assert Armand(x, 500.0, 500.0) == pytest.approx(expected, rel=1e-12)


def test_very_small_quality_approaches_zero():
    # equal densities: alpha = 0.833*1e-9 = 8.33e-10
    assert Armand(1e-9, 500.0, 500.0) == pytest.approx(8.33e-10, rel=1e-9, abs=0.0)


def test_depends_only_on_density_ratio():
    # both have rhog/rhol = 0.05, so alpha = 0.833/1.2 for x = 0.2
    values = np.array([Armand(0.2, 1000.0, 50.0), Armand(0.2, 200.0, 10.0)])
    np.testing.assert_allclose(values, 0.833 / 1.2, rtol=1e-12)


def test_increases_with_quality():
    # alpha_h rises monotonically with x at fixed densities
    values = np.array([Armand(x, 800.0, 20.0) for x in (0.05, 0.2, 0.4, 0.6, 0.8)])
    assert np.all(np.diff(values) > 0)


# NOT SETTLED: As x approaches 1 the documented equation gives 0.833 rather than 1 for pure gas, and Armand's factor is usually limited to about alpha_h < 0.9 (the docstring example has alpha_h of about 0.995); should high values be left as 0.833*alpha_h, corrected, or rejected? I would expect a documented validity limit and alpha = 1 at x = 1.
# NOT SETTLED: At x = 0 the form (1-x)/x divides by zero although the limit is alpha = 0; should the function return 0 or raise? I would expect it to return 0.
