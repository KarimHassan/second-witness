import numpy as np
import pytest

from cellsim.cell.combination import double_resistant_fraction


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.06),     # 0.2 * 0.3 = 0.06
        (0.5, 0.5, 0.25),     # 0.5 * 0.5 = 0.25
        (0.01, 0.02, 0.0002), # 0.01 * 0.02 = 0.0002
        (0.9, 0.1, 0.09),     # 0.9 * 0.1 = 0.09
    ],
)
def test_independent_mechanisms_multiply(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=0.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_default_cross_resistance_is_independent():
    # default is 0.0: 0.4 * 0.25 = 0.1
    assert double_resistant_fraction(0.4, 0.25) == pytest.approx(0.1, rel=1e-12)


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.2),     # min(0.2, 0.3) = 0.2
        (0.3, 0.2, 0.2),     # min(0.3, 0.2) = 0.2
        (0.5, 0.5, 0.5),     # min(0.5, 0.5) = 0.5
        (0.01, 0.9, 0.01),   # min(0.01, 0.9) = 0.01
    ],
)
def test_shared_mechanism_gives_minimum(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=1.0)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("c", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_intermediate_lies_between_limits(c):
    # Any interpolation stays between its endpoints:
    # lower 0.2 * 0.3 = 0.06, upper min(0.2, 0.3) = 0.2
    result = double_resistant_fraction(0.2, 0.3, cross_resistance=c)
    assert np.isfinite(result)
    assert 0.06 - 1e-12 <= result <= 0.2 + 1e-12


def test_increases_with_cross_resistance():
    # More overlap moves the value from the product toward the larger minimum,
    # whatever the shape of the interpolation.
    results = [
        double_resistant_fraction(0.2, 0.3, cross_resistance=c)
        for c in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert np.all(np.diff(results) > 0)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_symmetric_in_the_two_drugs(c):
    # Both the product and the minimum are symmetric, and the drug labels
    # are arbitrary, so swapping them cannot change the overlap.
    assert double_resistant_fraction(0.15, 0.6, c) == pytest.approx(
        double_resistant_fraction(0.6, 0.15, c), rel=1e-12
    )


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_does_not_decrease_as_resistance_to_one_drug_grows(c):
    # Both endpoints are non-decreasing in f_a, so an interpolation between
    # them is too.
    results = [double_resistant_fraction(f_a, 0.4, c) for f_a in (0.05, 0.2, 0.35, 0.7)]
    assert np.all(np.diff(results) >= -1e-12)
    assert results[-1] > results[0]

# NOT SETTLED: "Intermediate values interpolate" does not give the form; is it linear, (1-c)*f_a*f_b + c*min(f_a, f_b), geometric, or something else?
