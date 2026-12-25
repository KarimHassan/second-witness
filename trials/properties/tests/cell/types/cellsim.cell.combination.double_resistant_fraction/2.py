import numpy as np
import pytest

from cellsim.cell.combination import double_resistant_fraction


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.5, 0.5, 0.25),      # 0.5 * 0.5 = 0.25
        (0.2, 0.3, 0.06),      # 0.2 * 0.3 = 0.06
        (0.01, 0.001, 1e-5),   # 1e-2 * 1e-3 = 1e-5
        (0.9, 0.8, 0.72),      # 0.9 * 0.8 = 0.72
    ],
)
def test_independent_mechanisms_multiply(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=0.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_default_cross_resistance_is_independent():
    # default is 0, so 0.4 * 0.25 = 0.1
    assert double_resistant_fraction(0.4, 0.25) == pytest.approx(0.1, rel=1e-12)


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.2),        # min(0.2, 0.3) = 0.2
        (0.3, 0.2, 0.2),        # min(0.3, 0.2) = 0.2
        (0.01, 0.001, 0.001),   # min(0.01, 0.001) = 0.001
        (0.7, 0.7, 0.7),        # min(0.7, 0.7) = 0.7
    ],
)
def test_shared_mechanism_gives_rarer_fraction(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=1.0)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("c", [0.1, 0.25, 0.5, 0.75, 0.9])
@pytest.mark.parametrize("f_a, f_b", [(0.2, 0.3), (0.01, 0.001), (0.9, 0.5)])
def test_intermediate_values_lie_between_endpoints(f_a, f_b, c):
    lower = f_a * f_b      # independent endpoint
    upper = min(f_a, f_b)  # shared-mechanism endpoint
    result = double_resistant_fraction(f_a, f_b, cross_resistance=c)
    assert lower * (1 - 1e-12) <= result <= upper * (1 + 1e-12)


@pytest.mark.parametrize("f_a, f_b", [(0.2, 0.3), (0.01, 0.001), (0.9, 0.5)])
def test_result_does_not_decrease_with_cross_resistance(f_a, f_b):
    results = [
        double_resistant_fraction(f_a, f_b, cross_resistance=float(c))
        for c in np.linspace(0.0, 1.0, 11)
    ]
    assert np.all(np.diff(results) >= -1e-15)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_symmetric_in_the_two_drugs(c):
    forward = double_resistant_fraction(0.15, 0.6, cross_resistance=c)
    reverse = double_resistant_fraction(0.6, 0.15, cross_resistance=c)
    assert forward == pytest.approx(reverse, rel=1e-12)


# NOT SETTLED: "Intermediate values interpolate" gives no rule, so is it linear in cross_resistance, (1-c)*f_a*f_b + c*min(f_a, f_b), geometric, or something else?
