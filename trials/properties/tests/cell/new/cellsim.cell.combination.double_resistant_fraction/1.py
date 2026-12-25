import numpy as np
import pytest

from cellsim.cell.combination import double_resistant_fraction


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.5, 0.10),      # 0.2 * 0.5 = 0.10
        (0.5, 0.2, 0.10),      # 0.5 * 0.2 = 0.10
        (0.01, 0.03, 0.0003),  # 0.01 * 0.03 = 0.0003
        (1e-6, 1e-4, 1e-10),   # 1e-6 * 1e-4 = 1e-10
        (0.7, 0.7, 0.49),      # 0.7 * 0.7 = 0.49
        (1.0, 0.3, 0.3),       # 1.0 * 0.3 = 0.3
    ],
)
def test_independent_mechanisms_multiply(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=0.0)
    assert result == pytest.approx(expected, rel=1e-9, abs=0.0)


def test_default_is_independent():
    # default cross_resistance is 0.0, so 0.4 * 0.25 = 0.10
    assert double_resistant_fraction(0.4, 0.25) == pytest.approx(0.10, rel=1e-9)


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.5, 0.2),      # min(0.2, 0.5) = 0.2
        (0.5, 0.2, 0.2),      # min(0.5, 0.2) = 0.2
        (0.01, 0.03, 0.01),   # min(0.01, 0.03) = 0.01
        (1e-6, 1e-4, 1e-6),   # min(1e-6, 1e-4) = 1e-6
        (0.7, 0.7, 0.7),      # min(0.7, 0.7) = 0.7
        (1.0, 0.3, 0.3),      # min(1.0, 0.3) = 0.3
    ],
)
def test_shared_mechanism_gives_minimum(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=1.0)
    assert result == pytest.approx(expected, rel=1e-9, abs=0.0)


@pytest.mark.parametrize("c", [0.1, 0.25, 0.5, 0.75, 0.9])
@pytest.mark.parametrize("f_a, f_b", [(0.2, 0.5), (0.03, 0.01), (0.7, 0.7)])
def test_intermediate_lies_between_endpoints(f_a, f_b, c):
    # Any interpolation stays between its endpoints:
    # lower = f_a * f_b, upper = min(f_a, f_b).
    result = double_resistant_fraction(f_a, f_b, c)
    assert np.isfinite(result)
    assert f_a * f_b * (1 - 1e-9) <= result <= min(f_a, f_b) * (1 + 1e-9)


def test_increases_with_cross_resistance():
    # The endpoints differ (0.2*0.5 = 0.1 < min = 0.2), so interpolating
    # from the lower to the upper must rise with cross_resistance.
    results = [double_resistant_fraction(0.2, 0.5, c) for c in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert np.all(np.diff(results) > 0)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_symmetric_in_the_two_drugs(c):
    # "Resistant to both" does not depend on which drug is labelled A.
    assert double_resistant_fraction(0.15, 0.6, c) == pytest.approx(
        double_resistant_fraction(0.6, 0.15, c), rel=1e-9
    )


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_does_not_decrease_when_a_resistant_fraction_grows(c):
    # More cells resistant to drug A cannot mean fewer resistant to both.
    results = [double_resistant_fraction(f_a, 0.4, c) for f_a in (0.05, 0.1, 0.2, 0.35, 0.6, 0.9)]
    assert np.all(np.diff(results) >= -1e-12)
    assert results[-1] > results[0]

# NOT SETTLED: "Intermediate values interpolate" gives no formula; should intermediate cross_resistance be linear between f_a·f_b and min(f_a, f_b), geometric, or something else?
