import numpy as np
import pytest

from cellsim.cell.combination import double_resistant_fraction


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.06),  # 0.2 * 0.3 = 0.06
        (0.5, 0.5, 0.25),  # 0.5 * 0.5 = 0.25
        (0.01, 0.04, 0.0004),  # 0.01 * 0.04 = 0.0004
        (1e-6, 1e-5, 1e-11),  # 1e-6 * 1e-5 = 1e-11
        (0.0, 0.7, 0.0),  # 0.0 * 0.7 = 0.0
        (1.0, 0.35, 0.35),  # 1.0 * 0.35 = 0.35
    ],
)
def test_independent_mechanisms_multiply(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=0.0)
    assert result == pytest.approx(expected, rel=1e-9, abs=1e-15)


def test_default_is_independent():
    # 0.2 * 0.3 = 0.06
    assert double_resistant_fraction(0.2, 0.3) == pytest.approx(0.06)


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.2),  # min(0.2, 0.3) = 0.2
        (0.3, 0.2, 0.2),  # min(0.3, 0.2) = 0.2
        (0.5, 0.5, 0.5),  # min(0.5, 0.5) = 0.5
        (1e-6, 1e-2, 1e-6),  # min(1e-6, 1e-2) = 1e-6
        (0.0, 0.7, 0.0),  # min(0.0, 0.7) = 0.0
        (1.0, 0.35, 0.35),  # min(1.0, 0.35) = 0.35
    ],
)
def test_shared_mechanism_gives_rarer_fraction(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=1.0)
    assert result == pytest.approx(expected, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("cross_resistance", [0.1, 0.25, 0.5, 0.75, 0.9])
@pytest.mark.parametrize("f_a, f_b", [(0.2, 0.3), (0.3, 0.2), (0.01, 0.8), (0.5, 0.5)])
def test_intermediate_lies_between_endpoints(f_a, f_b, cross_resistance):
    lower = f_a * f_b  # independent endpoint: product
    upper = min(f_a, f_b)  # shared endpoint: minimum
    result = double_resistant_fraction(f_a, f_b, cross_resistance)
    assert lower - 1e-12 <= result <= upper + 1e-12


def test_increasing_cross_resistance_never_decreases_fraction():
    # interpolation runs from 0.2 * 0.3 = 0.06 up to min(0.2, 0.3) = 0.2
    results = [double_resistant_fraction(0.2, 0.3, c) for c in np.linspace(0.0, 1.0, 11)]
    assert np.all(np.diff(results) >= -1e-12)


@pytest.mark.parametrize("cross_resistance", [0.0, 0.5, 1.0])
def test_symmetric_in_the_two_drugs(cross_resistance):
    # both endpoints, f_a * f_b and min(f_a, f_b), are symmetric in the drugs
    forward = double_resistant_fraction(0.15, 0.6, cross_resistance)
    backward = double_resistant_fraction(0.6, 0.15, cross_resistance)
    assert forward == pytest.approx(backward)


# NOT SETTLED: "Intermediate values interpolate" gives no formula. Is the interpolation linear in cross_resistance, geometric, or something else?
