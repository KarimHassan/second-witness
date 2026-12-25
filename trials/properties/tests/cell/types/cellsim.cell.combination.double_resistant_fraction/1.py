import numpy as np
import pytest

from cellsim.cell.combination import double_resistant_fraction


PAIRS = [
    (0.2, 0.5),
    (0.5, 0.2),
    (0.01, 0.03),
    (0.3, 0.3),
    (0.9, 0.8),
    (0.001, 0.999),
]


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.5, 0.1),             # 0.2 * 0.5 = 0.1
        (0.5, 0.2, 0.1),             # 0.5 * 0.2 = 0.1
        (0.01, 0.03, 0.0003),        # 0.01 * 0.03 = 0.0003
        (0.3, 0.3, 0.09),            # 0.3 * 0.3 = 0.09
        (0.9, 0.8, 0.72),            # 0.9 * 0.8 = 0.72
        (0.001, 0.999, 0.000999),    # 0.001 * 0.999 = 0.000999
    ],
)
def test_independent_mechanisms_multiply(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=0.0)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.5, 0.2),             # min(0.2, 0.5) = 0.2
        (0.5, 0.2, 0.2),             # min(0.5, 0.2) = 0.2
        (0.01, 0.03, 0.01),          # min(0.01, 0.03) = 0.01
        (0.3, 0.3, 0.3),             # min(0.3, 0.3) = 0.3
        (0.9, 0.8, 0.8),             # min(0.9, 0.8) = 0.8
        (0.001, 0.999, 0.001),       # min(0.001, 0.999) = 0.001
    ],
)
def test_shared_mechanism_gives_rarer_fraction(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=1.0)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("f_a, f_b", PAIRS)
def test_default_cross_resistance_is_independent(f_a, f_b):
    expected = f_a * f_b  # default cross_resistance = 0, so the product
    assert double_resistant_fraction(f_a, f_b) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("f_a, f_b", PAIRS)
@pytest.mark.parametrize("cross", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_intermediate_lies_between_endpoints(f_a, f_b, cross):
    lower = f_a * f_b      # value at cross_resistance = 0
    upper = min(f_a, f_b)  # value at cross_resistance = 1
    result = double_resistant_fraction(f_a, f_b, cross)
    assert lower - 1e-12 <= result <= upper + 1e-12


@pytest.mark.parametrize("f_a, f_b", PAIRS)
def test_non_decreasing_in_cross_resistance(f_a, f_b):
    values = [
        double_resistant_fraction(f_a, f_b, float(c))
        for c in np.linspace(0.0, 1.0, 21)
    ]
    assert np.all(np.diff(values) >= -1e-12)


@pytest.mark.parametrize("f_a, f_b", PAIRS)
@pytest.mark.parametrize("cross", [0.0, 0.5, 1.0])
def test_symmetric_in_the_two_drugs(f_a, f_b, cross):
    forward = double_resistant_fraction(f_a, f_b, cross)
    backward = double_resistant_fraction(f_b, f_a, cross)
    assert forward == pytest.approx(backward, rel=1e-9)


@pytest.mark.parametrize("cross", [0.0, 0.5, 1.0])
def test_universal_resistance_to_one_drug_leaves_other_fraction(cross):
    # 1.0 * 0.4 = 0.4 and min(1.0, 0.4) = 0.4, so every interpolation gives 0.4
    assert double_resistant_fraction(1.0, 0.4, cross) == pytest.approx(0.4)


# NOT SETTLED: "Intermediate values interpolate" gives no formula. Is the interpolation linear in cross_resistance, f_a*f_b + c*(min(f_a, f_b) - f_a*f_b), geometric, or something else?
