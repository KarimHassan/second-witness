import numpy as np
import pytest

from cellsim.cell.combination import double_resistant_fraction


FRACTION_PAIRS = [
    (0.2, 0.3),
    (0.3, 0.2),
    (0.5, 0.5),
    (0.01, 0.9),
    (1e-6, 1e-4),
]


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.06),        # 0.2 * 0.3 = 0.06
        (0.5, 0.5, 0.25),        # 0.5 * 0.5 = 0.25
        (0.01, 0.9, 0.009),      # 0.01 * 0.9 = 0.009
        (1e-6, 1e-4, 1e-10),     # 1e-6 * 1e-4 = 1e-10
    ],
)
def test_independent_mechanisms_multiply(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=0.0)
    assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_default_cross_resistance_is_independent():
    # default 0 -> 0.4 * 0.25 = 0.1
    assert double_resistant_fraction(0.4, 0.25) == pytest.approx(0.1, rel=1e-12)


@pytest.mark.parametrize(
    "f_a, f_b, expected",
    [
        (0.2, 0.3, 0.2),         # min(0.2, 0.3) = 0.2
        (0.3, 0.2, 0.2),         # min(0.3, 0.2) = 0.2
        (0.5, 0.5, 0.5),         # min(0.5, 0.5) = 0.5
        (0.01, 0.9, 0.01),       # min(0.01, 0.9) = 0.01
        (1e-6, 1e-4, 1e-6),      # min(1e-6, 1e-4) = 1e-6
    ],
)
def test_shared_mechanism_gives_minimum(f_a, f_b, expected):
    result = double_resistant_fraction(f_a, f_b, cross_resistance=1.0)
    assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("f_a, f_b", FRACTION_PAIRS)
@pytest.mark.parametrize("c", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_intermediate_lies_between_endpoints(f_a, f_b, c):
    low = f_a * f_b          # independent endpoint
    high = min(f_a, f_b)     # shared-mechanism endpoint
    result = double_resistant_fraction(f_a, f_b, cross_resistance=c)
    assert low * (1 - 1e-12) <= result <= high * (1 + 1e-12)


@pytest.mark.parametrize("f_a, f_b", FRACTION_PAIRS)
def test_non_decreasing_in_cross_resistance(f_a, f_b):
    values = np.array(
        [double_resistant_fraction(f_a, f_b, float(c)) for c in np.linspace(0.0, 1.0, 21)]
    )
    # interpolating from f_a*f_b up to min(f_a, f_b) should never go down
    assert np.all(np.diff(values) >= -1e-12 * min(f_a, f_b))


@pytest.mark.parametrize("c", [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("f_a, f_b", FRACTION_PAIRS)
def test_symmetric_in_the_two_drugs(f_a, f_b, c):
    forward = double_resistant_fraction(f_a, f_b, c)
    reverse = double_resistant_fraction(f_b, f_a, c)
    assert forward == pytest.approx(reverse, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_no_resistance_to_one_drug_gives_zero(c):
    # 0 * 0.4 = 0 and min(0, 0.4) = 0, so any interpolation is 0
    assert double_resistant_fraction(0.0, 0.4, c) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_universal_resistance_to_one_drug_gives_other_fraction(c):
    # 1 * 0.4 = 0.4 and min(1, 0.4) = 0.4, so any interpolation is 0.4
    assert double_resistant_fraction(1.0, 0.4, c) == pytest.approx(0.4, rel=1e-12)

# NOT SETTLED: "Intermediate values interpolate" gives no formula, so should intermediate cross_resistance interpolate linearly, geometrically, or in some other way between f_a*f_b and min(f_a, f_b)?
