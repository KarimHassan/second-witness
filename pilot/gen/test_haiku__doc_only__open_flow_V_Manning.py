# generated: haiku / doc-only / open_flow.V_Manning
from math import isclose

import numpy as np
import pytest

from fluids.open_flow import V_Manning


# V = (1/n) * Rh^(2/3) * S^0.5

def test_unit_inputs_give_unit_velocity():
    # (1/1) * 1^(2/3) * 1^0.5 = 1 * 1 * 1 = 1
    assert V_Manning(1.0, 1.0, 1.0) == pytest.approx(1.0, rel=1e-12)


def test_roughness_inverse_proportionality():
    # n = 2: (1/2) * 1 * 1 = 0.5
    assert V_Manning(1.0, 1.0, 2.0) == pytest.approx(0.5, rel=1e-12)
    # n = 0.5: (1/0.5) * 1 * 1 = 2
    assert V_Manning(1.0, 1.0, 0.5) == pytest.approx(2.0, rel=1e-12)


def test_hydraulic_radius_power_two_thirds():
    # Rh = 8: 8^(2/3) = (8^(1/3))^2 = 2^2 = 4; V = 1 * 4 * 1 = 4
    assert V_Manning(8.0, 1.0, 1.0) == pytest.approx(4.0, rel=1e-12)
    # Rh = 27: 27^(2/3) = (3)^2 = 9; V = 9
    assert V_Manning(27.0, 1.0, 1.0) == pytest.approx(9.0, rel=1e-12)
    # Rh = 1/8: (1/8)^(2/3) = (1/2)^2 = 1/4; V = 0.25
    assert V_Manning(0.125, 1.0, 1.0) == pytest.approx(0.25, rel=1e-12)


def test_slope_square_root():
    # S = 0.25: 0.25^0.5 = 0.5; V = 1 * 1 * 0.5 = 0.5
    assert V_Manning(1.0, 0.25, 1.0) == pytest.approx(0.5, rel=1e-12)
    # S = 4: 4^0.5 = 2; V = 2
    assert V_Manning(1.0, 4.0, 1.0) == pytest.approx(2.0, rel=1e-12)


def test_combined_exact_value():
    # Rh = 64: 64^(2/3) = 16; S = 0.01: 0.01^0.5 = 0.1; n = 0.1: 1/0.1 = 10
    # V = 10 * 16 * 0.1 = 16
    assert V_Manning(64.0, 0.01, 0.1) == pytest.approx(16.0, rel=1e-12)


def test_combined_scaling_exact_value():
    # Rh = 8: 4; S = 4: 2; n = 0.5: 2 -> V = 2 * 4 * 2 = 16
    assert V_Manning(8.0, 4.0, 0.5) == pytest.approx(16.0, rel=1e-12)


def test_cited_example_cengel():
    # Rh = 0.2859: ln(0.2859) ≈ -1.25212, times 2/3 ≈ -0.834747,
    #   exp ≈ 0.43396, so Rh^(2/3) ≈ 0.43396
    # S = 0.005236: sqrt ≈ 0.072360
    # n = 0.03: 1/n ≈ 33.333
    # V ≈ 33.333 * 0.43396 * 0.072360 ≈ 1.04671 (docstring value 1.046778)
    assert V_Manning(0.2859, 0.005236, 0.03) == pytest.approx(1.046778, rel=1e-4)


def test_scaling_hydraulic_radius_by_eight():
    # Rh x 8 multiplies Rh^(2/3) by 8^(2/3) = 4
    base = V_Manning(2.0, 0.01, 0.05)
    scaled = V_Manning(16.0, 0.01, 0.05)
    assert scaled / base == pytest.approx(4.0, rel=1e-12)


def test_scaling_slope_by_four():
    # S x 4 multiplies S^0.5 by 2
    base = V_Manning(2.0, 0.01, 0.05)
    scaled = V_Manning(2.0, 0.04, 0.05)
    assert scaled / base == pytest.approx(2.0, rel=1e-12)


def test_roughness_doubling_halves_velocity():
    # (1/0.06) / (1/0.03) = 0.5
    base = V_Manning(0.3, 0.002, 0.03)
    doubled = V_Manning(0.3, 0.002, 0.06)
    assert doubled / base == pytest.approx(0.5, rel=1e-12)


def test_zero_slope_gives_zero_velocity():
    # S = 0: 0^0.5 = 0; V = 0
    assert V_Manning(1.0, 0.0, 0.03) == 0.0


def test_zero_hydraulic_radius_gives_zero_velocity():
    # Rh = 0: 0^(2/3) = 0; V = 0
    assert V_Manning(0.0, 0.01, 0.03) == 0.0


@pytest.mark.parametrize("Rh, S, n", [
    (0.5, 0.001, 0.025),
    (3.0, 0.02, 0.035),
    (1.2, 0.0004, 0.013),
])
def test_matches_closed_form(Rh, S, n):
    expected = (1.0 / n) * np.power(Rh, 2.0 / 3.0) * np.sqrt(S)
    assert V_Manning(Rh, S, n) == pytest.approx(float(expected), rel=1e-12)


def test_returns_float():
    result = V_Manning(1.0, 1.0, 1.0)
    assert isinstance(result, float)


def test_velocity_increases_with_slope():
    assert V_Manning(1.0, 0.04, 0.03) > V_Manning(1.0, 0.01, 0.03)
