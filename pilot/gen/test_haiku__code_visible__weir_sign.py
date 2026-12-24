# generated: haiku / code-visible / weir-sign
import math

import numpy as np
import pytest

from fluids.open_flow import Q_weir_V_Shen

# Independent reference, transcribed from the documented equation:
#   Q = C * tan(theta/2) * sqrt(g) * (h1 + k)**2.5
# with C and k linearly interpolated in the tabulated angles.
# NOTE: the implementation currently computes (h1 - k)**2.5, which disagrees
# with the documented (h1 + k)**2.5. These tests follow the documentation, so
# the implementation is expected to fail them until that discrepancy is resolved.
G = 9.80665
ANGLES = np.array([20.0, 40.0, 60.0, 80.0, 100.0])
CS = np.array([0.59, 0.58, 0.575, 0.575, 0.58])
KS = np.array([0.0028, 0.0017, 0.0012, 0.001, 0.001])


def _reference(h1, angle):
    C = float(np.interp(angle, ANGLES, CS))
    k = float(np.interp(angle, ANGLES, KS))
    return C * math.tan(math.radians(angle) / 2.0) * math.sqrt(G) * (h1 + k) ** 2.5


@pytest.mark.parametrize("angle", [20, 30, 45, 60, 75, 90, 100])
@pytest.mark.parametrize("h1", [0.05, 0.1, 0.3, 0.6])
def test_matches_documented_equation(h1, angle):
    got = Q_weir_V_Shen(h1, angle=angle)
    expected = _reference(h1, angle)
    assert math.isclose(got, expected, rel_tol=1e-9)


def test_docstring_example_value():
    # Value printed in the docstring; tolerance allows for hand-rounded g and k.
    got = Q_weir_V_Shen(0.6, angle=45)
    assert math.isclose(got, 0.21071725775478, rel_tol=2e-3)


@pytest.mark.parametrize(
    "angle, C, k",
    [(20, 0.59, 0.0028), (40, 0.58, 0.0017), (60, 0.575, 0.0012),
     (80, 0.575, 0.001), (100, 0.58, 0.001)],
)
def test_tabulated_angles_use_exact_coefficients(angle, C, k):
    h1 = 0.3
    expected = (
        C * math.tan(math.radians(angle) / 2.0) * math.sqrt(G) * (h1 + k) ** 2.5
    )
    assert math.isclose(Q_weir_V_Shen(h1, angle=angle), expected, rel_tol=1e-9)


def test_default_angle_is_90_degrees():
    h1 = 0.4
    assert math.isclose(Q_weir_V_Shen(h1), Q_weir_V_Shen(h1, angle=90), rel_tol=1e-12)
    assert math.isclose(Q_weir_V_Shen(h1), _reference(h1, 90), rel_tol=1e-9)


def test_flow_increases_with_head():
    angle = 90
    heads = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    flows = [Q_weir_V_Shen(h, angle=angle) for h in heads]
    assert all(b > a for a, b in zip(flows, flows[1:]))


def test_flow_is_positive_for_positive_head():
    assert Q_weir_V_Shen(0.05, angle=90) > 0.0
    assert Q_weir_V_Shen(0.6, angle=45) > 0.0


def test_returns_real_number():
    result = Q_weir_V_Shen(0.5, angle=60)
    assert isinstance(result, (float, np.floating))
    assert math.isfinite(result)
