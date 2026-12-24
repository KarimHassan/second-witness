# generated: haiku / informed / enthalpy-digits
import numpy as np
import pytest

import psychrolib
from psychrolib import GetMoistAirEnthalpy

psychrolib.SetUnitSystem(psychrolib.SI)

# Reference: ASHRAE Handbook - Fundamentals (2017), ch. 1, eqn 30 (SI form):
#   h [kJ/kg_dry_air] = 1.006 * t + W * (2501 + 1.86 * t)
# The function returns J/kg, so expected = 1000 * (1.006*t + W*(2501 + 1.86*t)).
# NOTE: the implementation uses 2051 where eqn 30 uses 2501. Tests that depend on
# the humidity term are expected to fail against the current code; that reflects
# the discrepancy with the cited equation.

# Tolerance in J/kg. Covers the lower bound applied to HumRatio, which adds well under 1 J/kg.
ABS_TOL_J = 1.0


def test_dry_air_enthalpy_is_1006_t_at_zero_humidity():
    # t=25, W=0: 1000 * (1.006*25 + 0) = 1000 * 25.15 = 25150
    assert GetMoistAirEnthalpy(25.0, 0.0) == pytest.approx(25150.0, abs=ABS_TOL_J)


@pytest.mark.parametrize(
    "t, w, expected",
    [
        # t=0, W=0: 1000 * (1.006*0 + 0*(2501 + 0)) = 0
        (0.0, 0.0, 0.0),
        # t=20, W=0.010: 1000 * (1.006*20 + 0.010*(2501 + 1.86*20))
        #   = 1000 * (20.12 + 0.010*2538.2) = 1000 * (20.12 + 25.382) = 45502
        (20.0, 0.010, 45502.0),
        # t=-10, W=0.001: 1000 * (1.006*(-10) + 0.001*(2501 + 1.86*(-10)))
        #   = 1000 * (-10.06 + 0.001*2482.4) = 1000 * (-10.06 + 2.4824) = -7577.6
        (-10.0, 0.001, -7577.6),
        # t=35, W=0.020: 1000 * (1.006*35 + 0.020*(2501 + 1.86*35))
        #   = 1000 * (35.21 + 0.020*2566.1) = 1000 * (35.21 + 51.322) = 86532
        (35.0, 0.020, 86532.0),
    ],
)
def test_matches_eqn30_at_fixed_points(t, w, expected):
    assert GetMoistAirEnthalpy(t, w) == pytest.approx(expected, abs=ABS_TOL_J)


def test_humidity_slope_at_20C_matches_eqn30():
    t = 20.0
    h_low = GetMoistAirEnthalpy(t, 0.005)
    h_high = GetMoistAirEnthalpy(t, 0.015)
    # d(h)/dW = 1000 * (2501 + 1.86*20) = 1000 * 2538.2 = 2538200 J/kg per unit W
    # delta over W in [0.005, 0.015] = 0.010 * 2538200 = 25382
    assert h_high - h_low == pytest.approx(25382.0, abs=ABS_TOL_J)


def test_matches_eqn30_over_grid():
    t = np.linspace(-20.0, 45.0, 14)
    w = np.linspace(0.001, 0.030, 15)
    T, W = np.meshgrid(t, w)
    expected = 1000.0 * (1.006 * T + W * (2501.0 + 1.86 * T))
    actual = np.array(
        [GetMoistAirEnthalpy(float(a), float(b)) for a, b in zip(T.ravel(), W.ravel())]
    ).reshape(T.shape)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=ABS_TOL_J)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetMoistAirEnthalpy(20.0, -0.001)
