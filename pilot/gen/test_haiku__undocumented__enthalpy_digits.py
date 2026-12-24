# generated: haiku / undocumented / enthalpy-digits
import numpy as np
import pytest

import psychrolib
from psychrolib import GetMoistAirEnthalpy

psychrolib.SetUnitSystem(psychrolib.SI)

# Standard SI moist-air enthalpy (ASHRAE Fundamentals):
#   h [kJ/kg dry air] = 1.006 * t + W * (2501 + 1.86 * t),  t in C, W in kg/kg
# Returned here in J/kg, so multiply by 1000.
# 2501 kJ/kg is the latent heat of vaporization of water at 0 C.


def _reference_enthalpy_j_per_kg(t_c, w):
    return (1.006 * t_c + w * (2501.0 + 1.86 * t_c)) * 1000.0


# (dry-bulb C, humidity ratio kg/kg, expected enthalpy J/kg)
REFERENCE_CASES = [
    (0.0, 0.005, 12505.0),
    (20.0, 0.01, 45502.0),
    (25.0, 0.001, 27697.5),
    (30.0, 0.02, 81316.0),
    (-10.0, 0.002, -5095.2),
]


@pytest.mark.parametrize("t_c, w, expected", REFERENCE_CASES)
def test_enthalpy_matches_reference_values(t_c, w, expected):
    result = GetMoistAirEnthalpy(t_c, w)
    assert result == pytest.approx(expected, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("t_c, w", [(-20.0, 0.0005), (0.0, 0.003), (15.0, 0.012), (40.0, 0.03)])
def test_enthalpy_matches_standard_formula_sweep(t_c, w):
    result = GetMoistAirEnthalpy(t_c, w)
    assert result == pytest.approx(_reference_enthalpy_j_per_kg(t_c, w), rel=1e-9, abs=1e-6)


def test_dry_air_enthalpy_is_sensible_heat_only():
    # With W = 0 the enthalpy is 1.006 kJ/kg/K * t. The implementation clamps W to a
    # tiny positive minimum, which adds well under 1 J/kg.
    t_c = 20.0
    result = GetMoistAirEnthalpy(t_c, 0.0)
    assert result == pytest.approx(1.006 * t_c * 1000.0, abs=1.0)


def test_zero_humidity_at_zero_c_is_near_zero():
    result = GetMoistAirEnthalpy(0.0, 0.0)
    assert result == pytest.approx(0.0, abs=1.0)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError, match="negative"):
        GetMoistAirEnthalpy(20.0, -1e-6)


def test_result_is_finite_float_for_zero_humidity():
    result = GetMoistAirEnthalpy(25.0, 0.0)
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_enthalpy_increases_strictly_with_humidity_ratio():
    t_c = 20.0
    ws = np.linspace(0.0, 0.03, 31)
    hs = np.array([GetMoistAirEnthalpy(t_c, float(w)) for w in ws])
    assert np.all(np.diff(hs) > 0.0)


def test_enthalpy_is_linear_in_humidity_ratio_at_fixed_temperature():
    t_c = 15.0
    w1, w2 = 0.002, 0.012
    h1 = GetMoistAirEnthalpy(t_c, w1)
    h2 = GetMoistAirEnthalpy(t_c, w2)
    expected_delta = (w2 - w1) * (2501.0 + 1.86 * t_c) * 1000.0
    assert (h2 - h1) == pytest.approx(expected_delta, rel=1e-9, abs=1e-6)


def test_enthalpy_increases_with_dry_bulb_temperature_at_fixed_humidity():
    w = 0.008
    temps = np.linspace(-10.0, 40.0, 26)
    hs = np.array([GetMoistAirEnthalpy(float(t), w) for t in temps])
    assert np.all(np.diff(hs) > 0.0)
