# generated: haiku / code-visible / volume-ratio
import numpy as np
import pytest
import psychrolib
from psychrolib import GetMoistAirVolume

psychrolib.SetUnitSystem(psychrolib.SI)

# Independent reference constants (ASHRAE Handbook - Fundamentals 2017, ch. 1, eqn 26)
R_DA_SI = 287.042        # J kg^-1 K^-1, gas constant of dry air
INV_EPSILON = 1.607858   # 1 / 0.621945 = M_air / M_water, the coefficient in eqn 26
K_OFFSET = 273.15        # Celsius to Kelvin offset


def _reference_volume(t_celsius, w, p_pa):
    """Specific volume of moist air, m^3 kg^-1 of dry air, from eqn 26."""
    t_kelvin = t_celsius + K_OFFSET
    return R_DA_SI * t_kelvin * (1.0 + INV_EPSILON * w) / p_pa


def test_dry_air_20C_sea_level_matches_ideal_gas_value():
    # Dry air at 20 C and 101325 Pa: v = R_da * T / p
    v = GetMoistAirVolume(20.0, 0.0, 101325.0)
    assert v == pytest.approx(0.830440, rel=1e-5)


def test_dry_air_matches_ideal_gas_law_exactly():
    t_c, p = 15.0, 98000.0
    expected = R_DA_SI * (t_c + K_OFFSET) / p
    np.testing.assert_allclose(GetMoistAirVolume(t_c, 0.0, p), expected, rtol=1e-9)


@pytest.mark.parametrize(
    "t_c, w, p_pa",
    [
        (30.0, 0.02, 101325.0),
        (0.0, 0.005, 101325.0),
        (-40.0, 0.0005, 70000.0),
        (45.0, 0.03, 90000.0),
        (25.0, 0.0, 101325.0),
        (10.0, 0.012, 85000.0),
    ],
)
def test_moist_air_matches_eqn26_reference(t_c, w, p_pa):
    expected = _reference_volume(t_c, w, p_pa)
    np.testing.assert_allclose(GetMoistAirVolume(t_c, w, p_pa), expected, rtol=1e-9)


def test_humidity_coefficient_is_1_607858():
    # v(w) / v(0) at fixed T and P must equal 1 + 1.607858 * w
    t_c, p_pa, w = 30.0, 101325.0, 0.02
    ratio = GetMoistAirVolume(t_c, w, p_pa) / GetMoistAirVolume(t_c, 0.0, p_pa)
    np.testing.assert_allclose(ratio, 1.0 + INV_EPSILON * w, rtol=1e-9)


def test_volume_is_inversely_proportional_to_pressure():
    t_c, w = 20.0, 0.01
    v_low = GetMoistAirVolume(t_c, w, 50000.0)
    v_high = GetMoistAirVolume(t_c, w, 100000.0)
    np.testing.assert_allclose(v_low / v_high, 2.0, rtol=1e-9)


def test_volume_is_proportional_to_absolute_temperature():
    w, p_pa = 0.01, 101325.0
    t1, t2 = 0.0, 40.0
    ratio = GetMoistAirVolume(t2, w, p_pa) / GetMoistAirVolume(t1, w, p_pa)
    np.testing.assert_allclose(ratio, (t2 + K_OFFSET) / (t1 + K_OFFSET), rtol=1e-9)


def test_volume_increases_with_humidity_ratio():
    t_c, p_pa = 25.0, 101325.0
    humidities = [0.0, 0.005, 0.01, 0.02, 0.03]
    volumes = [GetMoistAirVolume(t_c, w, p_pa) for w in humidities]
    assert all(b > a for a, b in zip(volumes, volumes[1:]))


def test_zero_humidity_ratio_is_bounded_and_close_to_dry_air():
    # HumRatio = 0 is clamped to a tiny positive minimum; result must still match dry air
    t_c, p_pa = 20.0, 101325.0
    expected = _reference_volume(t_c, 0.0, p_pa)
    np.testing.assert_allclose(GetMoistAirVolume(t_c, 0.0, p_pa), expected, rtol=1e-6)


def test_negative_humidity_ratio_raises_value_error():
    with pytest.raises(ValueError):
        GetMoistAirVolume(20.0, -0.001, 101325.0)


def test_result_is_positive_for_valid_inputs():
    assert GetMoistAirVolume(20.0, 0.01, 101325.0) > 0.0
