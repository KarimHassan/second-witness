# generated: haiku / code-visible / humratio-pressure
import numpy as np
import pytest

import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

WATER_TO_AIR_MOLAR_MASS_RATIO = 0.621945
MIN_HUM_RATIO = getattr(psychrolib, "MIN_HUM_RATIO", 1e-7)


def _expected_hum_ratio(vap_pres, pressure):
    return max(WATER_TO_AIR_MOLAR_MASS_RATIO * vap_pres / pressure, MIN_HUM_RATIO)


def test_standard_atmosphere_1000_pa_matches_formula():
    result = psychrolib.GetHumRatioFromVapPres(1000.0, 101325.0)
    assert result == pytest.approx(0.621945 * 1000.0 / 101325.0, rel=1e-12)


def test_standard_atmosphere_1000_pa_known_value():
    # W = 0.621945 * 1000 / 101325 ≈ 0.0061384 kg/kg
    result = psychrolib.GetHumRatioFromVapPres(1000.0, 101325.0)
    assert result == pytest.approx(0.0061384, rel=1e-4)


def test_saturation_vapor_pressure_20C_known_value():
    # Saturation vapour pressure at 20 °C ≈ 2339.2 Pa; W ≈ 0.014357 kg/kg at 101325 Pa
    result = psychrolib.GetHumRatioFromVapPres(2339.2, 101325.0)
    assert result == pytest.approx(0.014357, rel=1e-4)


def test_matches_formula_across_typical_range():
    pressures = [70000.0, 90000.0, 101325.0, 110000.0]
    vap_pressures = [10.0, 500.0, 1500.0, 3000.0]
    for p in pressures:
        for pv in vap_pressures:
            if pv >= p:
                continue
            result = psychrolib.GetHumRatioFromVapPres(pv, p)
            assert result == pytest.approx(_expected_hum_ratio(pv, p), rel=1e-12)


def test_linear_in_vapor_pressure():
    p = 101325.0
    w1 = psychrolib.GetHumRatioFromVapPres(1000.0, p)
    w2 = psychrolib.GetHumRatioFromVapPres(2000.0, p)
    assert w2 == pytest.approx(2.0 * w1, rel=1e-12)


def test_inversely_proportional_to_pressure():
    pv = 1500.0
    w_low = psychrolib.GetHumRatioFromVapPres(pv, 90000.0)
    w_high = psychrolib.GetHumRatioFromVapPres(pv, 110000.0)
    assert w_low * 90000.0 == pytest.approx(w_high * 110000.0, rel=1e-12)


def test_ratio_of_results_matches_ratio_of_inputs():
    p = 101325.0
    w_a = psychrolib.GetHumRatioFromVapPres(1200.0, p)
    w_b = psychrolib.GetHumRatioFromVapPres(3600.0, p)
    assert w_b / w_a == pytest.approx(3.0, rel=1e-12)


def test_returns_float():
    result = psychrolib.GetHumRatioFromVapPres(1000.0, 101325.0)
    assert isinstance(result, float)


def test_positive_inputs_give_positive_output():
    result = psychrolib.GetHumRatioFromVapPres(500.0, 101325.0)
    assert result > 0.0


def test_zero_vapor_pressure_returns_minimum_humidity_ratio():
    result = psychrolib.GetHumRatioFromVapPres(0.0, 101325.0)
    assert result == pytest.approx(MIN_HUM_RATIO, rel=1e-12)
    assert result >= 0.0


def test_negative_vapor_pressure_raises_value_error():
    with pytest.raises(ValueError):
        psychrolib.GetHumRatioFromVapPres(-1.0, 101325.0)


def test_numpy_float_input_matches_python_float():
    py_result = psychrolib.GetHumRatioFromVapPres(1000.0, 101325.0)
    np_result = psychrolib.GetHumRatioFromVapPres(np.float64(1000.0), np.float64(101325.0))
    assert np_result == pytest.approx(py_result, rel=1e-12)
