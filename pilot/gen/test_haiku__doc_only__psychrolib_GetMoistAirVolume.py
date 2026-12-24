# generated: haiku / doc-only / psychrolib.GetMoistAirVolume
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

# ASHRAE Fundamentals (2017) ch. 1 eqn 26, SI form:
#   v = R_da * (T_db + 273.15) * (1 + 1.6078 * W) / P
# R_da = 287.042 J kg^-1 K^-1 (dry air gas constant), T in degC, W in kg/kg, P in Pa.
R_DA_SI = 287.042
MOIST_COEF = 1.6078
REL = 1e-5


def _expected_volume(t_c, w, p_pa):
    return R_DA_SI * (t_c + 273.15) * (1.0 + MOIST_COEF * w) / p_pa


def test_dry_air_standard_conditions():
    # T = 20 C -> T_K = 293.15; W = 0; P = 101325 Pa
    # v = 287.042 * 293.15 * 1 / 101325 = 84146.362 / 101325 = 0.830460
    got = psychrolib.GetMoistAirVolume(20.0, 0.0, 101325.0)
    assert got == pytest.approx(0.830460, rel=REL)
    assert got == pytest.approx(_expected_volume(20.0, 0.0, 101325.0), rel=REL)


def test_moist_air_standard_conditions():
    # T = 20 C; W = 0.01; P = 101325 Pa
    # v = 0.830460 * (1 + 1.6078 * 0.01) = 0.830460 * 1.016078 = 0.843812
    got = psychrolib.GetMoistAirVolume(20.0, 0.01, 101325.0)
    assert got == pytest.approx(0.843812, rel=REL)


def test_freezing_dry_air():
    # T = 0 C -> T_K = 273.15; W = 0; P = 101325 Pa
    # v = 287.042 * 273.15 / 101325 = 78405.522 / 101325 = 0.773802
    got = psychrolib.GetMoistAirVolume(0.0, 0.0, 101325.0)
    assert got == pytest.approx(0.773802, rel=REL)


def test_low_temperature_dry_air():
    # T = -40 C -> T_K = 233.15; W = 0; P = 101325 Pa
    # v = 287.042 * 233.15 / 101325 = 66923.842 / 101325 = 0.660487
    got = psychrolib.GetMoistAirVolume(-40.0, 0.0, 101325.0)
    assert got == pytest.approx(0.660487, rel=REL)


def test_hot_humid_air_matches_equation():
    # T = 50 C -> T_K = 323.15; W = 0.02; P = 90000 Pa
    # v = 287.042 * 323.15 * (1 + 1.6078*0.02) / 90000
    #   = 92767.622 * 1.032156 / 90000 = 95750.8 / 90000 = 1.063898
    got = psychrolib.GetMoistAirVolume(50.0, 0.02, 90000.0)
    assert got == pytest.approx(_expected_volume(50.0, 0.02, 90000.0), rel=REL)
    assert got == pytest.approx(1.063898, rel=1e-4)


def test_moist_factor_is_one_plus_coefficient_times_humidity_ratio():
    # v(T, W, P) / v(T, 0, P) must equal 1 + 1.6078 * W, independent of T and P.
    for t_c, p_pa in [(-10.0, 95000.0), (25.0, 101325.0), (40.0, 85000.0)]:
        v0 = psychrolib.GetMoistAirVolume(t_c, 0.0, p_pa)
        for w in [0.001, 0.005, 0.01, 0.02]:
            vw = psychrolib.GetMoistAirVolume(t_c, w, p_pa)
            # e.g. W = 0.01 -> ratio = 1.016078
            assert vw / v0 == pytest.approx(1.0 + MOIST_COEF * w, rel=REL)


def test_volume_inversely_proportional_to_pressure():
    # Doubling P at fixed T, W halves v:
    # v(20 C, 0, 2*101325) = 0.830460 / 2 = 0.415230
    v1 = psychrolib.GetMoistAirVolume(20.0, 0.005, 101325.0)
    v2 = psychrolib.GetMoistAirVolume(20.0, 0.005, 2.0 * 101325.0)
    assert v1 / v2 == pytest.approx(2.0, rel=REL)
    assert psychrolib.GetMoistAirVolume(20.0, 0.0, 2.0 * 101325.0) == pytest.approx(0.415230, rel=REL)


def test_volume_proportional_to_absolute_temperature():
    # At fixed W, P: v(T1)/v(T2) = (T1+273.15)/(T2+273.15).
    # e.g. 20 C vs 0 C: 293.15 / 273.15 = 1.073205
    v20 = psychrolib.GetMoistAirVolume(20.0, 0.0, 101325.0)
    v0 = psychrolib.GetMoistAirVolume(0.0, 0.0, 101325.0)
    assert v20 / v0 == pytest.approx(293.15 / 273.15, rel=REL)


def test_volume_increases_with_temperature():
    temps = np.linspace(-30.0, 50.0, 41)
    vols = np.array([psychrolib.GetMoistAirVolume(float(t), 0.008, 101325.0) for t in temps])
    assert np.all(np.diff(vols) > 0.0)


def test_volume_increases_with_humidity_ratio():
    ws = np.linspace(0.0, 0.03, 31)
    vols = np.array([psychrolib.GetMoistAirVolume(25.0, float(w), 101325.0) for w in ws])
    assert np.all(np.diff(vols) > 0.0)


def test_volume_decreases_with_pressure():
    ps = np.linspace(70000.0, 110000.0, 41)
    vols = np.array([psychrolib.GetMoistAirVolume(20.0, 0.01, float(p)) for p in ps])
    assert np.all(np.diff(vols) < 0.0)


def test_volume_is_positive_over_typical_range():
    for t_c in [-20.0, 0.0, 20.0, 45.0]:
        for w in [0.0, 0.005, 0.02]:
            for p_pa in [80000.0, 101325.0]:
                assert psychrolib.GetMoistAirVolume(t_c, w, p_pa) > 0.0
