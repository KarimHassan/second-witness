# generated: haiku / undocumented / humratio-pressure
# Expected formula (ASHRAE Fundamentals, humidity ratio from water vapour pressure):
#     W = 0.621945 * Pv / (P - Pv), floored at MIN_HUM_RATIO.
# The implementation under test divides by P rather than (P - Pv), so the
# formula-based tests below are expected to fail against it.
import numpy as np
import pytest

import psychrolib
from psychrolib import GetHumRatioFromVapPres

psychrolib.SetUnitSystem(psychrolib.SI)


def _expected(pv, p):
    return max(0.621945 * pv / (p - pv), psychrolib.MIN_HUM_RATIO)


def test_known_value_standard_atmosphere():
    # Pv ~ saturation vapour pressure at 20 C; P = standard atmosphere.
    pv = 2339.2
    p = 101325.0
    assert GetHumRatioFromVapPres(pv, p) == pytest.approx(0.014698, rel=1e-4)


def test_known_value_high_altitude():
    pv = 1000.0
    p = 79495.0
    assert GetHumRatioFromVapPres(pv, p) == pytest.approx(0.0079234, rel=1e-4)


@pytest.mark.parametrize(
    "pv, p",
    [
        (100.0, 101325.0),
        (1000.0, 90000.0),
        (3000.0, 101325.0),
        (500.0, 50000.0),
    ],
)
def test_matches_formula(pv, p):
    assert GetHumRatioFromVapPres(pv, p) == pytest.approx(
        0.621945 * pv / (p - pv), rel=1e-12
    )


@pytest.mark.parametrize("pv, p", [(100.0, 101325.0), (2339.2, 101325.0), (800.0, 60000.0)])
def test_matches_floored_expected(pv, p):
    assert GetHumRatioFromVapPres(pv, p) == pytest.approx(_expected(pv, p), rel=1e-12)


def test_zero_vapour_pressure_is_floored_to_min_hum_ratio():
    assert GetHumRatioFromVapPres(0.0, 101325.0) == pytest.approx(psychrolib.MIN_HUM_RATIO)


def test_tiny_vapour_pressure_is_floored_to_min_hum_ratio():
    assert GetHumRatioFromVapPres(1e-6, 101325.0) == pytest.approx(psychrolib.MIN_HUM_RATIO)


def test_negative_vapour_pressure_raises_value_error():
    with pytest.raises(ValueError):
        GetHumRatioFromVapPres(-1.0, 101325.0)


def test_humidity_ratio_increases_with_vapour_pressure():
    pvs = np.linspace(10.0, 5000.0, 50)
    values = np.array([GetHumRatioFromVapPres(pv, 101325.0) for pv in pvs])
    assert np.all(np.diff(values) > 0)


def test_humidity_ratio_is_nonnegative_over_range():
    pvs = np.linspace(0.0, 5000.0, 50)
    values = np.array([GetHumRatioFromVapPres(pv, 101325.0) for pv in pvs])
    assert np.all(values >= 0.0)


def test_pressure_dependence_follows_formula():
    pv = 100.0
    p = 1.0e5
    w1 = GetHumRatioFromVapPres(pv, p)
    w2 = GetHumRatioFromVapPres(pv, 2.0 * p)
    assert w1 / w2 == pytest.approx((2.0 * p - pv) / (p - pv), rel=1e-6)


def test_returns_float():
    assert isinstance(GetHumRatioFromVapPres(2339.2, 101325.0), float)
