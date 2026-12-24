# generated: haiku / code-visible / wetbulb-sign
import numpy as np
import psychrolib
import pytest
from psychrolib import GetHumRatioFromTWetBulb, GetSatHumRatio

psychrolib.SetUnitSystem(psychrolib.SI)

# Note: ASHRAE 2017 Fundamentals ch. 1 eqn 35 (SI, wet bulb >= 0 C) has
# "-4.186 * tl" in the denominator. The implementation under test uses "+4.186 * tl".
# This makes the saturation identity and the eqn-35 reference test below fail.

ABOVE_FREEZING_CASES = [
    (25.0, 18.0, 101325.0),
    (10.0, 5.0, 101325.0),
    (40.0, 20.0, 90000.0),
    (0.5, 0.0, 101325.0),
    (30.0, 12.0, 85000.0),
]

BELOW_FREEZING_CASES = [
    (-5.0, -10.0, 101325.0),
    (-15.0, -20.0, 101325.0),
    (-2.0, -8.0, 90000.0),
    (-10.0, -10.0, 101325.0),
]


def _ashrae_eqn35_si(t, tl, p):
    """Independent transcription of ASHRAE 2017 ch. 1 eqn 35 (SI)."""
    ws = GetSatHumRatio(tl, p)
    if tl >= 0.0:
        return ((2501.0 - 2.326 * tl) * ws - 1.006 * (t - tl)) / (
            2501.0 + 1.86 * t - 4.186 * tl
        )
    return ((2830.0 - 0.24 * tl) * ws - 1.006 * (t - tl)) / (
        2830.0 + 1.86 * t - 2.1 * tl
    )


def test_raises_when_wet_bulb_above_dry_bulb():
    with pytest.raises(ValueError):
        GetHumRatioFromTWetBulb(10.0, 12.0, 101325.0)


@pytest.mark.parametrize("t, p", [(5.0, 101325.0), (20.0, 101325.0), (35.0, 90000.0)])
def test_saturated_above_freezing_returns_saturation_humidity_ratio(t, p):
    expected = GetSatHumRatio(t, p)
    actual = GetHumRatioFromTWetBulb(t, t, p)
    assert actual == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("t, p", [(-5.0, 101325.0), (-15.0, 101325.0), (-8.0, 90000.0)])
def test_saturated_below_freezing_returns_saturation_humidity_ratio(t, p):
    expected = GetSatHumRatio(t, p)
    actual = GetHumRatioFromTWetBulb(t, t, p)
    assert actual == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("t, tl, p", ABOVE_FREEZING_CASES)
def test_matches_ashrae_eqn35_above_freezing(t, tl, p):
    expected = _ashrae_eqn35_si(t, tl, p)
    actual = GetHumRatioFromTWetBulb(t, tl, p)
    assert actual == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("t, tl, p", BELOW_FREEZING_CASES)
def test_matches_ashrae_eqn35_below_freezing(t, tl, p):
    expected = _ashrae_eqn35_si(t, tl, p)
    actual = GetHumRatioFromTWetBulb(t, tl, p)
    assert actual == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("t, p", [(25.0, 101325.0), (10.0, 90000.0)])
def test_humidity_ratio_increases_with_wet_bulb(t, p):
    low = GetHumRatioFromTWetBulb(t, 5.0, p)
    high = GetHumRatioFromTWetBulb(t, 5.0 + 2.0, p)
    assert high > low


@pytest.mark.parametrize("t, tl", [(25.0, 18.0), (10.0, 5.0)])
def test_humidity_ratio_decreases_with_pressure(t, tl):
    low_p = GetHumRatioFromTWetBulb(t, tl, 85000.0)
    high_p = GetHumRatioFromTWetBulb(t, tl, 101325.0)
    assert low_p > high_p


def test_humidity_ratio_nonnegative_over_grid():
    results = []
    for t in np.linspace(-20.0, 40.0, 13):
        for depression in np.linspace(0.0, 15.0, 6):
            tl = t - depression
            if tl > t:
                continue
            results.append(GetHumRatioFromTWetBulb(float(t), float(tl), 101325.0))
    assert np.all(np.asarray(results) >= 0.0)
