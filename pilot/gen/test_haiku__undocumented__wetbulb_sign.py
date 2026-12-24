# generated: haiku / undocumented / wetbulb-sign
import numpy as np
import pytest
import psychrolib
from psychrolib import GetHumRatioFromTWetBulb

psychrolib.SetUnitSystem(psychrolib.SI)

P_STD = 101325.0
P_LOW = 80000.0
P_HIGH = 106000.0


def _reference_hum_ratio_si(tdb, twb, p):
    # ASHRAE Fundamentals (2009), Eq. 35 (above freezing) and its sub-freezing
    # variant. Note the sign of the 4.186*twb term in the denominator.
    wsstar = psychrolib.GetSatHumRatio(twb, p)
    if twb >= 0.0:
        num = (2501.0 - 2.326 * twb) * wsstar - 1.006 * (tdb - twb)
        den = 2501.0 + 1.86 * tdb - 4.186 * twb
    else:
        num = (2830.0 - 0.24 * twb) * wsstar - 1.006 * (tdb - twb)
        den = 2830.0 + 1.86 * tdb - 2.1 * twb
    return num / den


# ---------------------------------------------------------------------------
# Saturation identity: when dry bulb equals wet bulb, air is saturated.
# NOTE: the implementation under test has "+ 4.186 * TWetBulb" in the
# above-freezing denominator where the reference has "- 4.186 * TWetBulb".
# This test is expected to fail on that defect.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("t", [0.0, 5.0, 10.0, 25.0, 40.0])
@pytest.mark.parametrize("p", [P_LOW, P_STD, P_HIGH])
def test_equal_bulb_above_freezing_returns_saturation_humidity_ratio(t, p):
    expected = psychrolib.GetSatHumRatio(t, p)
    actual = GetHumRatioFromTWetBulb(t, t, p)
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


@pytest.mark.parametrize("t", [-1.0, -5.0, -10.0, -25.0])
@pytest.mark.parametrize("p", [P_LOW, P_STD, P_HIGH])
def test_equal_bulb_below_freezing_returns_saturation_humidity_ratio(t, p):
    expected = psychrolib.GetSatHumRatio(t, p)
    actual = GetHumRatioFromTWetBulb(t, t, p)
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# Agreement with the reference ASHRAE equation over a grid of states.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tdb, twb",
    [
        (25.0, 18.0),
        (30.0, 20.0),
        (35.0, 15.0),
        (20.0, 10.0),
        (10.0, 2.0),
        (40.0, 30.0),
        (5.0, 0.0),
        (0.0, -5.0),
        (-5.0, -10.0),
        (-10.0, -20.0),
        (-2.0, -15.0),
    ],
)
@pytest.mark.parametrize("p", [P_LOW, P_STD, P_HIGH])
def test_matches_ashrae_reference_equation(tdb, twb, p):
    expected = _reference_hum_ratio_si(tdb, twb, p)
    actual = GetHumRatioFromTWetBulb(tdb, twb, p)
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# Physical behaviour.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tdb, twb", [(25.0, 18.0), (30.0, 10.0), (0.0, -5.0)])
def test_depressed_wet_bulb_gives_humidity_ratio_below_saturation_at_wet_bulb(tdb, twb):
    actual = GetHumRatioFromTWetBulb(tdb, twb, P_STD)
    wsstar = psychrolib.GetSatHumRatio(twb, P_STD)
    assert actual < wsstar


def test_humidity_ratio_increases_with_wet_bulb_at_fixed_dry_bulb():
    tdb = 30.0
    twbs = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    values = np.array([GetHumRatioFromTWetBulb(tdb, twb, P_STD) for twb in twbs])
    assert np.all(np.diff(values) > 0.0)


def test_humidity_ratio_decreases_with_dry_bulb_at_fixed_wet_bulb():
    twb = 10.0
    tdbs = [10.0, 15.0, 20.0, 30.0, 40.0]
    values = np.array([GetHumRatioFromTWetBulb(tdb, twb, P_STD) for tdb in tdbs])
    assert np.all(np.diff(values) < 0.0)


def test_humidity_ratio_decreases_with_pressure_increase():
    low_p = GetHumRatioFromTWetBulb(25.0, 18.0, P_LOW)
    std_p = GetHumRatioFromTWetBulb(25.0, 18.0, P_STD)
    high_p = GetHumRatioFromTWetBulb(25.0, 18.0, P_HIGH)
    assert low_p > std_p > high_p


# ---------------------------------------------------------------------------
# Error handling.
# ---------------------------------------------------------------------------
def test_raises_value_error_when_wet_bulb_exceeds_dry_bulb():
    with pytest.raises(ValueError):
        GetHumRatioFromTWetBulb(20.0, 25.0, P_STD)


# ---------------------------------------------------------------------------
# Output sanity across a grid of valid states.
# ---------------------------------------------------------------------------
def test_outputs_are_finite_and_nonnegative_over_valid_grid():
    for tdb in np.linspace(-30.0, 50.0, 17):
        for twb in np.linspace(-30.0, 50.0, 17):
            if twb > tdb:
                continue
            for p in (P_LOW, P_STD, P_HIGH):
                w = GetHumRatioFromTWetBulb(float(tdb), float(twb), p)
                assert np.isfinite(w)
                assert w >= 0.0
