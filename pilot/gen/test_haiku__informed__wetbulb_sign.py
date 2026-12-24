# generated: haiku / informed / wetbulb-sign
import sys

import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

# Module that defines GetHumRatioFromTWetBulb. Its GetSatHumRatio global is
# replaced with a stub in tests that need a fixed saturation humidity ratio.
_MODULE = sys.modules[psychrolib.GetHumRatioFromTWetBulb.__module__]


def _stub_sat_hum_ratio(monkeypatch, ws):
    monkeypatch.setattr(_MODULE, "GetSatHumRatio", lambda t, p: ws)


def test_si_above_freezing_matches_eqn35(monkeypatch):
    # ASHRAE Handbook - Fundamentals (2017) ch. 1 eqn 35, SI, t_wb >= 0 C:
    #   W = [(2501 - 2.326*ts)*Ws - 1.006*(t - ts)] / (2501 + 1.86*t - 4.186*ts)
    # Inputs: t = 25 C, ts = 20 C, Ws = 0.01 (stubbed).
    # numerator   = (2501 - 2.326*20)*0.01 - 1.006*(25 - 20)
    #             = (2501 - 46.52)*0.01 - 5.03
    #             = 24.5448 - 5.03 = 19.5148
    # denominator = 2501 + 1.86*25 - 4.186*20
    #             = 2501 + 46.5 - 83.72 = 2463.78
    # W = 19.5148 / 2463.78 = 0.0079206748
    _stub_sat_hum_ratio(monkeypatch, 0.01)
    result = psychrolib.GetHumRatioFromTWetBulb(25.0, 20.0, 101325.0)
    np.testing.assert_allclose(result, 0.0079206748, rtol=1e-7)


def test_si_below_freezing_matches_eqn36(monkeypatch):
    # ASHRAE Handbook - Fundamentals (2017) ch. 1 eqn 36, SI, t_wb < 0 C:
    #   W = [(2830 - 0.24*ts)*Ws - 1.006*(t - ts)] / (2830 + 1.86*t - 2.1*ts)
    # Inputs: t = -5 C, ts = -10 C, Ws = 0.002 (stubbed).
    # numerator   = (2830 - 0.24*(-10))*0.002 - 1.006*(-5 - (-10))
    #             = 2832.4*0.002 - 1.006*5
    #             = 5.6648 - 5.03 = 0.6348
    # denominator = 2830 + 1.86*(-5) - 2.1*(-10)
    #             = 2830 - 9.3 + 21 = 2841.7
    # W = 0.6348 / 2841.7 = 0.0002233874
    _stub_sat_hum_ratio(monkeypatch, 0.002)
    result = psychrolib.GetHumRatioFromTWetBulb(-5.0, -10.0, 101325.0)
    np.testing.assert_allclose(result, 0.0002233874, rtol=1e-6)


def test_si_at_freezing_point_uses_above_freezing_branch(monkeypatch):
    # t = 5 C, ts = 0 C (boundary, t_wb >= 0 selects the eqn 35 branch), Ws = 0.004.
    # numerator   = (2501 - 0)*0.004 - 1.006*5 = 10.004 - 5.03 = 4.974
    # denominator = 2501 + 1.86*5 - 4.186*0 = 2501 + 9.3 = 2510.3
    # W = 4.974 / 2510.3 = 0.0019814365
    _stub_sat_hum_ratio(monkeypatch, 0.004)
    result = psychrolib.GetHumRatioFromTWetBulb(5.0, 0.0, 101325.0)
    np.testing.assert_allclose(result, 0.0019814365, rtol=1e-6)


@pytest.mark.parametrize(
    "t, ws",
    [
        # Above freezing: numerator = (2501 - 2.326t)*Ws, denominator = 2501 + 1.86t - 4.186t
        #                 = 2501 - 2.326t, so W = Ws.
        (20.0, 0.0147),
        (35.0, 0.0356),
        (0.0, 0.0038),
        # Below freezing: numerator = (2830 - 0.24t)*Ws, denominator = 2830 + 1.86t - 2.1t
        #                 = 2830 - 0.24t, so W = Ws.
        (-5.0, 0.0028),
        (-20.0, 0.0008),
    ],
)
def test_saturated_air_returns_sat_hum_ratio(monkeypatch, t, ws):
    # When t_dry == t_wet the air is saturated, so W must equal Ws exactly.
    _stub_sat_hum_ratio(monkeypatch, ws)
    result = psychrolib.GetHumRatioFromTWetBulb(t, t, 101325.0)
    np.testing.assert_allclose(result, ws, rtol=1e-12)


def test_saturated_air_matches_library_sat_hum_ratio():
    # Same identity as above, using the library's own GetSatHumRatio (no stub).
    # With t_dry == t_wet = t: numerator = (2501 - 2.326t)*Ws and
    # denominator = 2501 - 2.326t, so W = Ws = GetSatHumRatio(t, P).
    p = 101325.0
    for t in (10.0, 25.0):
        ws = psychrolib.GetSatHumRatio(t, p)
        result = psychrolib.GetHumRatioFromTWetBulb(t, t, p)
        np.testing.assert_allclose(result, ws, rtol=1e-12)


def test_wet_bulb_above_dry_bulb_raises_value_error():
    # Documented validity check: t_wet > t_dry must raise ValueError.
    with pytest.raises(ValueError):
        psychrolib.GetHumRatioFromTWetBulb(10.0, 12.0, 101325.0)


def test_result_clamped_to_min_hum_ratio(monkeypatch):
    # With t_dry == t_wet = 20 C and a negative stubbed Ws = -0.001, the raw formula
    # returns -0.001 (numerator and denominator both reduce to Ws*(2501 - 2.326*20)
    # and (2501 - 2.326*20)). The validity check max(W, MIN_HUM_RATIO) must return
    # MIN_HUM_RATIO instead.
    _stub_sat_hum_ratio(monkeypatch, -0.001)
    result = psychrolib.GetHumRatioFromTWetBulb(20.0, 20.0, 101325.0)
    assert result == _MODULE.MIN_HUM_RATIO
