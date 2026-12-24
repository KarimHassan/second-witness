import numpy as np
import pandas as pd
import pytest

from pyet.radiation import oudin

# Extraterrestrial radiation Ra follows FAO-56 (eqs. 21-25):
#   Ra = 24*60/pi * 0.0820 * dr * (ws*sin(phi)*sin(d) + cos(phi)*cos(d)*sin(ws))
#   dr = 1 + 0.033*cos(2*pi*J/365), d = 0.409*sin(2*pi*J/365 - 1.39)
#   ws = arccos(-tan(phi)*tan(d))
#
# Case A: FAO-56 example 8, 20 deg S, 3 September (J=246)
#   dr=0.98483, d=0.11964, ws=1.52703
#   Ra = 37.58603*0.98483*0.86975 = 32.19 MJ m-2 d-1 (FAO-56 prints 32.2)
RA_A = 32.19
LAT_A = np.deg2rad(-20.0)
DATE_A = "2001-09-03"

# Case B: 45 deg N, 15 July (J=196)
#   dr=0.96789, d=0.37459, ws=1.97485
#   Ra = 37.58603*0.96789*1.11602 = 40.60 MJ m-2 d-1
RA_B = 40.60
LAT_B = np.deg2rad(45.0)
DATE_B = "2001-07-15"

# The latent heat is not specified. Expected values use 2.45 MJ kg-1.
# Tolerances away from 21.6 degC also admit 2.501 - 0.002361*T.


def series(values, start=DATE_B):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_fao56_radiation_case():
    result = oudin(series([21.6], DATE_A), LAT_A)
    # 32.19/2.45 * (21.6+5)/100 = 13.1388*0.266 = 3.4949
    assert result.iloc[0] == pytest.approx(3.4949, rel=0.005)


def test_northern_summer_warm_day():
    result = oudin(series([21.6]), LAT_B)
    # 40.60/2.45 * 26.6/100 = 16.5714*0.266 = 4.4080
    assert result.iloc[0] == pytest.approx(4.4080, rel=0.005)


def test_northern_summer_mild_day():
    result = oudin(series([10.0]), LAT_B)
    # 16.5714 * (10+5)/100 = 2.4857
    assert result.iloc[0] == pytest.approx(2.4857, rel=0.015)


def test_subzero_temperature_above_threshold_is_positive():
    result = oudin(series([-2.0]), LAT_B)
    # 16.5714 * (-2+5)/100 = 0.4971
    assert result.iloc[0] == pytest.approx(0.4971, rel=0.025)


@pytest.mark.parametrize("tmean", [-5.5, -10.0, -30.0])
def test_below_threshold_is_zero(tmean):
    result = oudin(series([tmean]), LAT_B)
    # tmean+5 < 0, so PET = 0
    assert result.iloc[0] == 0.0


def test_clip_zero_false_keeps_negative_value():
    result = oudin(series([-10.0]), LAT_B, clip_zero=False)
    # 16.5714 * (-10+5)/100 = -0.8286
    assert result.iloc[0] == pytest.approx(-0.8286, rel=0.035)


def test_k1_is_the_divisor():
    tmean = series([10.0])
    default = oudin(tmean, LAT_B)
    halved = oudin(tmean, LAT_B, k1=50)
    # (Ra/lambda)*(T+5)/50 divided by (Ra/lambda)*(T+5)/100 = 2
    assert halved.iloc[0] == pytest.approx(2.0 * default.iloc[0], rel=1e-10)


def test_k2_is_added_to_temperature():
    tmean = series([10.0])
    default = oudin(tmean, LAT_B)
    shifted = oudin(tmean, LAT_B, k2=10)
    # (10+10)/(10+5) = 4/3
    assert shifted.iloc[0] == pytest.approx(default.iloc[0] * 4 / 3, rel=1e-10)


def test_custom_k2_moves_zero_threshold_down():
    result = oudin(series([-7.0]), LAT_B, k2=10)
    # 16.5714 * (-7+10)/100 = 0.4971
    assert result.iloc[0] == pytest.approx(0.4971, rel=0.035)


def test_custom_k2_moves_zero_threshold_up():
    result = oudin(series([-3.0]), LAT_B, k2=2)
    # -3+2 = -1 < 0, so clipped to 0
    assert result.iloc[0] == 0.0


def test_series_preserves_index_and_handles_each_day():
    tmean = series([21.6, -10.0, 21.6])
    result = oudin(tmean, LAT_B)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # day 1: 4.4080 (J=196); day 2: below threshold, 0
    assert result.iloc[0] == pytest.approx(4.4080, rel=0.005)
    assert result.iloc[1] == 0.0
    # day 3 (J=198): dr=0.96810, d=0.36995, ws=1.96866
    # Ra = 37.58603*0.96810*1.10823 = 40.33; 40.33/2.45*0.266 = 4.3783
    assert result.iloc[2] == pytest.approx(4.3783, rel=0.005)


# LOOKS WRONG: the equation hardcodes 5 and 100 and the condition "T_mean+5>0", but the signature has k1 and k2; I would expect (T_mean+k2)/k1 and T_mean+k2>0.
# LOOKS WRONG: the equation says PET = 0 below the threshold, but clip_zero=False implies negative values are returned; the equation should say zeroing depends on clip_zero.
# LOOKS WRONG: the clip_zero entry is repeated under "Returns"; I would expect it only under "Parameters", since it is not a return value.
# NOT SETTLED: the value of lambda is not given; should it be a constant 2.45 MJ kg-1 or depend on temperature (e.g. 2.501 - 0.002361*tmean)?
