import numpy as np
import pandas as pd
import pytest

from pyet.radiation import makkink

# Definitions used (FAO-56):
#   es(T) = 0.6108 * exp(17.27*T / (T + 237.3))        [kPa]
#   Delta = 4098 * es / (T + 237.3)**2                 [kPa/degC]
#   gamma = 0.000665 * P                               [kPa/degC]
#   P(z)  = 101.3 * ((293 - 0.0065*z) / 293)**5.26     [kPa]
#   PET   = k * Delta * Rs / (lambda * (Delta + gamma))
# lambda may be 2.45 or 2.501 - 0.002361*T (MJ/kg). Expected values lie between
# the two results, and the tolerances are wide enough to accept either.


def series(values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_makkink_reference_value_at_20_degrees():
    # es = 2.338282; Delta = 0.144740; gamma = 0.000665*101.3 = 0.067365
    # Delta/(Delta+gamma) = 0.682398; 0.65*0.682398*20 = 8.871174
    # /2.45 = 3.62089; /2.45378 = 3.61531
    result = makkink(series([20.0]), series([20.0]), pressure=series([101.3]))
    assert result.iloc[0] == pytest.approx(3.618, rel=2e-3)


def test_makkink_daily_series_values():
    # T=15, Rs=12: Delta = 0.109787; ratio = 0.619733; 0.65*ratio*12 = 4.83392
    #   /2.45 = 1.97303; /2.46559 = 1.96056
    # T=25, Rs=22: Delta = 0.188682; ratio = 0.736904; 0.65*ratio*22 = 10.53773
    #   /2.45 = 4.30111; /2.44198 = 4.31524
    result = makkink(
        series([15.0, 25.0]), series([12.0, 22.0]), pressure=series([101.3, 101.3])
    )
    np.testing.assert_allclose(result.to_numpy(), [1.9668, 4.308], rtol=4e-3)


def test_makkink_uses_supplied_pressure():
    # gamma = 0.000665*80 = 0.0532; ratio = 0.144740/0.197940 = 0.731232
    # 0.65*0.731232*20 = 9.50602; /2.45 = 3.88001; /2.45378 = 3.87403
    result = makkink(series([20.0]), series([20.0]), pressure=series([80.0]))
    assert result.iloc[0] == pytest.approx(3.877, rel=2e-3)


def test_makkink_pressure_from_elevation():
    # P = 101.3*(286.5/293)**5.26 = 90.025; gamma = 0.059867
    # ratio = 0.144740/0.204607 = 0.707405; 0.65*ratio*20 = 9.19627
    # /2.45 = 3.75358; /2.45378 = 3.74780
    result = makkink(series([20.0]), series([20.0]), elevation=1000.0)
    assert result.iloc[0] == pytest.approx(3.751, rel=2e-3)


def test_makkink_custom_k_is_used():
    # k=0.61: 3.618 * 0.61/0.65 = 3.395
    result = makkink(
        series([20.0]), series([20.0]), pressure=series([101.3]), k=0.61
    )
    assert result.iloc[0] == pytest.approx(3.395, rel=2e-3)


def test_makkink_proportional_to_radiation():
    # The equation has no intercept, so PET(Rs=20) = 2 * PET(Rs=10)
    result = makkink(
        series([20.0, 20.0]), series([10.0, 20.0]), pressure=series([101.3, 101.3])
    )
    assert result.iloc[1] == pytest.approx(2 * result.iloc[0], rel=1e-10)


def test_makkink_zero_radiation_gives_zero():
    # k*Delta*0 / (lambda*(Delta+gamma)) = 0
    result = makkink(series([20.0]), series([0.0]), pressure=series([101.3]))
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_makkink_clips_negative_values_by_default():
    # Rs=-5 gives -3.618/4 = -0.9045, which is clipped to 0
    result = makkink(series([20.0]), series([-5.0]), pressure=series([101.3]))
    assert result.iloc[0] == 0.0


def test_makkink_keeps_negative_values_without_clipping():
    # 3.618 * (-5/20) = -0.9045
    result = makkink(
        series([20.0]), series([-5.0]), pressure=series([101.3]), clip_zero=False
    )
    assert result.iloc[0] == pytest.approx(-0.9045, rel=2e-3)


def test_makkink_returns_series_with_input_index():
    tmean = series([15.0, 20.0, 25.0])
    result = makkink(tmean, series([12.0, 20.0, 22.0]), elevation=100.0)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


# LOOKS WRONG: the method is cited to Makkink (1957) with 0.65 and no intercept, I would expect 0.61*Delta/(Delta+gamma)*Rs/lambda - 0.12 for that source, because the 0.65 form is the later KNMI/de Bruin variant.
# LOOKS WRONG: the equation hard-codes 0.65, I would expect k in its place, because k is a documented calibration coefficient with 0.65 only as its default.

# NOT SETTLED: lambda is not defined; should it be the constant 2.45 MJ/kg or depend on temperature (2.501 - 0.002361*T)?
# NOT SETTLED: pressure and elevation are both optional with no stated rule; which takes precedence if both are given, and what is assumed if neither is?
