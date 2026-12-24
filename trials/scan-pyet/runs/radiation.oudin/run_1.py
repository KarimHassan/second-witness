import numpy as np
import pandas as pd
import pytest

from pyet.radiation import oudin

# FAO-56 example 8: 3 September (day 246), latitude 20 deg S, Ra = 32.2 MJ m-2 d-1
LAT_20S = np.deg2rad(-20.0)
RA_20S = 32.2
DATE_20S = "2021-09-03"

# The documentation does not fix lambda. 2.45 MJ kg-1 is used for expected values.
# Tolerances also admit the FAO-56 form 2.501 - 0.002361 * T.


def series(values, start=DATE_20S):
    return pd.Series(
        values,
        index=pd.date_range(start, periods=len(values), freq="D"),
        dtype=float,
    )


def value(tmean, lat=LAT_20S, date=DATE_20S, **kwargs):
    return float(oudin(series([tmean], date), lat, **kwargs).iloc[0])


def test_fao56_example_day_default_coefficients():
    # 32.2 * (20 + 5) / (2.45 * 100) = 805 / 245 = 3.2857 mm d-1
    assert value(20.0) == pytest.approx(3.2857, rel=0.01)


def test_equator_near_march_equinox():
    # J = 80, dr = 1 + 0.033*cos(2*pi*80/365) = 1.00635
    # decl = 0.409*sin(2*pi*80/365 - 1.39) = -0.0053, ws = pi/2
    # Ra = (1440/pi)*0.0820*1.00635*cos(-0.0053) = 37.825
    # PET = 37.825 * (25 + 5) / (2.45 * 100) = 4.632 mm d-1
    result = value(25.0, lat=0.0, date="2021-03-21")
    assert result == pytest.approx(4.632, rel=0.01)


def test_temperature_between_minus_five_and_zero_is_positive():
    # 32.2 * (-2 + 5) / (2.45 * 100) = 96.6 / 245 = 0.3943 mm d-1
    assert value(-2.0) == pytest.approx(0.3943, rel=0.04)


def test_below_threshold_is_zero():
    # -10 + 5 = -5 < 0, so PET = 0
    assert value(-10.0) == pytest.approx(0.0, abs=1e-12)


def test_clip_zero_false_keeps_negative_value():
    # 32.2 * (-10 + 5) / (2.45 * 100) = -161 / 245 = -0.6571 mm d-1
    assert value(-10.0, clip_zero=False) == pytest.approx(-0.6571, rel=0.04)


def test_clip_zero_does_not_change_positive_values():
    # T + 5 = 25 > 0, so clipping has nothing to replace
    assert value(20.0, clip_zero=True) == pytest.approx(
        value(20.0, clip_zero=False), rel=1e-12
    )


def test_k1_is_in_the_denominator():
    # PET(k1=200) / PET(k1=100) = 100 / 200 = 0.5
    assert value(20.0, k1=200) == pytest.approx(0.5 * value(20.0), rel=1e-10)


def test_k2_is_added_to_temperature():
    # PET(k2=8) / PET(k2=5) = (20 + 8) / (20 + 5) = 1.12
    assert value(20.0, k2=8) == pytest.approx(1.12 * value(20.0), rel=1e-10)


def test_custom_coefficients_absolute_value():
    # 32.2 * (15 + 8) / (2.45 * 115) = 740.6 / 281.75 = 2.6286 mm d-1
    assert value(15.0, k1=115, k2=8) == pytest.approx(2.6286, rel=0.01)


def test_series_keeps_index_and_handles_each_day():
    tmean = series([-10.0, 20.0, 25.0])
    result = oudin(tmean, LAT_20S)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # day 1: T + 5 < 0, so 0
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)
    # day 2: Ra is within 1 % of 32.2 one day later; 32.2*25/245 = 3.2857
    assert result.iloc[1] == pytest.approx(3.2857, rel=0.02)
    # day 3: two days later Ra is within 2 % of 32.2; 32.2*30/245 = 3.9429
    assert result.iloc[2] == pytest.approx(3.9429, rel=0.03)


def test_northern_summer_exceeds_winter():
    # At 50 deg N, Ra is far larger in June than in December at equal T
    lat = np.deg2rad(50.0)
    june = value(10.0, lat=lat, date="2021-06-21")
    december = value(10.0, lat=lat, date="2021-12-21")
    assert june > 3 * december > 0


# LOOKS WRONG: Notes say "else: PET = 0" unconditionally, but I would expect this only when clip_zero=True, because clip_zero=False implies negative values are returned.
# LOOKS WRONG: Notes hard-code 5 and 100 in the equation and condition, but I would expect k2 and k1 (PET = Ra*(T+k2)/(lambda*k1) if T+k2 > 0), because both are adjustable parameters.
# LOOKS WRONG: The clip_zero parameter is described again under Returns, but I would expect only the return value there, because clip_zero is an input.

# NOT SETTLED: The value of lambda is not stated; should it be a constant 2.45 MJ kg-1 or vary with tmean?
