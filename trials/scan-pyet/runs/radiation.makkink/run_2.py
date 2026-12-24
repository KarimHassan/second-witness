import numpy as np
import pandas as pd
import pytest

from pyet.radiation import makkink

# Definitions (FAO-56, Allen et al. 1998):
#   es(T) = 0.6108 * exp(17.27 T / (T + 237.3))                 [kPa]
#   Delta = 4098 * es(T) / (T + 237.3)^2                        [kPa/degC]
#   gamma = 0.000665 * P                                        [kPa/degC]
#   P     = 101.3 * ((293 - 0.0065 z) / 293)^5.26               [kPa]
#   lambda = 2.45                                               [MJ/kg]
#   PET   = k * Delta / (Delta + gamma) * Rs / lambda           [mm/d]
# REL allows for a temperature-dependent lambda near 18-22 degC.
REL = 5e-3


def series(values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_reference_value_with_pressure():
    result = makkink(series([20.0]), series([20.0]), pressure=series([101.3]))
    # es=2.338283; Delta=0.144740; gamma=0.000665*101.3=0.067365
    # Delta/(Delta+gamma)=0.682399; Rs/lambda=20/2.45=8.163265
    # PET=0.65*0.682399*8.163265=3.620893
    assert result.iloc[0] == pytest.approx(3.620893, rel=REL)


def test_reference_value_with_elevation():
    result = makkink(series([20.0]), series([20.0]), elevation=1000.0)
    # P=101.3*(286.5/293)^5.26=90.0247; gamma=0.059866
    # Delta/(Delta+gamma)=0.144740/0.204606=0.707408
    # PET=0.65*0.707408*8.163265=3.753593
    assert result.iloc[0] == pytest.approx(3.753593, rel=REL)


def test_sea_level_elevation_matches_standard_pressure():
    result = makkink(series([20.0]), series([20.0]), elevation=0.0)
    # z=0 gives P=101.3, so PET=3.620893 as for the pressure case
    assert result.iloc[0] == pytest.approx(3.620893, rel=REL)


def test_series_is_computed_elementwise_and_keeps_index():
    tmean = series([18.0, 20.0, 22.0])
    rs = series([10.0, 20.0, 25.0])
    result = makkink(tmean, rs, pressure=series([101.3, 101.3, 101.3]))
    expected = np.array(
        [
            1.746465,  # 0.65*(0.129771/0.197136)*10/2.45
            3.620893,  # 0.65*(0.144740/0.212105)*20/2.45
            4.677347,  # 0.65*(0.161145/0.228510)*25/2.45
        ]
    )
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=REL)


def test_custom_coefficient():
    result = makkink(
        series([20.0]), series([20.0]), pressure=series([101.3]), k=0.61
    )
    # 3.620893*0.61/0.65=3.398069
    assert result.iloc[0] == pytest.approx(3.398069, rel=REL)


def test_result_is_proportional_to_radiation():
    tmean = series([20.0, 20.0])
    result = makkink(tmean, series([10.0, 30.0]), pressure=series([101.3, 101.3]))
    # Equation has no offset, so PET(30)/PET(10)=30/10=3
    assert result.iloc[1] == pytest.approx(3.0 * result.iloc[0], rel=1e-10)


def test_clip_zero_default_replaces_negative_values():
    result = makkink(series([20.0]), series([-5.0]), pressure=series([101.3]))
    # Unclipped value is -5/20*3.620893=-0.905223, so clipped value is 0
    assert result.iloc[0] == 0.0


def test_clip_zero_false_keeps_negative_values():
    result = makkink(
        series([20.0]),
        series([-5.0]),
        pressure=series([101.3]),
        clip_zero=False,
    )
    # -5/20*3.620893=-0.905223
    assert result.iloc[0] == pytest.approx(-0.905223, rel=REL)


# LOOKS WRONG: the method is attributed to Makkink (1957) with k=0.65 and no offset, but I would expect 0.61*Delta/(Delta+gamma)*Rs/lambda - 0.12 for that source, because the 0.65 form is a later (KNMI/de Bruin) adaptation that should be cited as such.
# LOOKS WRONG: the Notes equation hard-codes 0.65, but I would expect k in its place, because the signature makes the coefficient adjustable with 0.65 only as the default.

# NOT SETTLED: lambda and gamma are not defined; should lambda be fixed at 2.45 MJ/kg or vary with tmean, and which formula gives gamma?
# NOT SETTLED: pressure and elevation are both optional; which takes precedence if both are given, and what should happen if neither is?
