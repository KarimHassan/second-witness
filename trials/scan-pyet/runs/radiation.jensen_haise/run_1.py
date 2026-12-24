import numpy as np
import pandas as pd
import pytest

from pyet.radiation import jensen_haise

# At 21.6 degC, 2.501 - 0.002361 * 21.6 = 2.4500 MJ/kg, so the constant and
# temperature-dependent definitions of lambda agree.
T_REF = 21.6
LAMBDA_REF = 2.45


def series(values, start="2015-07-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def extraterrestrial_radiation(index, lat):
    # FAO-56 equations 21 and 23-25, result in MJ m-2 d-1
    j = np.asarray(index.dayofyear, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    dec = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(-np.tan(lat) * np.tan(dec))
    return (
        24
        * 60
        / np.pi
        * 0.0820
        * dr
        * (ws * np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.sin(ws))
    )


def test_method0_default_coefficients():
    result = jensen_haise(series([T_REF]), rs=series([20.0]))
    # 0.025 * (21.6 + 3) * 20 / 2.45 = 12.3 / 2.45 = 5.020408
    assert result.iloc[0] == pytest.approx(5.020408, rel=1e-4)


def test_method0_custom_cr_and_tx():
    result = jensen_haise(series([T_REF]), rs=series([20.0]), cr=0.03, tx=0)
    # 0.03 * (21.6 - 0) * 20 / 2.45 = 12.96 / 2.45 = 5.289796
    assert result.iloc[0] == pytest.approx(5.289796, rel=1e-4)


def test_method0_scales_with_radiation_and_keeps_index():
    tmean = series([T_REF, T_REF, T_REF])
    result = jensen_haise(tmean, rs=series([0.0, 10.0, 25.0]))
    # 0.025 * 24.6 = 0.615
    # 0.615 * 0 / 2.45 = 0
    # 0.615 * 10 / 2.45 = 2.510204
    # 0.615 * 25 / 2.45 = 6.275510
    np.testing.assert_allclose(result.values, [0.0, 2.510204, 6.275510], rtol=1e-4)
    assert result.index.equals(tmean.index)


@pytest.mark.parametrize(
    "tmean, rs, low, high",
    [
        # 0.025 * 13 * 15 = 4.875; /2.47739 = 1.96780; /2.45 = 1.98980
        (10.0, 15.0, 1.96779, 1.98981),
        # 0.025 * 33 * 22 = 18.15; /2.45 = 7.40816; /2.43017 = 7.46861
        (30.0, 22.0, 7.40815, 7.46863),
    ],
)
def test_method0_other_temperatures(tmean, rs, low, high):
    result = jensen_haise(series([tmean]), rs=series([rs]))
    assert low <= result.iloc[0] <= high


def test_method0_clips_negative_values_by_default():
    result = jensen_haise(series([-10.0]), rs=series([10.0]))
    # 0.025 * (-10 + 3) * 10 < 0, clipped to 0
    assert result.iloc[0] == 0


def test_method0_without_clipping_keeps_negative_values():
    result = jensen_haise(series([-10.0]), rs=series([10.0]), clip_zero=False)
    # 0.025 * (-7) * 10 = -1.75; /2.45 = -0.714286; /2.52461 = -0.693177
    assert -0.71429 <= result.iloc[0] <= -0.69317


def test_method1_fao56_example_radiation():
    lat = np.deg2rad(-20.0)
    tmean = series([T_REF], start="2015-09-03")
    result = jensen_haise(tmean, lat=lat, method=1)
    # FAO-56 example 8: Ra = 32.2 MJ m-2 d-1 on 3 September at 20 deg S
    # 32.2 * (21.6 + 5) / (68 * 2.45) = 856.52 / 166.6 = 5.1412
    assert result.iloc[0] == pytest.approx(5.1412, rel=5e-3)


@pytest.mark.parametrize("start", ["2015-01-15", "2015-04-15", "2015-07-15"])
def test_method1_across_seasons(start):
    lat = np.deg2rad(50.0)
    tmean = series([T_REF, T_REF, T_REF], start=start)
    result = jensen_haise(tmean, lat=lat, method=1)
    # Ra * (21.6 + 5) / (68 * 2.45) = Ra * 26.6 / 166.6
    expected = (
        extraterrestrial_radiation(tmean.index, lat) * (T_REF + 5) / (68 * LAMBDA_REF)
    )
    np.testing.assert_allclose(result.values, expected, rtol=2e-3)
    assert result.index.equals(tmean.index)


def test_method1_clips_negative_values():
    result = jensen_haise(series([-10.0]), lat=0.8, method=1)
    # Ra * (-10 + 5) < 0, clipped to 0
    assert result.iloc[0] == 0


def test_method1_without_clipping_keeps_negative_values():
    tmean = series([-10.0])
    result = jensen_haise(tmean, lat=0.8, method=1, clip_zero=False)
    ra = extraterrestrial_radiation(tmean.index, 0.8)[0]
    # Ra * (-5) / (68 * lambda), with lambda between 2.45 and 2.52461
    low = ra * -5 / (68 * 2.45)
    high = ra * -5 / (68 * 2.52461)
    assert low * 1.002 <= result.iloc[0] <= high * 0.998


# LOOKS WRONG: method 1 is Ra*(T+5)/(68*lambda) attributed to Oudin (2005), I would expect Ra*(T+5)/(100*lambda), because Oudin proposed 100 and the divisor 68 belongs to the McGuinness-Bordne formula.
# LOOKS WRONG: the example is jensen_haise(tmean, lat), I would expect jensen_haise(tmean, rs) or jensen_haise(tmean, lat=lat, method=1), because the second positional argument is rs.
# LOOKS WRONG: cr is given as dimensionless [-], I would expect [°C-1], because cr*(Tmean-Tx) must be dimensionless for Rs/lambda to give mm d-1.

# NOT SETTLED: lambda is not defined in the documentation, so should it be the constant 2.45 MJ kg-1 or a temperature-dependent value such as 2.501 - 0.002361*tmean?
