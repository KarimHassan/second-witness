import numpy as np
import pandas as pd
import pytest

from pyet.radiation import jensen_haise

# The documentation does not say whether lambda is fixed (2.45 MJ/kg) or
# temperature dependent (2.501 - 0.002361 * T). At T = 21.6 degC the two agree:
# 2.501 - 0.002361 * 21.6 = 2.4500024. Exact-value tests therefore use 21.6.
T_REF = 21.6
LAM = 2.45


def series(values, start="2015-09-03"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def extraterrestrial_radiation(index, lat):
    """FAO-56 equations 21 and 23-25, in MJ m-2 d-1."""
    doy = index.dayofyear.to_numpy()
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(lat) * np.tan(dec))
    return (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.sin(ws)
    )


def test_method0_default_coefficients():
    result = jensen_haise(series([T_REF]), rs=series([20.0]))
    # 0.025 * (21.6 - (-3)) * 20 / 2.45 = 12.3 / 2.45 = 5.020408
    assert result.iloc[0] == pytest.approx(5.020408, rel=1e-5)


def test_method0_scales_with_each_days_radiation():
    result = jensen_haise(series([T_REF] * 3), rs=series([5.0, 15.0, 30.0]))
    # 0.025 * 24.6 = 0.615
    # 0.615 * 5 / 2.45 = 1.255102
    # 0.615 * 15 / 2.45 = 3.765306
    # 0.615 * 30 / 2.45 = 7.530612
    np.testing.assert_allclose(
        result.to_numpy(), [1.255102, 3.765306, 7.530612], rtol=1e-5
    )


def test_method0_custom_cr_and_tx():
    result = jensen_haise(series([T_REF]), rs=series([20.0]), cr=0.03, tx=1.6)
    # 0.03 * (21.6 - 1.6) * 20 / 2.45 = 12 / 2.45 = 4.897959
    assert result.iloc[0] == pytest.approx(4.897959, rel=1e-5)


def test_method0_other_temperature():
    result = jensen_haise(series([10.0]), rs=series([15.0]))
    # numerator: 0.025 * (10 + 3) * 15 = 4.875
    # temperature-dependent lambda: 4.875 / 2.47739 = 1.967797
    # fixed lambda: 4.875 / 2.45 = 1.989796
    assert 1.967797 * (1 - 1e-4) <= result.iloc[0] <= 1.989796 * (1 + 1e-4)


def test_method0_preserves_index():
    tmean = series([10.0, 15.0, 20.0])
    result = jensen_haise(tmean, rs=series([10.0, 12.0, 14.0]))
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


def test_method0_negative_values_clipped_by_default():
    result = jensen_haise(series([T_REF]), rs=series([20.0]), tx=30)
    # 0.025 * (21.6 - 30) * 20 / 2.45 = -1.714286, clipped to 0
    assert result.iloc[0] == 0


def test_method0_negative_values_kept_without_clipping():
    result = jensen_haise(
        series([T_REF]), rs=series([20.0]), tx=30, clip_zero=False
    )
    # 0.025 * (21.6 - 30) * 20 / 2.45 = -4.2 / 2.45 = -1.714286
    assert result.iloc[0] == pytest.approx(-1.714286, rel=1e-5)


def test_method1_fao56_example_radiation():
    result = jensen_haise(series([T_REF]), lat=np.radians(-20), method=1)
    # FAO-56 example 8: 3 September, 20 deg S, Ra = 32.2 MJ m-2 d-1
    # 32.2 * (21.6 + 5) / (68 * 2.45) = 856.52 / 166.6 = 5.141176
    assert result.iloc[0] == pytest.approx(5.141176, rel=3e-3)


def test_method1_northern_latitude_across_seasons():
    lat = np.radians(50)
    for start in ["2015-01-15", "2015-04-15", "2015-07-15", "2015-10-15"]:
        tmean = series([T_REF], start=start)
        result = jensen_haise(tmean, lat=lat, method=1)
        # Ra(date, 50 deg N) * (21.6 + 5) / (68 * 2.45)
        # = Ra * 26.6 / 166.6
        expected = extraterrestrial_radiation(tmean.index, lat) * 26.6 / (68 * LAM)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=2e-3)


def test_method1_cold_day_clipped():
    result = jensen_haise(series([-10.0]), lat=np.radians(45), method=1)
    # Ra * (-10 + 5) / (68 * lambda) < 0, clipped to 0
    assert result.iloc[0] == 0


def test_method1_cold_day_not_clipped():
    result = jensen_haise(
        series([-10.0]), lat=np.radians(45), method=1, clip_zero=False
    )
    # Ra * (-10 + 5) / (68 * lambda) is negative because Ra > 0
    assert result.iloc[0] < 0


# LOOKS WRONG: method 1 is documented as PET = Ra(T+5)/(68*lambda) after Oudin (2005), I would expect Oudin's formula to use 100 rather than 68, because (T+5)/68 is the McGuinness-Bordne formula.
# LOOKS WRONG: the example is jensen_haise(tmean, lat), I would expect jensen_haise(tmean, rs) or jensen_haise(tmean, lat=lat, method=1), because the second positional argument is rs, so latitude would be read as radiation.
# LOOKS WRONG: cr is given the unit [-], I would expect [°C-1], because cr*(T-Tx) must be dimensionless for Rs/lambda to give mm d-1.

# NOT SETTLED: the latent heat of vaporization is not defined, so should lambda be fixed at 2.45 MJ kg-1 or vary with tmean?
