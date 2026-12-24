# pandas is imported in addition to pytest and numpy because the documented
# inputs are pandas Series with a datetime index.
import numpy as np
import pandas as pd
import pytest

from pvlib.irradiance import complete_irradiance


def _series(values):
    index = pd.date_range("2020-06-01 09:00", periods=len(values), freq="1h")
    return pd.Series(values, index=index, dtype=float)


def _check(actual, expected):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), expected, rtol=1e-10, atol=1e-8
    )


def test_ghi_from_dhi_and_dni():
    zenith = _series([0.0, 60.0, 45.0])
    dhi = _series([100.0, 150.0, 80.0])
    dni = _series([800.0, 600.0, 500.0])
    result = complete_irradiance(zenith, dhi=dhi, dni=dni)
    expected = [
        900.0,  # 100 + 800 * cos(0) = 100 + 800 * 1
        450.0,  # 150 + 600 * cos(60) = 150 + 600 * 0.5
        433.5533905932738,  # 80 + 500 * sqrt(2)/2 = 80 + 353.5533905932738
    ]
    _check(result["ghi"], expected)


def test_dhi_from_ghi_and_dni():
    zenith = _series([0.0, 60.0, 30.0])
    ghi = _series([900.0, 450.0, 700.0])
    dni = _series([800.0, 600.0, 600.0])
    result = complete_irradiance(zenith, ghi=ghi, dni=dni)
    expected = [
        100.0,  # 900 - 800 * 1
        150.0,  # 450 - 600 * 0.5
        180.38475772933677,  # 700 - 600 * sqrt(3)/2 = 700 - 519.6152422706632
    ]
    _check(result["dhi"], expected)


def test_dni_from_ghi_and_dhi():
    zenith = _series([0.0, 60.0, 45.0])
    ghi = _series([900.0, 450.0, 500.0])
    dhi = _series([100.0, 150.0, 100.0])
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi)
    expected = [
        800.0,  # (900 - 100) / 1
        600.0,  # (450 - 150) / 0.5
        565.685424949238,  # (500 - 100) / (sqrt(2)/2) = 400 * sqrt(2)
    ]
    _check(result["dni"], expected)


def test_dni_zero_when_ghi_equals_dhi():
    zenith = _series([20.0, 50.0])
    ghi = _series([120.0, 90.0])
    dhi = _series([120.0, 90.0])
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi)
    # (120 - 120) / cos(20) = 0; (90 - 90) / cos(50) = 0
    _check(result["dni"], [0.0, 0.0])


def test_dni_at_low_sun_within_daylight():
    zenith = _series([80.0])
    ghi = _series([100.0])
    dhi = _series([60.0])
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi)
    # (100 - 60) / cos(80) = 40 / 0.17364817766693041 = 230.35081932574...
    _check(result["dni"], [40.0 / 0.17364817766693041])


def test_non_binding_clear_sky_dni_leaves_closure_value():
    zenith = _series([60.0])
    ghi = _series([450.0])
    dhi = _series([150.0])
    dni_clear = _series([900.0])
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi, dni_clear=dni_clear)
    # (450 - 150) / 0.5 = 600, well below the clear-sky value of 900
    _check(result["dni"], [600.0])


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_returns_all_components_on_input_index(missing):
    zenith = _series([60.0, 60.0])
    data = {
        "ghi": _series([450.0, 350.0]),  # dhi + dni * 0.5
        "dhi": _series([150.0, 100.0]),
        "dni": _series([600.0, 500.0]),
    }
    inputs = {name: value for name, value in data.items() if name != missing}
    result = complete_irradiance(zenith, **inputs)
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"ghi", "dhi", "dni"}
    assert result.index.equals(zenith.index)
    for name, expected in data.items():
        _check(result[name], expected.to_numpy())


# LOOKS WRONG: `ghi` is described as "Pandas series of dni data", but it should say GHI data, since the equation and the parameter name treat it as global horizontal irradiance.
# LOOKS WRONG: the return value is typed as a Dataframe but described as a "Pandas series", but it should say DataFrame, since it holds three columns.
# LOOKS WRONG: the task says the documentation cites its source paper, but no citation appears, so a reference for the closure equation and the clear-sky limit would be expected.

# NOT SETTLED: the effect of `dni_clear` is not defined here. When calculated DNI exceeds it, should DNI be kept, clipped or set to NaN, and with what tolerance?
# NOT SETTLED: the handling of night and very low sun is not stated. For zenith near or above 90 degrees, or GHI below DHI, should derived values be the raw equation result, zero or NaN?
