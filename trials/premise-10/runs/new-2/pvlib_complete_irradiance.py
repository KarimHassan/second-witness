# pandas is imported in addition to pytest and numpy because the documented
# inputs are pandas Series with a datetime index.
import numpy as np
import pandas as pd
import pytest

from pvlib.irradiance import complete_irradiance


INDEX = pd.date_range("2021-06-01 09:00", periods=4, freq="h", tz="UTC")

# cos(zenith) = 1, 0.5, 0.8, 0.25
ZENITH = [0.0, 60.0, 36.86989764584402, 75.52248781407008]
DHI = [100.0, 150.0, 50.0, 200.0]
DNI = [800.0, 600.0, 500.0, 400.0]
GHI = [
    900.0,  # 100 + 800 * 1
    450.0,  # 150 + 600 * 0.5
    450.0,  # 50 + 500 * 0.8
    300.0,  # 200 + 400 * 0.25
]


def series(values):
    return pd.Series(values, index=INDEX, dtype=float)


def check(result, column, expected):
    np.testing.assert_allclose(
        result[column].to_numpy(dtype=float), expected, rtol=1e-9, atol=1e-8
    )


def test_ghi_from_dhi_and_dni():
    result = complete_irradiance(series(ZENITH), dhi=series(DHI),
                                 dni=series(DNI))
    check(result, "ghi", GHI)


def test_dhi_from_ghi_and_dni():
    result = complete_irradiance(series(ZENITH), ghi=series(GHI),
                                 dni=series(DNI))
    check(result, "dhi", DHI)


def test_dni_from_ghi_and_dhi():
    # (900-100)/1, (450-150)/0.5, (450-50)/0.8, (300-200)/0.25
    result = complete_irradiance(series(ZENITH), ghi=series(GHI),
                                 dhi=series(DHI))
    check(result, "dni", DNI)


def test_zenith_is_interpreted_in_degrees():
    zenith = series([30.0] * 4)
    result = complete_irradiance(zenith, dhi=series([100.0] * 4),
                                 dni=series([800.0] * 4))
    # 100 + 800 * cos(30 deg) = 100 + 800 * 0.8660254037844386
    check(result, "ghi", [792.820323027551] * 4)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_returns_dataframe_with_all_components_and_same_index(missing):
    inputs = {"ghi": series(GHI), "dhi": series(DHI), "dni": series(DNI)}
    del inputs[missing]
    result = complete_irradiance(series(ZENITH), **inputs)
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"ghi", "dhi", "dni"}
    assert result.index.equals(INDEX)
    check(result, "ghi", GHI)
    check(result, "dhi", DHI)
    check(result, "dni", DNI)


def test_dni_clear_well_above_result_does_not_change_dni():
    # computed DNI (800, 600, 500, 400) is below the clear-sky value of 1000
    result = complete_irradiance(series(ZENITH), ghi=series(GHI),
                                 dhi=series(DHI),
                                 dni_clear=series([1000.0] * 4))
    check(result, "dni", DNI)


def test_overcast_ghi_equal_to_dhi_gives_zero_dni():
    result = complete_irradiance(series(ZENITH), ghi=series(DHI),
                                 dhi=series(DHI))
    # (DHI - DHI) / cos(zenith) = 0
    check(result, "dni", [0.0] * 4)


def test_closure_holds_after_round_trip():
    zenith = series([10.0, 25.0, 45.0, 70.0])
    first = complete_irradiance(zenith, dhi=series(DHI), dni=series(DNI))
    second = complete_irradiance(zenith, ghi=first["ghi"], dhi=series(DHI))
    check(second, "dni", DNI)


# LOOKS WRONG: `ghi` is described as "Pandas series of dni data", I would expect "Pandas series of GHI data", because the parameter is global horizontal irradiance.
# LOOKS WRONG: the return is typed "Dataframe" but described as a "Pandas series", I would expect "DataFrame" in both, because three columns are returned.

# NOT SETTLED: the equation gives negative or very large DNI when GHI < DHI or the sun is near or below the horizon; should the function return that value, NaN, zero or a limit?
# NOT SETTLED: `dni_clear` refers to `dni()`, which was not given; how does it limit the computed DNI, with what tolerance and over which zenith angles?
