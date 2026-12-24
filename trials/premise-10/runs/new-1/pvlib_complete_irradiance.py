# pandas is imported in addition to numpy and pytest because the documented
# inputs are pandas Series with a datetime index.
import numpy as np
import pandas as pd
import pytest

from pvlib.irradiance import complete_irradiance


def make_series(values):
    index = pd.date_range("2020-06-01 10:00", periods=len(values), freq="1h")
    return pd.Series(values, index=index, dtype=float)


def check(result, column, expected):
    np.testing.assert_allclose(
        result[column].to_numpy(dtype=float), expected, rtol=1e-9, atol=1e-9
    )


def test_ghi_from_dhi_and_dni():
    zenith = make_series([0, 60, 45])
    result = complete_irradiance(
        zenith,
        dhi=make_series([100, 150, 200]),
        dni=make_series([800, 600, 500]),
    )
    expected = [
        900.0,  # 100 + 800 * cos(0) = 100 + 800 * 1
        450.0,  # 150 + 600 * cos(60) = 150 + 600 * 0.5
        553.5533905932737,  # 200 + 500 * 0.7071067811865475
    ]
    check(result, "ghi", expected)


def test_dhi_from_ghi_and_dni():
    zenith = make_series([0, 60, 30])
    result = complete_irradiance(
        zenith,
        ghi=make_series([900, 450, 600]),
        dni=make_series([800, 600, 500]),
    )
    expected = [
        100.0,  # 900 - 800 * 1
        150.0,  # 450 - 600 * 0.5
        166.9872981077807,  # 600 - 500 * 0.8660254037844386
    ]
    check(result, "dhi", expected)


def test_dni_from_ghi_and_dhi():
    zenith = make_series([0, 60, 45])
    result = complete_irradiance(
        zenith,
        ghi=make_series([900, 450, 600]),
        dhi=make_series([100, 150, 200]),
    )
    expected = [
        800.0,  # (900 - 100) / 1
        600.0,  # (450 - 150) / 0.5
        565.685424949238,  # (600 - 200) / 0.7071067811865475
    ]
    check(result, "dni", expected)


def test_dni_unchanged_when_well_below_clearsky_dni():
    zenith = make_series([0, 60])
    result = complete_irradiance(
        zenith,
        ghi=make_series([700, 350]),
        dhi=make_series([200, 150]),
        dni_clear=make_series([950, 900]),
    )
    expected = [
        500.0,  # (700 - 200) / 1
        400.0,  # (350 - 150) / 0.5
    ]
    check(result, "dni", expected)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_returns_all_components_and_keeps_inputs(missing):
    zenith = make_series([60, 60])
    # closure: ghi = dhi + dni * cos(60): 500 = 100 + 800 * 0.5,
    # 350 = 150 + 400 * 0.5
    truth = {
        "ghi": make_series([500, 350]),
        "dhi": make_series([100, 150]),
        "dni": make_series([800, 400]),
    }
    inputs = {name: s for name, s in truth.items() if name != missing}
    result = complete_irradiance(zenith, **inputs)

    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"ghi", "dhi", "dni"}
    pd.testing.assert_index_equal(result.index, zenith.index)
    for name, series in truth.items():
        check(result, name, series.to_numpy())


# LOOKS WRONG: `ghi` is described as "Pandas series of dni data", I would expect "ghi data", because the parameter is global horizontal irradiance.
# LOOKS WRONG: the return value is described as a "Pandas series" of three columns, I would expect "DataFrame", because a Series cannot hold the 'ghi', 'dhi' and 'dni' columns.
# NOT SETTLED: DNI near or beyond 90° zenith, or with GHI below DHI, could be the raw closure value or be set to NaN, zero or a clear-sky limit; which filtering applies, and how does `dni_clear` enter it?
