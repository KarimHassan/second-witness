# pandas is imported only to build inputs: the documentation requires Series
# with a datetime index, which numpy and pytest alone cannot provide.
import numpy as np
import pandas as pd
import pytest

from pvlib.irradiance import complete_irradiance


def series(values):
    index = pd.date_range("2020-06-01 10:00", periods=len(values), freq="h")
    return pd.Series(values, index=index, dtype=float)


def check(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected,
                               rtol=1e-10, atol=1e-9)


def test_ghi_from_dhi_and_dni():
    result = complete_irradiance(series([0, 60, 45]),
                                 dhi=series([100, 150, 80]),
                                 dni=series([900, 600, 400]))
    expected = [
        1000.0,            # 100 + 900 * cos(0) = 100 + 900 * 1
        450.0,             # 150 + 600 * cos(60) = 150 + 600 * 0.5
        362.842712474619,  # 80 + 400 * 0.7071067811865476
    ]
    check(result["ghi"], expected)


def test_dhi_from_ghi_and_dni():
    result = complete_irradiance(series([0, 60, 30]),
                                 ghi=series([1000, 450, 500]),
                                 dni=series([900, 600, 400]))
    expected = [
        100.0,               # 1000 - 900 * 1
        150.0,               # 450 - 600 * 0.5
        153.58983848622455,  # 500 - 400 * 0.8660254037844386
    ]
    check(result["dhi"], expected)


def test_dni_from_ghi_and_dhi():
    result = complete_irradiance(series([0, 60, 75]),
                                 ghi=series([1000, 450, 300]),
                                 dhi=series([100, 150, 100]))
    expected = [
        900.0,              # (1000 - 100) / 1
        600.0,              # (450 - 150) / 0.5
        772.7406610312546,  # (300 - 100) / 0.25881904510252074
    ]
    check(result["dni"], expected)


def test_dni_with_clearsky_dni_well_above_result():
    result = complete_irradiance(series([0, 60]),
                                 ghi=series([800, 400]),
                                 dhi=series([100, 150]),
                                 dni_clear=series([950, 900]))
    expected = [
        700.0,  # (800 - 100) / 1, below clear-sky 950
        500.0,  # (400 - 150) / 0.5, below clear-sky 900
    ]
    check(result["dni"], expected)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_returns_all_three_components_on_input_index(missing):
    zenith = series([0, 60])
    components = {
        "ghi": series([1000, 450]),  # 100 + 900 * 1; 150 + 600 * 0.5
        "dhi": series([100, 150]),
        "dni": series([900, 600]),
    }
    inputs = {k: v for k, v in components.items() if k != missing}

    result = complete_irradiance(zenith, **inputs)

    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"ghi", "dhi", "dni"}
    assert result.index.equals(zenith.index)
    for name, values in components.items():
        check(result[name], values.to_numpy())


# LOOKS WRONG: `ghi` is described as "Pandas series of dni data", expected "GHI data", because the parameter is global horizontal irradiance.

# NOT SETTLED: night-time rows with solar_zenith above 90° give a negative cos(zenith); should the equation be applied as written, the direct term be set to zero, or the result be NaN?
# NOT SETTLED: when solving for DNI, the equation can give negative or very large values (GHI below DHI, low sun, above dni_clear); should these be returned, limited or set to NaN?
