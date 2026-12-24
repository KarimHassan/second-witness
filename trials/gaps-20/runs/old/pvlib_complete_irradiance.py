# pandas is imported only to build the documented input type
# (Series with a datetime index).
import numpy as np
import pandas as pd
import pytest

from pvlib.irradiance import complete_irradiance


def series(values):
    index = pd.date_range("2020-06-01 10:00", periods=len(values), freq="h",
                          tz="UTC")
    return pd.Series(np.array(values, dtype=float), index=index)


def check(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected,
                               rtol=1e-9, atol=1e-9)


def test_ghi_from_dhi_and_dni():
    zenith = series([0, 60, 45])
    result = complete_irradiance(zenith, dhi=series([100, 150, 50]),
                                 dni=series([800, 600, 900]))
    expected = [
        900.0,              # 100 + 800 * cos(0) = 100 + 800
        450.0,              # 150 + 600 * cos(60) = 150 + 300
        686.3961030678928,  # 50 + 900 * 0.7071067811865476
    ]
    check(result["ghi"], expected)


def test_dhi_from_ghi_and_dni():
    zenith = series([0, 60, 70])
    result = complete_irradiance(zenith, ghi=series([900, 450, 600]),
                                 dni=series([800, 600, 500]))
    expected = [
        100.0,               # 900 - 800 * cos(0) = 900 - 800
        150.0,               # 450 - 600 * cos(60) = 450 - 300
        428.98992833716564,  # 600 - 500 * 0.3420201433256687
    ]
    check(result["dhi"], expected)


def test_dni_from_ghi_and_dhi():
    zenith = series([0, 60, 45])
    result = complete_irradiance(zenith, ghi=series([900, 450, 500]),
                                 dhi=series([100, 150, 100]))
    expected = [
        800.0,             # (900 - 100) / cos(0) = 800 / 1
        600.0,             # (450 - 150) / cos(60) = 300 / 0.5
        565.685424949238,  # (500 - 100) / 0.7071067811865476
    ]
    check(result["dni"], expected)


def test_zero_beam_gives_ghi_equal_to_dhi():
    result = complete_irradiance(series([20, 50]), dhi=series([120, 80]),
                                 dni=series([0, 0]))
    check(result["ghi"], [120.0, 80.0])  # DHI + 0 * cos(z) = DHI


def test_all_diffuse_gives_zero_dni():
    result = complete_irradiance(series([20, 50]), ghi=series([120, 80]),
                                 dhi=series([120, 80]))
    check(result["dni"], [0.0, 0.0])  # (GHI - DHI) / cos(z) = 0 / cos(z)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_returns_all_components_with_input_index(missing):
    zenith = series([0, 60])
    values = {
        "ghi": series([900, 450]),  # 100 + 800 * 1, 150 + 600 * 0.5
        "dhi": series([100, 150]),
        "dni": series([800, 600]),
    }
    inputs = {name: v for name, v in values.items() if name != missing}

    result = complete_irradiance(zenith, **inputs)

    assert result.index.equals(zenith.index)
    for name, expected in values.items():
        check(result[name], expected.to_numpy())


# NOT SETTLED: When DNI is derived at large zenith angles (near or above 90°), dividing by cos(zenith) blows up or changes sign; should it return the raw quotient, NaN or zero, and beyond what zenith limit?
# NOT SETTLED: When GHI < DHI, the equation gives a negative DNI; should it be returned as is, set to NaN or set to zero?
# NOT SETTLED: dni_clear is accepted, but the equation does not use it and "See dni for details" states no rule here; what limit, tolerance and replacement value apply when the derived DNI exceeds it?
# NOT SETTLED: For zenith > 90°, the literal equation makes GHI less than DHI (and DHI greater than GHI); should cos(zenith) be clipped to zero, as I would expect physically for the horizontal beam component?
# NOT SETTLED: When DNI*cos(zenith) exceeds GHI, the derived DHI is negative; should it be returned as is, set to NaN or clipped to zero?
