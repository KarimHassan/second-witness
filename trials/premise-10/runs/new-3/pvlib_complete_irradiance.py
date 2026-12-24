# pandas is imported only because the documented inputs are datetime-indexed Series.
import numpy as np
import pandas as pd
import pytest

from pvlib.irradiance import complete_irradiance

ZENITH = [0.0, 30.0, 60.0, 75.0]  # degrees
DNI = [900.0, 800.0, 700.0, 400.0]
DHI = [100.0, 120.0, 150.0, 80.0]
GHI = [
    1000.0,              # 100 + 900 * cos(0) = 100 + 900 * 1
    812.820323027551,    # 120 + 800 * cos(30) = 120 + 800 * 0.8660254037844386
    500.0,               # 150 + 700 * cos(60) = 150 + 700 * 0.5
    183.52761804100830,  # 80 + 400 * cos(75) = 80 + 400 * 0.25881904510252074
]


def _series(values):
    index = pd.date_range("2020-06-01 09:00", periods=len(values), freq="h",
                          tz="UTC")
    return pd.Series(values, index=index, dtype=float)


def _check(result, column, expected):
    np.testing.assert_allclose(np.asarray(result[column], dtype=float),
                               expected, rtol=1e-9, atol=1e-9)


def test_computes_ghi_from_dhi_and_dni():
    result = complete_irradiance(_series(ZENITH), dhi=_series(DHI),
                                 dni=_series(DNI))
    _check(result, "ghi", GHI)


def test_computes_dhi_from_ghi_and_dni():
    result = complete_irradiance(_series(ZENITH), ghi=_series(GHI),
                                 dni=_series(DNI))
    # dhi = ghi - dni * cos(z), the inverse of the GHI arithmetic above
    _check(result, "dhi", DHI)


def test_computes_dni_from_ghi_and_dhi():
    result = complete_irradiance(_series(ZENITH), ghi=_series(GHI),
                                 dhi=_series(DHI))
    # dni = (ghi - dhi) / cos(z), for example (500 - 150) / 0.5 = 700
    _check(result, "dni", DNI)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_returns_all_three_components(missing):
    data = {"ghi": GHI, "dhi": DHI, "dni": DNI}
    kwargs = {k: _series(v) for k, v in data.items() if k != missing}
    result = complete_irradiance(_series(ZENITH), **kwargs)
    assert {"ghi", "dhi", "dni"} <= set(result.columns)
    for column, expected in data.items():
        _check(result, column, expected)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_preserves_datetime_index(missing):
    data = {"ghi": GHI, "dhi": DHI, "dni": DNI}
    kwargs = {k: _series(v) for k, v in data.items() if k != missing}
    zenith = _series(ZENITH)
    result = complete_irradiance(zenith, **kwargs)
    assert result.index.equals(zenith.index)


def test_high_clearsky_dni_leaves_ordinary_dni_unchanged():
    # every expected DNI is below the clearsky DNI of 1000
    result = complete_irradiance(_series(ZENITH), ghi=_series(GHI),
                                 dhi=_series(DHI),
                                 dni_clear=_series([1000.0] * 4))
    _check(result, "dni", DNI)


def test_does_not_modify_inputs():
    zenith, ghi, dhi = _series(ZENITH), _series(GHI), _series(DHI)
    complete_irradiance(zenith, ghi=ghi, dhi=dhi)
    np.testing.assert_array_equal(zenith.to_numpy(), ZENITH)
    np.testing.assert_array_equal(ghi.to_numpy(), GHI)
    np.testing.assert_array_equal(dhi.to_numpy(), DHI)


# LOOKS WRONG: `ghi` is described as "Pandas series of dni data", I would expect "GHI data", because it is the global horizontal input.
# LOOKS WRONG: the return value is described as a "Pandas series" with three columns, I would expect "DataFrame", because a Series cannot hold 'ghi', 'dhi' and 'dni' columns.
# LOOKS WRONG: the index requirements refer to `zenith`, I would expect `solar_zenith`, because that is the parameter name in the signature.

# NOT SETTLED: low sun or GHI below DHI can give very large or negative DNI; should the result be the raw equation value, NaN, zero or a clipped value, and above what zenith?
# NOT SETTLED: the zenith could be true (geometric) or apparent (refraction-corrected); which should `solar_zenith` be?
