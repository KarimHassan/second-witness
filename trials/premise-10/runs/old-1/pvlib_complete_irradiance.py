# Inputs are numpy arrays because only pytest and numpy may be imported.
# The documented type is a datetime-indexed pandas Series, so index handling
# is not tested here. dni_clear is not tested: its effect is not specified.

import numpy as np
import pytest

from pvlib.irradiance import complete_irradiance

ZENITH = np.array([0.0, 30.0, 45.0, 60.0, 75.0])
COS_ZENITH = np.array([
    1.0,                                # cos 0
    np.sqrt(3) / 2,                     # cos 30
    np.sqrt(2) / 2,                     # cos 45
    0.5,                                # cos 60
    (np.sqrt(6) - np.sqrt(2)) / 4,      # cos 75
])
DNI = np.array([900.0, 850.0, 800.0, 700.0, 500.0])
DHI = np.array([100.0, 110.0, 120.0, 90.0, 60.0])
# GHI = DHI + DNI cos(z)
GHI = np.array([
    1000.0,                                          # 100 + 900 * 1
    110.0 + 425.0 * np.sqrt(3),                      # 110 + 850 * sqrt(3)/2
    120.0 + 400.0 * np.sqrt(2),                      # 120 + 800 * sqrt(2)/2
    440.0,                                           # 90 + 700 * 0.5
    60.0 + 125.0 * (np.sqrt(6) - np.sqrt(2)),        # 60 + 500 * cos 75
])


def check(result, column, expected):
    np.testing.assert_allclose(
        np.asarray(result[column], dtype=float), expected, rtol=1e-9, atol=1e-9
    )


def test_ghi_from_dhi_and_dni():
    result = complete_irradiance(ZENITH, dhi=DHI, dni=DNI)
    check(result, "ghi", GHI)


def test_dhi_from_ghi_and_dni():
    result = complete_irradiance(ZENITH, ghi=GHI, dni=DNI)
    check(result, "dhi", DHI)  # DHI = GHI - DNI cos(z)


def test_dni_from_ghi_and_dhi():
    result = complete_irradiance(ZENITH, ghi=GHI, dhi=DHI)
    check(result, "dni", DNI)  # DNI = (GHI - DHI) / cos(z)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_supplied_components_are_returned_unchanged(missing):
    inputs = {"ghi": GHI, "dhi": DHI, "dni": DNI}
    del inputs[missing]
    result = complete_irradiance(ZENITH, **inputs)
    for name, values in inputs.items():
        check(result, name, values)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_result_has_three_columns_and_satisfies_closure(missing):
    inputs = {"ghi": GHI, "dhi": DHI, "dni": DNI}
    del inputs[missing]
    result = complete_irradiance(ZENITH, **inputs)
    assert set(result.columns) == {"ghi", "dhi", "dni"}
    assert len(result) == len(ZENITH)
    # GHI = DHI + DNI cos(z)
    check(result, "ghi",
          np.asarray(result["dhi"]) + np.asarray(result["dni"]) * COS_ZENITH)


def test_overcast_sky_has_zero_dni():
    result = complete_irradiance(
        np.array([20.0, 60.0]),
        ghi=np.array([250.0, 100.0]),
        dhi=np.array([250.0, 100.0]),
    )
    check(result, "dni", [0.0, 0.0])  # (250-250)/cos 20 = 0; (100-100)/0.5 = 0


def test_zero_dni_gives_ghi_equal_to_dhi():
    result = complete_irradiance(
        np.array([20.0, 60.0]),
        dhi=np.array([250.0, 100.0]),
        dni=np.array([0.0, 0.0]),
    )
    check(result, "ghi", [250.0, 100.0])  # 250 + 0; 100 + 0


# LOOKS WRONG: `ghi` is described as "Pandas series of dni data", expected "global horizontal irradiance data", because GHI and DNI are different components.
# LOOKS WRONG: the return is described as both a "Dataframe" and a "Pandas series", expected a DataFrame only, because it holds three columns.
# LOOKS WRONG: the function is said to cite its source paper, but the documentation shown has no reference, expected a citation for the closure equation.
# LOOKS WRONG: the index requirements refer to `zenith`, expected `solar_zenith`, because that is the parameter's name.
# NOT SETTLED: low sun or noisy data (e.g. DHI slightly above GHI) can give negative or very large values; should these be returned as computed, clipped, zeroed or set to NaN?
# NOT SETTLED: `dni_clear` has no stated effect in this equation; under what zenith angles and tolerance does it limit the calculated DNI, and by replacing it with what?
