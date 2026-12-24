# Inputs are documented as pandas Series with a datetime index. NumPy arrays of
# equal length are used here because only pytest and numpy may be imported.
import numpy as np
import pytest

from pvlib.irradiance import complete_irradiance


def check(result, ghi, dhi, dni):
    for name, expected in (("ghi", ghi), ("dhi", dhi), ("dni", dni)):
        np.testing.assert_allclose(
            np.asarray(result[name], dtype=float), expected,
            rtol=1e-9, atol=1e-9,
        )


def test_ghi_from_dhi_and_dni():
    zenith = np.array([0.0, 30.0, 60.0])
    dhi = np.array([100.0, 80.0, 50.0])
    dni = np.array([900.0, 800.0, 600.0])
    expected = np.array([
        1000.0,             # 100 + 900 * cos(0) = 100 + 900 * 1
        772.8203230275509,  # 80 + 800 * 0.8660254037844386
        350.0,              # 50 + 600 * 0.5
    ])
    result = complete_irradiance(zenith, dhi=dhi, dni=dni)
    check(result, expected, dhi, dni)


def test_dhi_from_ghi_and_dni():
    zenith = np.array([0.0, 30.0, 60.0])
    ghi = np.array([950.0, 700.0, 400.0])
    dni = np.array([800.0, 600.0, 500.0])
    expected = np.array([
        150.0,              # 950 - 800 * 1
        180.3847577293368,  # 700 - 600 * 0.8660254037844386
        150.0,              # 400 - 500 * 0.5
    ])
    result = complete_irradiance(zenith, ghi=ghi, dni=dni)
    check(result, ghi, expected, dni)


def test_dni_from_ghi_and_dhi():
    zenith = np.array([0.0, 45.0, 60.0])
    ghi = np.array([1000.0, 600.0, 350.0])
    dhi = np.array([100.0, 100.0, 50.0])
    expected = np.array([
        900.0,              # (1000 - 100) / 1
        707.1067811865476,  # (600 - 100) / 0.7071067811865476
        600.0,              # (350 - 50) / 0.5
    ])
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi)
    check(result, ghi, dhi, expected)


@pytest.mark.parametrize("missing", ["ghi", "dhi", "dni"])
def test_each_component_is_recovered_from_the_other_two(missing):
    zenith = np.array([10.0, 25.0, 50.0, 70.0])
    dhi = np.array([60.0, 90.0, 120.0, 70.0])
    dni = np.array([950.0, 870.0, 640.0, 400.0])
    ghi = dhi + dni * np.cos(np.radians(zenith))  # GHI = DHI + DNI cos(z)
    inputs = {"ghi": ghi, "dhi": dhi, "dni": dni}
    del inputs[missing]
    result = complete_irradiance(zenith, **inputs)
    check(result, ghi, dhi, dni)


def test_dni_is_zero_when_global_equals_diffuse():
    zenith = np.array([20.0, 40.0, 60.0])
    ghi = np.array([100.0, 150.0, 200.0])
    dhi = np.array([100.0, 150.0, 200.0])
    expected = np.array([0.0, 0.0, 0.0])  # (GHI - DHI) / cos(z) = 0 / cos(z)
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi)
    check(result, ghi, dhi, expected)


def test_dni_clear_far_above_result_leaves_dni_unchanged():
    zenith = np.array([0.0, 60.0])
    ghi = np.array([600.0, 350.0])
    dhi = np.array([100.0, 100.0])
    dni_clear = np.array([1000.0, 1000.0])
    expected = np.array([
        500.0,  # (600 - 100) / 1
        500.0,  # (350 - 100) / 0.5
    ])
    result = complete_irradiance(zenith, ghi=ghi, dhi=dhi, dni_clear=dni_clear)
    check(result, ghi, dhi, expected)


# LOOKS WRONG: the `ghi` parameter is described as "Pandas series of dni data", but it should say GHI data, because `ghi` is global horizontal irradiance.
# LOOKS WRONG: Returns calls the result a "Dataframe" and then a "Pandas series", but it should be described only as a DataFrame, because it holds three columns (ghi, dhi, dni).
# LOOKS WRONG: the parameter descriptions refer to a `zenith` series, but it should be `solar_zenith`, because that is the argument's name in the signature.

# NOT SETTLED: DNI from GHI and DHI can be negative (GHI < DHI) or very large or negative near and below the horizon. Should it be returned as calculated, set to NaN or zero, or limited, and at what zenith angles?
# NOT SETTLED: `dni_clear` defers to `dni` "for details", which are not given here. How should it limit the calculated DNI (tolerance, zenith range, replacement value)?
