# generated: astra / code-visible / erbs-closure
import numpy as np
import pytest

from pvlib.irradiance import erbs


# Spencer extraterrestrial normal irradiance on day 1 (W/m^2).
DNI_EXTRA_DAY_1 = 1366.1 * (1.00011 + 0.034221 + 0.000719)


@pytest.mark.parametrize(
    "kt, diffuse_fraction",
    [
        (0.0, 1.0),
        (0.1, 0.991),
        (0.22, 0.9802),
        (0.5, 0.65915),
        (0.8, 0.1652696),
        (0.9, 0.165),
        (1.0, 0.165),
    ],
)
def test_erbs_diffuse_fraction_and_direct_irradiance(kt, diffuse_fraction):
    ghi = kt * DNI_EXTRA_DAY_1
    result = erbs(ghi, 0.0, 1)

    expected_dhi = ghi * diffuse_fraction
    expected_dni = ghi * (1.0 - diffuse_fraction)

    assert set(result) == {"dni", "dhi", "kt"}
    np.testing.assert_allclose(result["kt"], kt, atol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, atol=1e-10)
    np.testing.assert_allclose(result["dni"], expected_dni, atol=1e-10)


@pytest.mark.parametrize("zenith", [0.0, 30.0, 45.0, 60.0, 80.0])
def test_erbs_direct_normal_projection(zenith):
    cos_zenith = np.cos(np.deg2rad(zenith))
    ghi = 0.5 * DNI_EXTRA_DAY_1 * cos_zenith

    result = erbs(ghi, zenith, 1)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.65915 * ghi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"], 0.34085 * ghi / cos_zenith, rtol=1e-12
    )


def test_erbs_irradiance_closure():
    ghi = np.array([20.0, 150.0, 400.0, 650.0, 900.0, 1000.0])
    zenith = np.array([85.0, 70.0, 55.0, 40.0, 25.0, 10.0])
    doy = np.array([1, 60, 120, 180, 240, 365])

    result = erbs(ghi, zenith, doy)

    reconstructed_ghi = (
        result["dni"] * np.cos(np.deg2rad(zenith)) + result["dhi"]
    )
    np.testing.assert_allclose(reconstructed_ghi, ghi, rtol=1e-12, atol=1e-10)
    assert np.all(result["dni"] >= 0)
    assert np.all(result["dhi"] >= 0)
    assert np.all(result["dhi"] <= ghi)


def test_erbs_piecewise_boundaries():
    kt = np.array([0.219999, 0.220001, 0.799999, 0.800001])
    ghi = kt * DNI_EXTRA_DAY_1
    expected_fraction = np.array([
        1.0 - 0.09 * kt[0],
        np.polyval([12.336, -16.638, 4.388, -0.1604, 0.9511], kt[1]),
        np.polyval([12.336, -16.638, 4.388, -0.1604, 0.9511], kt[2]),
        0.165,
    ])

    result = erbs(ghi, 0.0, 1)

    np.testing.assert_allclose(result["kt"], kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], ghi * expected_fraction, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"], ghi * (1.0 - expected_fraction), rtol=1e-12
    )


def test_erbs_clearness_index_upper_limit():
    ghi = 1.5 * DNI_EXTRA_DAY_1
    result = erbs(ghi, 0.0, 1)

    np.testing.assert_allclose(result["kt"], 1.0)
    np.testing.assert_allclose(result["dhi"], 0.165 * ghi)
    np.testing.assert_allclose(result["dni"], 0.835 * ghi)


def test_erbs_zero_irradiance():
    zenith = np.array([0.0, 45.0, 87.0, 90.0, 100.0])
    ghi = np.zeros_like(zenith)

    result = erbs(ghi, zenith, 1)

    for key in ("dni", "dhi", "kt"):
        np.testing.assert_array_equal(result[key], np.zeros_like(ghi))


def test_erbs_negative_irradiance():
    ghi = np.array([-1.0, -10.0, -100.0])
    zenith = np.array([0.0, 60.0, 95.0])

    result = erbs(ghi, zenith, 1)

    np.testing.assert_array_equal(result["kt"], np.zeros_like(ghi))
    np.testing.assert_array_equal(result["dni"], np.zeros_like(ghi))
    np.testing.assert_array_equal(result["dhi"], ghi)


def test_erbs_above_default_max_zenith():
    zenith = np.array([87.001, 89.0, 90.0, 95.0, 120.0])
    ghi = np.array([50.0, 40.0, 30.0, 20.0, 10.0])

    result = erbs(ghi, zenith, 1)

    np.testing.assert_array_equal(result["dni"], np.zeros_like(ghi))
    np.testing.assert_array_equal(result["dhi"], ghi)
    np.testing.assert_allclose(result["kt"], ghi / (0.065 * DNI_EXTRA_DAY_1))


def test_erbs_at_default_max_zenith():
    zenith = 87.0
    ghi = 0.5 * 0.065 * DNI_EXTRA_DAY_1

    result = erbs(ghi, zenith, 1)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.65915 * ghi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"], 0.34085 * ghi / np.cos(np.deg2rad(zenith)), rtol=1e-12
    )


def test_erbs_custom_max_zenith():
    zenith = np.array([59.0, 60.0, 61.0])
    cos_zenith = np.cos(np.deg2rad(zenith))
    ghi = 0.5 * DNI_EXTRA_DAY_1 * cos_zenith

    result = erbs(ghi, zenith, 1, max_zenith=60.0)

    np.testing.assert_allclose(result["kt"], np.full(3, 0.5), rtol=1e-12)
    np.testing.assert_allclose(
        result["dhi"], ghi * np.array([0.65915, 0.65915, 1.0]), rtol=1e-12
    )
    np.testing.assert_allclose(
        result["dni"],
        ghi * np.array([0.34085, 0.34085, 0.0]) / cos_zenith,
        rtol=1e-12,
    )


def test_erbs_custom_min_cos_zenith():
    zenith = 80.0
    min_cos_zenith = 0.25
    ghi = 0.5 * DNI_EXTRA_DAY_1 * min_cos_zenith

    result = erbs(ghi, zenith, 1, min_cos_zenith=min_cos_zenith)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.65915 * ghi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"], 0.34085 * ghi / np.cos(np.deg2rad(zenith)), rtol=1e-12
    )


def test_erbs_day_of_year_dependence():
    doy = np.array([1.0, 92.25, 183.5, 274.75])
    dni_extra = 1366.1 * np.array([
        1.00011 + 0.034221 + 0.000719,
        1.00011 + 0.00128 - 0.000719,
        1.00011 - 0.034221 + 0.000719,
        1.00011 - 0.00128 - 0.000719,
    ])
    ghi = 0.1 * dni_extra

    result = erbs(ghi, 0.0, doy)

    np.testing.assert_allclose(result["kt"], np.full(4, 0.1), rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.991 * ghi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], 0.009 * ghi, rtol=1e-12)


def test_erbs_nan_propagation():
    ghi = np.array([np.nan, 500.0, 500.0])
    zenith = np.array([30.0, np.nan, 30.0])
    doy = np.array([1.0, 1.0, np.nan])

    result = erbs(ghi, zenith, doy)

    for key in ("dni", "dhi", "kt"):
        assert np.all(np.isnan(result[key]))
