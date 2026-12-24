# generated: astra / code-visible / erbs-poly
import numpy as np
import pytest

from pvlib.irradiance import erbs


def _extraterrestrial_irradiance(doy):
    angle = 2 * np.pi * (np.asarray(doy) - 1) / 365
    return 1366.1 * (
        1.00011
        + 0.034221 * np.cos(angle)
        + 0.00128 * np.sin(angle)
        + 0.000719 * np.cos(2 * angle)
        + 0.000077 * np.sin(2 * angle)
    )


@pytest.mark.parametrize(
    "kt, expected_fraction",
    [
        (0.0, 1.0),
        (0.1, 0.991),
        (0.2, 0.982),
        (0.4, 0.8399896),
        (0.5, 0.65915),
        (0.6, 0.4394776),
        (0.9, 0.165),
        (1.0, 0.165),
    ],
)
def test_erbs_diffuse_fraction(kt, expected_fraction):
    # Erbs, Klein and Duffie (1982), hourly diffuse fraction, Eq. 1.
    doy = 100
    zenith = 45.0
    cos_z = np.cos(np.deg2rad(zenith))
    ghi = kt * _extraterrestrial_irradiance(doy) * cos_z

    result = erbs(ghi, zenith, doy)

    assert set(result) == {"dni", "dhi", "kt"}
    np.testing.assert_allclose(result["kt"], kt, atol=1e-12)
    np.testing.assert_allclose(
        result["dhi"], ghi * expected_fraction, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        result["dni"],
        ghi * (1 - expected_fraction) / cos_z,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "kt, expected_fraction",
    [
        (0.22 - 1e-8, 1 - 0.09 * (0.22 - 1e-8)),
        (0.22, 0.9802),
        (0.8, 0.1652696),
        (0.8 + 1e-8, 0.165),
    ],
)
def test_erbs_piecewise_boundaries(kt, expected_fraction):
    doy = 1
    extra = _extraterrestrial_irradiance(doy)
    min_cos = 1024.0 / extra
    ghi = kt * 1024.0
    zenith = 60.0

    result = erbs(ghi, zenith, doy, min_cos_zenith=min_cos)

    np.testing.assert_allclose(result["kt"], kt, rtol=1e-14)
    np.testing.assert_allclose(
        result["dhi"], ghi * expected_fraction, rtol=1e-10
    )
    np.testing.assert_allclose(
        result["dni"], 2 * ghi * (1 - expected_fraction), rtol=1e-10
    )


@pytest.mark.parametrize("kt", [0.22 + 1e-8, 0.3, 0.7, 0.8 - 1e-8])
def test_erbs_intermediate_clearness_index(kt):
    # Published Erbs polynomial, evaluated independently in Horner form.
    fraction = (
        (((12.336 * kt - 16.638) * kt + 4.388) * kt - 0.1604) * kt
        + 0.9511
    )
    doy = 172
    ghi = kt * _extraterrestrial_irradiance(doy)

    result = erbs(ghi, 0.0, doy)

    np.testing.assert_allclose(result["kt"], kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], fraction * ghi, rtol=1e-10)
    np.testing.assert_allclose(result["dni"], (1 - fraction) * ghi, rtol=1e-10)


def test_erbs_clearness_index_clipped_at_one():
    doy = 180
    zenith = 60.0
    ghi = 1.5 * _extraterrestrial_irradiance(doy) * 0.5

    result = erbs(ghi, zenith, doy)

    np.testing.assert_equal(result["kt"], 1.0)
    np.testing.assert_allclose(result["dhi"], 0.165 * ghi)
    np.testing.assert_allclose(result["dni"], 0.835 * ghi / 0.5)


@pytest.mark.parametrize("zenith", [0.0, 45.0, 87.0, 90.0, 110.0])
def test_erbs_zero_irradiance(zenith):
    result = erbs(0.0, zenith, 100)

    for key in ("dni", "dhi", "kt"):
        np.testing.assert_equal(result[key], 0.0)


@pytest.mark.parametrize("zenith", [0.0, 60.0, 89.0, 100.0])
def test_erbs_negative_irradiance(zenith):
    result = erbs(-25.0, zenith, 150)

    np.testing.assert_equal(result["kt"], 0.0)
    np.testing.assert_equal(result["dni"], 0.0)
    np.testing.assert_equal(result["dhi"], -25.0)


def test_erbs_default_minimum_cosine():
    doy = 100
    zenith = 87.0
    ghi = 0.1 * _extraterrestrial_irradiance(doy) * 0.065
    cos_z = np.cos(np.deg2rad(zenith))

    result = erbs(ghi, zenith, doy)

    np.testing.assert_allclose(result["kt"], 0.1)
    np.testing.assert_allclose(result["dhi"], 0.991 * ghi)
    np.testing.assert_allclose(result["dni"], 0.009 * ghi / cos_z)


def test_erbs_custom_minimum_cosine():
    doy = 200
    zenith = np.array([30.0, 80.0, 85.0])
    cos_z = np.cos(np.deg2rad(zenith))
    extra = _extraterrestrial_irradiance(doy)
    ghi = 0.1 * extra * np.array([cos_z[0], 0.25, 0.25])

    result = erbs(ghi, zenith, doy, min_cos_zenith=0.25)

    np.testing.assert_allclose(result["kt"], np.full(3, 0.1))
    np.testing.assert_allclose(result["dhi"], 0.991 * ghi)
    np.testing.assert_allclose(result["dni"], 0.009 * ghi / cos_z)


@pytest.mark.parametrize(
    "zenith", [87.0001, 88.0, 90.0, 95.0, 120.0, 180.0]
)
def test_erbs_above_default_maximum_zenith(zenith):
    doy = 80
    ghi = 50.0

    result = erbs(ghi, zenith, doy)

    expected_kt = ghi / (_extraterrestrial_irradiance(doy) * 0.065)
    np.testing.assert_allclose(result["kt"], expected_kt)
    np.testing.assert_equal(result["dni"], 0.0)
    np.testing.assert_equal(result["dhi"], ghi)


def test_erbs_custom_maximum_zenith_is_inclusive():
    doy = 120
    zenith = np.array([59.999, 60.0, 60.001])
    cos_z = np.cos(np.deg2rad(zenith))
    ghi = 0.9 * _extraterrestrial_irradiance(doy) * cos_z

    result = erbs(ghi, zenith, doy, max_zenith=60.0)

    np.testing.assert_allclose(result["kt"], np.full(3, 0.9))
    np.testing.assert_allclose(result["dni"][:2], 0.835 * ghi[:2] / cos_z[:2])
    np.testing.assert_allclose(result["dhi"][:2], 0.165 * ghi[:2])
    np.testing.assert_equal(result["dni"][2], 0.0)
    np.testing.assert_equal(result["dhi"][2], ghi[2])


def test_erbs_negative_direct_irradiance_is_suppressed():
    doy = 150
    ghi = 100.0

    result = erbs(ghi, 100.0, doy, max_zenith=110.0)

    np.testing.assert_equal(result["kt"], 1.0)
    np.testing.assert_equal(result["dni"], 0.0)
    np.testing.assert_equal(result["dhi"], ghi)


def test_erbs_day_of_year_array():
    doy = np.array([1, 80, 172, 266, 355, 365, 366])
    ghi = 100.0
    zenith = 30.0
    cos_z = np.cos(np.deg2rad(zenith))
    expected_kt = ghi / (_extraterrestrial_irradiance(doy) * cos_z)
    expected_dhi = ghi * (1 - 0.09 * expected_kt)

    result = erbs(ghi, zenith, doy)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"], (ghi - expected_dhi) / cos_z, rtol=1e-12
    )


def test_erbs_vectorized_mixed_conditions():
    doy = np.array([1, 50, 100, 150, 200, 250, 300, 350])
    zenith = np.array([0.0, 30.0, 45.0, 60.0, 75.0, 87.0, 89.0, 100.0])
    cos_z = np.cos(np.deg2rad(zenith))
    horizontal_extra = _extraterrestrial_irradiance(doy) * np.maximum(
        cos_z, 0.065
    )
    ghi = horizontal_extra * np.array(
        [-0.1, 0.0, 0.1, 0.5, 0.9, 1.2, 0.6, 0.9]
    )
    expected_kt = np.array([0.0, 0.0, 0.1, 0.5, 0.9, 1.0, 0.6, 0.9])
    expected_dhi = ghi * np.array(
        [1.0, 1.0, 0.991, 0.65915, 0.165, 0.165, 1.0, 1.0]
    )
    expected_dni = (ghi - expected_dhi) / cos_z

    result = erbs(ghi, zenith, doy)

    for key in ("dni", "dhi", "kt"):
        assert result[key].shape == ghi.shape
    np.testing.assert_allclose(result["kt"], expected_kt, atol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, atol=1e-10)
    np.testing.assert_allclose(result["dni"], expected_dni, atol=1e-10)


def test_erbs_irradiance_closure():
    ghi = np.array([-10.0, 0.0, 50.0, 300.0, 650.0, 900.0, 100.0, 20.0])
    zenith = np.array([20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 88.0, 95.0])

    result = erbs(ghi, zenith, 172)

    reconstructed_ghi = (
        result["dni"] * np.cos(np.deg2rad(zenith)) + result["dhi"]
    )
    np.testing.assert_allclose(reconstructed_ghi, ghi, atol=1e-10)
    assert np.all(result["dni"] >= 0)
    assert np.all((result["kt"] >= 0) & (result["kt"] <= 1))
    assert np.all(result["dhi"][ghi >= 0] >= 0)
    assert np.all(result["dhi"][ghi >= 0] <= ghi[ghi >= 0])


def test_erbs_nan_propagation():
    ghi = np.array([np.nan, 100.0, 100.0, 100.0])
    zenith = np.array([30.0, np.nan, 30.0, 30.0])
    doy = np.array([100.0, 100.0, np.nan, 100.0])

    result = erbs(ghi, zenith, doy)

    for key in ("dni", "dhi", "kt"):
        assert np.all(np.isnan(result[key][:3]))
        assert np.isfinite(result[key][3])
