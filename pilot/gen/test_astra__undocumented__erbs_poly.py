# generated: astra / undocumented / erbs-poly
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
    "kt, diffuse_fraction",
    [
        (0.0, 1.0),
        (0.1, 0.991),
        (0.2, 0.982),
        (0.5, 0.6779),
        (0.9, 0.165),
        (1.0, 0.165),
    ],
)
@pytest.mark.parametrize("zenith", [0.0, 30.0, 60.0, 80.0])
def test_erbs_diffuse_fraction_regimes(kt, diffuse_fraction, zenith):
    doy = 1
    cos_zenith = np.cos(np.deg2rad(zenith))
    ghi = kt * _extraterrestrial_irradiance(doy) * cos_zenith

    result = erbs(ghi, zenith, doy)

    assert set(result) == {"dni", "dhi", "kt"}
    np.testing.assert_allclose(result["kt"], kt, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        result["dhi"], ghi * diffuse_fraction, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        result["dni"],
        ghi * (1 - diffuse_fraction) / cos_zenith,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "boundary, expected_fraction",
    [(0.22, 0.9802), (0.8, 0.2881496)],
)
def test_erbs_exact_regime_boundaries(boundary, expected_fraction):
    doy = 1
    extra = _extraterrestrial_irradiance(doy)
    zenith = 60.0
    min_cos_zenith = 1024.0 / extra
    ghi = boundary * 1024.0

    result = erbs(ghi, zenith, doy, min_cos_zenith=min_cos_zenith)

    np.testing.assert_equal(result["kt"], boundary)
    np.testing.assert_allclose(
        result["dhi"], ghi * expected_fraction, rtol=1e-12
    )
    np.testing.assert_allclose(
        result["dni"], 2 * ghi * (1 - expected_fraction), rtol=1e-12
    )


def test_erbs_either_side_of_regime_boundaries():
    doy = 1
    kt = np.array([0.219999, 0.220001, 0.799999, 0.800001])
    ghi = kt * _extraterrestrial_irradiance(doy)
    middle = np.polynomial.polynomial.polyval(
        kt[1:3], [0.9511, -0.1604, 4.388, -16.638, 12.636]
    )
    fractions = np.array([1 - 0.09 * kt[0], middle[0], middle[1], 0.165])

    result = erbs(ghi, 0.0, doy)

    np.testing.assert_allclose(result["kt"], kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], ghi * fractions, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], ghi * (1 - fractions), rtol=1e-12)


def test_erbs_day_of_year_dependence():
    doy = np.array([1, 32, 80, 100, 172, 183, 266, 355, 365, 366])
    ghi = 100.0
    zenith = 60.0
    expected_kt = ghi / (0.5 * _extraterrestrial_irradiance(doy))
    expected_dhi = ghi * (1 - 0.09 * expected_kt)
    expected_dni = 2 * ghi * 0.09 * expected_kt

    result = erbs(ghi, zenith, doy)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_clearness_index_clipped_to_unit_interval():
    doy = 1
    extra = _extraterrestrial_irradiance(doy)
    ghi = extra * np.array([-0.5, 0.0, 1.25, 2.0])

    result = erbs(ghi, 0.0, doy)

    np.testing.assert_array_equal(result["kt"], [0.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(
        result["dhi"], [ghi[0], 0.0, 0.165 * ghi[2], 0.165 * ghi[3]]
    )
    np.testing.assert_allclose(
        result["dni"], [0.0, 0.0, 0.835 * ghi[2], 0.835 * ghi[3]]
    )


def test_erbs_negative_ghi_preserves_closure():
    ghi = np.array([-100.0, -1.0, -0.001])
    zenith = np.array([0.0, 60.0, 85.0])

    result = erbs(ghi, zenith, 172)

    np.testing.assert_array_equal(result["kt"], np.zeros(3))
    np.testing.assert_array_equal(result["dni"], np.zeros(3))
    np.testing.assert_array_equal(result["dhi"], ghi)


def test_erbs_default_min_cos_zenith():
    doy = 1
    zenith = np.array([85.0, 86.5, 87.0])
    cos_zenith = np.cos(np.deg2rad(zenith))
    ghi = np.full(3, 10.0)
    expected_kt = ghi / (
        _extraterrestrial_irradiance(doy)
        * np.array([cos_zenith[0], 0.065, 0.065])
    )
    expected_dhi = ghi * (1 - 0.09 * expected_kt)
    expected_dni = ghi * 0.09 * expected_kt / cos_zenith

    result = erbs(ghi, zenith, doy)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_custom_min_cos_zenith_only_affects_clearness_index_denominator():
    doy = 172
    zenith = 80.0
    min_cos_zenith = 0.25
    ghi = 0.5 * min_cos_zenith * _extraterrestrial_irradiance(doy)

    result = erbs(ghi, zenith, doy, min_cos_zenith=min_cos_zenith)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.6779 * ghi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"],
        0.3221 * ghi / np.cos(np.deg2rad(zenith)),
        rtol=1e-12,
    )


def test_erbs_default_max_zenith_inclusive():
    doy = 1
    zenith = np.array([86.999, 87.0, 87.001, 89.0, 90.0, 100.0])
    ghi = np.full(zenith.shape, 0.5 * 0.065 * _extraterrestrial_irradiance(doy))
    expected_dhi = ghi.copy()
    expected_dhi[:2] *= 0.6779
    expected_dni = np.zeros_like(ghi)
    expected_dni[:2] = 0.3221 * ghi[:2] / np.cos(np.deg2rad(zenith[:2]))

    result = erbs(ghi, zenith, doy)

    np.testing.assert_allclose(result["kt"], np.full(zenith.shape, 0.5))
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_custom_max_zenith():
    doy = 1
    zenith = np.array([59.0, 60.0, 60.001, 75.0])
    cos_zenith = np.cos(np.deg2rad(zenith))
    ghi = 0.9 * _extraterrestrial_irradiance(doy) * cos_zenith

    result = erbs(ghi, zenith, doy, max_zenith=60.0)

    np.testing.assert_allclose(result["kt"], np.full(4, 0.9), rtol=1e-12)
    np.testing.assert_allclose(
        result["dhi"], ghi * np.array([0.165, 0.165, 1.0, 1.0]), rtol=1e-12
    )
    np.testing.assert_allclose(
        result["dni"],
        [0.835 * ghi[0] / cos_zenith[0], 0.835 * ghi[1] / cos_zenith[1], 0, 0],
        rtol=1e-12,
    )


def test_erbs_negative_dni_rejected_even_with_relaxed_max_zenith():
    doy = 1
    ghi = 0.5 * 0.065 * _extraterrestrial_irradiance(doy)

    result = erbs(ghi, 100.0, doy, max_zenith=110.0)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_equal(result["dni"], 0.0)
    np.testing.assert_equal(result["dhi"], ghi)


def test_erbs_nan_propagation():
    ghi = np.array([np.nan, 500.0, 500.0, 0.0])
    zenith = np.array([30.0, np.nan, 30.0, 30.0])
    doy = np.array([100.0, 100.0, np.nan, 100.0])

    result = erbs(ghi, zenith, doy)

    for key in ("kt", "dni", "dhi"):
        np.testing.assert_array_equal(
            result[key], np.array([np.nan, np.nan, np.nan, 0.0])
        )


def test_erbs_irradiance_closure_and_physical_bounds():
    ghi = np.array([0.0, 1.0, 50.0, 200.0, 500.0, 800.0, 1200.0, 1600.0])
    zenith = np.array([0.0, 85.0, 87.0, 70.0, 45.0, 30.0, 20.0, 88.0])
    doy = np.array([1, 45, 90, 135, 180, 225, 270, 315])

    result = erbs(ghi, zenith, doy)

    for key in ("kt", "dni", "dhi"):
        assert result[key].shape == ghi.shape
        assert np.all(np.isfinite(result[key]))
        assert np.all(result[key] >= 0)

    assert np.all(result["kt"] <= 1)
    assert np.all(result["dhi"] <= ghi)
    np.testing.assert_allclose(
        result["dni"] * np.cos(np.deg2rad(zenith)) + result["dhi"],
        ghi,
        rtol=1e-12,
        atol=1e-12,
    )
