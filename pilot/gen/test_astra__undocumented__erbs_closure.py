# generated: astra / undocumented / erbs-closure
import numpy as np
import pytest

from pvlib.irradiance import erbs


# Extraterrestrial normal irradiance from the Spencer equation on day 1.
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

    np.testing.assert_allclose(result["kt"], kt, rtol=1e-12)
    np.testing.assert_allclose(
        result["dhi"], ghi * diffuse_fraction, rtol=1e-12
    )
    np.testing.assert_allclose(
        result["dni"], ghi * (1.0 - diffuse_fraction),
        rtol=1e-12, atol=1e-10
    )


@pytest.mark.parametrize("zenith", [0.0, 30.0, 45.0, 60.0, 75.0, 85.0])
def test_erbs_horizontal_irradiance_closure(zenith):
    ghi = np.array([10.0, 100.0, 300.0, 600.0, 1000.0])
    result = erbs(ghi, zenith, 172)

    reconstructed_ghi = (
        result["dni"] * np.cos(np.deg2rad(zenith)) + result["dhi"]
    )
    np.testing.assert_allclose(reconstructed_ghi, ghi, rtol=1e-12)
    assert np.all(result["dni"] >= 0.0)
    assert np.all(result["dhi"] >= 0.0)
    assert np.all(result["dhi"] <= ghi)


def test_erbs_oblique_sun_direct_normal_irradiance():
    # At 60 degrees, horizontal beam irradiance is half of DNI.
    ghi = 0.25 * DNI_EXTRA_DAY_1
    result = erbs(ghi, 60.0, 1)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.65915 * ghi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], 0.6817 * ghi, rtol=1e-12)


def test_erbs_clearness_index_upper_limit():
    ghi = 1.5 * DNI_EXTRA_DAY_1
    result = erbs(ghi, 0.0, 1)

    np.testing.assert_allclose(result["kt"], 1.0)
    np.testing.assert_allclose(result["dhi"], 0.165 * ghi)
    np.testing.assert_allclose(result["dni"], 0.835 * ghi)


def test_erbs_zero_irradiance():
    zenith = np.array([0.0, 45.0, 87.0, 90.0, 110.0])
    ghi = np.zeros_like(zenith)
    result = erbs(ghi, zenith, 100)

    for key in ("kt", "dni", "dhi"):
        np.testing.assert_array_equal(result[key], np.zeros_like(ghi))


def test_erbs_negative_irradiance():
    ghi = np.array([-100.0, -10.0, -0.01])
    zenith = np.array([0.0, 60.0, 95.0])
    result = erbs(ghi, zenith, 1)

    np.testing.assert_array_equal(result["kt"], np.zeros_like(ghi))
    np.testing.assert_array_equal(result["dni"], np.zeros_like(ghi))
    np.testing.assert_array_equal(result["dhi"], ghi)


def test_erbs_above_default_max_zenith():
    zenith = np.array([87.01, 89.0, 90.0, 95.0, 120.0])
    ghi = np.array([20.0, 15.0, 10.0, 5.0, 1.0])
    result = erbs(ghi, zenith, 1)

    np.testing.assert_array_equal(result["dni"], np.zeros_like(ghi))
    np.testing.assert_array_equal(result["dhi"], ghi)
    np.testing.assert_allclose(
        result["kt"], ghi / (0.065 * DNI_EXTRA_DAY_1), rtol=1e-12
    )


def test_erbs_at_default_max_zenith():
    ghi = 0.5 * 0.065 * DNI_EXTRA_DAY_1
    result = erbs(ghi, 87.0, 1)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.65915 * ghi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"],
        0.34085 * ghi / np.cos(np.deg2rad(87.0)),
        rtol=1e-12,
    )


def test_erbs_custom_max_zenith():
    zenith = np.array([59.0, 60.0, 61.0])
    ghi = np.full(3, 700.0)
    result = erbs(ghi, zenith, 1, max_zenith=60.0)

    np.testing.assert_allclose(result["dhi"][:2], 0.165 * ghi[:2])
    np.testing.assert_allclose(
        result["dni"][:2],
        0.835 * ghi[:2] / np.cos(np.deg2rad(zenith[:2])),
    )
    assert result["dni"][2] == 0.0
    assert result["dhi"][2] == ghi[2]


def test_erbs_custom_min_cos_zenith():
    # The cosine floor applies to Kt, while beam projection uses actual zenith.
    ghi = 0.5 * 0.2 * DNI_EXTRA_DAY_1
    result = erbs(ghi, 85.0, 1, min_cos_zenith=0.2)

    np.testing.assert_allclose(result["kt"], 0.5, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], 0.65915 * ghi, rtol=1e-12)
    np.testing.assert_allclose(
        result["dni"],
        0.34085 * ghi / np.cos(np.deg2rad(85.0)),
        rtol=1e-12,
    )


def test_erbs_day_of_year_dependence():
    doy = np.array([1, 80, 172, 266, 355])
    ghi = np.full(doy.shape, 100.0)
    angle = 2.0 * np.pi * (doy - 1) / 365.0
    dni_extra = 1366.1 * (
        1.00011
        + 0.034221 * np.cos(angle)
        + 0.00128 * np.sin(angle)
        + 0.000719 * np.cos(2.0 * angle)
        + 0.000077 * np.sin(2.0 * angle)
    )
    expected_kt = ghi / dni_extra
    expected_beam = 0.09 * expected_kt * ghi

    result = erbs(ghi, 0.0, doy)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], ghi - expected_beam, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_beam, rtol=1e-12)


def test_erbs_mixed_vector_inputs():
    zenith = np.array([0.0, 60.0, 0.0, 88.0, 45.0])
    ghi = np.array([
        0.1 * DNI_EXTRA_DAY_1,
        0.25 * DNI_EXTRA_DAY_1,
        0.9 * DNI_EXTRA_DAY_1,
        20.0,
        -5.0,
    ])
    result = erbs(ghi, zenith, 1)

    assert set(result) == {"dni", "dhi", "kt"}
    for key in result:
        assert np.shape(result[key]) == ghi.shape

    np.testing.assert_allclose(
        result["kt"],
        [0.1, 0.5, 0.9, 20.0 / (0.065 * DNI_EXTRA_DAY_1), 0.0],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result["dhi"],
        [0.991 * ghi[0], 0.65915 * ghi[1], 0.165 * ghi[2], 20.0, -5.0],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result["dni"],
        [0.009 * ghi[0], 0.6817 * ghi[1], 0.835 * ghi[2], 0.0, 0.0],
        rtol=1e-12,
    )


def test_erbs_nan_propagation():
    ghi = np.array([np.nan, 500.0, 0.0])
    zenith = np.array([30.0, np.nan, 45.0])
    result = erbs(ghi, zenith, 1)

    for key in ("kt", "dni", "dhi"):
        np.testing.assert_array_equal(
            result[key], np.array([np.nan, np.nan, 0.0])
        )
