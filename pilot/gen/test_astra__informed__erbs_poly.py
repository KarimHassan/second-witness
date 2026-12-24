# generated: astra / informed / erbs-poly
import numpy as np
import pytest

from pvlib.irradiance import erbs


# Spencer extraterrestrial irradiance on day 1, when the day angle is zero.
# E0 = 1366.1 * (1.00011 + 0.034221*cos(0) + 0.00128*sin(0)
#                + 0.000719*cos(0) + 0.000077*sin(0)).
E0 = 1366.1 * (1.00011 + 0.034221 + 0.000719)


@pytest.mark.parametrize(
    "kt, diffuse_fraction",
    [
        (0.0, 1.0),        # 1 - 0.09*0 = 1
        (0.1, 0.991),      # 1 - 0.09*0.1 = 0.991
        (0.2, 0.982),      # 1 - 0.09*0.2 = 0.982
        (0.5, 0.6779),     # 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.78975
        (0.9, 0.165),      # Kt > 0.8 gives DF = 0.165
        (1.0, 0.165),      # Kt > 0.8 gives DF = 0.165
    ],
)
def test_erbs_diffuse_fraction(kt, diffuse_fraction):
    ghi = kt * E0  # GHI = Kt * E0 * cos(0 degrees)
    result = erbs(ghi, 0, 1)

    expected_kt = kt  # GHI / (E0 * 1) = Kt
    expected_dhi = diffuse_fraction * ghi  # DHI = DF * GHI
    expected_dni = (1 - diffuse_fraction) * ghi  # DNI = (GHI - DHI) / 1

    assert set(result) == {"dni", "dhi", "kt"}
    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


@pytest.mark.parametrize(
    "kt, diffuse_fraction",
    [
        (0.2199, 0.980209),  # 1 - 0.09*0.2199 = 0.980209
        (0.22, 0.9802),      # 1 - 0.09*0.22 = 0.9802
        (
            0.2201,
            0.9511 - 0.1604*0.2201 + 4.388*0.2201**2
            - 16.638*0.2201**3 + 12.636*0.2201**4,  # Erbs polynomial at 0.2201
        ),
        (
            0.7999,
            0.9511 - 0.1604*0.7999 + 4.388*0.7999**2
            - 16.638*0.7999**3 + 12.636*0.7999**4,  # Erbs polynomial at 0.7999
        ),
        (0.8, 0.2881496),  # 0.9511 - 0.12832 + 2.80832 - 8.518656 + 5.1757056
        (0.8001, 0.165),   # Kt > 0.8 gives DF = 0.165
    ],
)
def test_erbs_piecewise_boundaries(kt, diffuse_fraction):
    # Choose a horizontal irradiance denominator of 1024 so that
    # multiplication and division by it preserve the binary Kt values.
    min_cos = 1024.0 / E0
    ghi = kt * 1024.0
    result = erbs(ghi, 60, 1, min_cos_zenith=min_cos)

    expected_kt = kt  # GHI / (E0 * min_cos) = GHI / 1024
    expected_dhi = diffuse_fraction * ghi  # DHI = DF * GHI
    expected_dni = 2 * (ghi - expected_dhi)  # cos(60 degrees) = 0.5

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_nonzero_zenith():
    ghi = E0 / 4  # GHI = 0.5 * E0 * cos(60 degrees)
    result = erbs(ghi, 60, 1)

    expected_kt = 0.5  # (E0 / 4) / (E0 / 2) = 0.5
    expected_dhi = 0.6779 * ghi  # DF(0.5) = 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.78975
    expected_dni = 0.6442 * ghi  # (1 - 0.6779) * GHI / 0.5

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_clearness_index_upper_limit():
    ghi = 1.5 * E0
    result = erbs(ghi, 0, 1)

    expected_kt = 1.0  # min(1.5 * E0 / E0, 1) = 1
    expected_dhi = 0.165 * ghi  # DF(1) * GHI = 0.165 * GHI
    expected_dni = 0.835 * ghi  # (1 - 0.165) * GHI / cos(0 degrees)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_negative_ghi():
    result = erbs(-20.0, 60, 1)

    expected_kt = 0.0  # max(-20 / (E0 * 0.5), 0) = 0
    expected_dni = 0.0  # Negative GHI excludes direct irradiance.
    expected_dhi = -20.0  # GHI - DNI * cos(60 degrees) = -20 - 0

    np.testing.assert_equal(result["kt"], expected_kt)
    np.testing.assert_equal(result["dni"], expected_dni)
    np.testing.assert_equal(result["dhi"], expected_dhi)


def test_erbs_default_min_cos_zenith():
    ghi = 0.5 * E0 * 0.065
    result = erbs(ghi, 86.5, 1)

    expected_kt = 0.5  # GHI / (E0 * max(cos(86.5 degrees), 0.065))
    expected_dhi = 0.6779 * ghi  # DF(0.5) = 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.78975
    expected_dni = 0.3221 * ghi / np.cos(np.deg2rad(86.5))  # (1 - DF) * GHI / cos(Z)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_custom_min_cos_zenith():
    ghi = 0.1 * E0 * 0.25
    result = erbs(ghi, 80, 1, min_cos_zenith=0.25)

    expected_kt = 0.1  # GHI / (E0 * max(cos(80 degrees), 0.25))
    expected_dhi = 0.991 * ghi  # (1 - 0.09*0.1) * GHI
    expected_dni = 0.009 * ghi / np.cos(np.deg2rad(80))  # (1 - 0.991) * GHI / cos(80 degrees)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_default_max_zenith_boundary():
    zenith = np.array([87.0, 87.01, 90.0, 100.0])
    ghi = np.full(4, 0.5 * E0 * 0.065)
    result = erbs(ghi, zenith, 1)

    expected_kt = np.full(4, 0.5)  # GHI / (E0 * 0.065) = 0.5 throughout
    expected_dni = np.array([
        0.3221 * ghi[0] / np.cos(np.deg2rad(87)),  # (1 - DF(0.5)) * GHI / cos(87 degrees)
        0.0,  # 87.01 > 87
        0.0,  # 90 > 87
        0.0,  # 100 > 87
    ])
    expected_dhi = np.array([
        0.6779 * ghi[0],  # DF(0.5) * GHI
        ghi[1],  # GHI - 0 * cos(87.01 degrees)
        ghi[2],  # GHI - 0 * cos(90 degrees)
        ghi[3],  # GHI - 0 * cos(100 degrees)
    ])

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)


def test_erbs_custom_max_zenith():
    zenith = np.array([60.0, 61.0])
    ghi = 0.5 * E0 * np.cos(np.deg2rad(zenith))
    result = erbs(ghi, zenith, 1, max_zenith=60)

    expected_kt = np.array([0.5, 0.5])  # GHI / (E0 * cos(Z)) = 0.5
    expected_dni = np.array([
        0.6442 * ghi[0],  # (1 - 0.6779) * GHI / 0.5
        0.0,  # 61 > 60
    ])
    expected_dhi = np.array([
        0.6779 * ghi[0],  # DF(0.5) * GHI
        ghi[1],  # GHI - 0 * cos(61 degrees)
    ])

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)


def test_erbs_negative_dni_is_rejected():
    ghi = 0.5 * E0 * 0.065
    result = erbs(ghi, 100, 1, max_zenith=105)

    expected_kt = 0.5  # GHI / (E0 * 0.065) = 0.5
    expected_dni = 0.0  # 0.3221 * GHI / cos(100 degrees) < 0
    expected_dhi = ghi  # GHI - 0 * cos(100 degrees) = GHI

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_equal(result["dni"], expected_dni)
    np.testing.assert_equal(result["dhi"], expected_dhi)


def test_erbs_array_of_days_and_zenith_angles():
    doy = np.array([1, 91, 183, 274, 365])
    zenith = np.array([0.0, 30.0, 45.0, 60.0, 75.0])
    angle = 2 * np.pi * (doy - 1) / 365  # Spencer day angle in radians
    extra = 1366.1 * (
        1.00011
        + 0.034221 * np.cos(angle)
        + 0.00128 * np.sin(angle)
        + 0.000719 * np.cos(2 * angle)
        + 0.000077 * np.sin(2 * angle)
    )  # Solar constant times the Spencer Earth-Sun distance correction
    cos_z = np.cos(np.deg2rad(zenith))
    expected_kt = np.array([0.1, 0.2, 0.5, 0.9, 1.0])
    ghi = expected_kt * extra * cos_z  # GHI = Kt * extraterrestrial horizontal irradiance

    result = erbs(ghi, zenith, doy)

    fractions = np.array([
        0.991,   # 1 - 0.09*0.1
        0.982,   # 1 - 0.09*0.2
        0.6779,  # 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.78975
        0.165,   # 0.9 > 0.8
        0.165,   # 1.0 > 0.8
    ])
    expected_dhi = fractions * ghi  # DHI = DF * GHI
    expected_dni = (1 - fractions) * ghi / cos_z  # DNI = (GHI - DHI) / cos(Z)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)


def test_erbs_missing_ghi():
    result = erbs(np.nan, 45, 1)

    assert np.isnan(result["kt"])  # NaN / (E0 * cos(45 degrees)) = NaN
    assert np.isnan(result["dhi"])  # DF * NaN = NaN
    assert np.isnan(result["dni"])  # (NaN - NaN) / cos(45 degrees) = NaN


def test_erbs_irradiance_closure():
    ghi = np.array([-10.0, 0.0, 100.0, 500.0, 900.0, 50.0, 20.0])
    zenith = np.array([30.0, 0.0, 15.0, 45.0, 60.0, 87.0, 95.0])
    result = erbs(ghi, zenith, 1)

    reconstructed_ghi = (
        result["dni"] * np.cos(np.deg2rad(zenith)) + result["dhi"]
    )  # Rearranging DNI = (GHI - DHI) / cos(Z) gives GHI = DNI*cos(Z) + DHI.

    np.testing.assert_allclose(reconstructed_ghi, ghi, rtol=1e-12, atol=1e-12)
