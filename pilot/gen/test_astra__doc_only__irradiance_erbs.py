# generated: astra / doc-only / irradiance.erbs
import numpy as np
import pytest

from pvlib.irradiance import erbs


def _extraterrestrial_dni(doy):
    # Spencer's Earth-Sun distance correction, with solar constant 1366.1 W/m².
    b = 2 * np.pi * (np.asarray(doy) - 1) / 365
    return 1366.1 * (
        1.00011
        + 0.034221 * np.cos(b)
        + 0.00128 * np.sin(b)
        + 0.000719 * np.cos(2 * b)
        + 0.000077 * np.sin(2 * b)
    )


@pytest.mark.parametrize(
    "kt, expected_df",
    [
        (0.00, 1.0000),  # DF = 1 - 0.09 * 0.00
        (0.10, 0.9910),  # DF = 1 - 0.09 * 0.10
        (0.20, 0.9820),  # DF = 1 - 0.09 * 0.20
        (0.22, 0.9802),  # DF = 1 - 0.09 * 0.22
        (
            0.23,
            # DF = 0.9511 - 0.1604 Kt + 4.388 Kt² - 16.638 Kt³ + 12.336 Kt⁴
            0.9511 - 0.1604 * 0.23 + 4.388 * 0.23**2
            - 16.638 * 0.23**3 + 12.336 * 0.23**4,
        ),
        (
            0.40,
            0.9511 - 0.1604 * 0.40 + 4.388 * 0.40**2
            - 16.638 * 0.40**3 + 12.336 * 0.40**4,  # Erbs polynomial at Kt = 0.40
        ),
        (
            0.50,
            0.9511 - 0.1604 * 0.50 + 4.388 * 0.50**2
            - 16.638 * 0.50**3 + 12.336 * 0.50**4,  # Erbs polynomial at Kt = 0.50
        ),
        (
            0.79,
            0.9511 - 0.1604 * 0.79 + 4.388 * 0.79**2
            - 16.638 * 0.79**3 + 12.336 * 0.79**4,  # Erbs polynomial at Kt = 0.79
        ),
        (
            0.80,
            0.9511 - 0.1604 * 0.80 + 4.388 * 0.80**2
            - 16.638 * 0.80**3 + 12.336 * 0.80**4,  # Polynomial includes Kt = 0.80
        ),
        (0.81, 0.165),  # DF = 0.165 for Kt > 0.80
        (0.95, 0.165),  # DF = 0.165 for Kt > 0.80
    ],
)
def test_erbs_diffuse_fraction_regimes(kt, expected_df):
    doy = 1
    zenith = 0.0
    # At day 1, B = 0 and cos(Z) = 1.
    i0 = 1366.1 * (1.00011 + 0.034221 + 0.000719)
    ghi = kt * i0  # GHI = Kt * I0 * cos(0°)

    result = erbs(ghi, zenith, doy)

    expected_kt = kt  # Kt = (Kt * I0) / I0
    expected_dhi = expected_df * ghi  # DHI = DF * GHI
    expected_dni = ghi - expected_dhi  # DNI = (GHI - DHI) / cos(0°)

    assert result["kt"] == pytest.approx(expected_kt, abs=1e-12)
    assert result["dhi"] == pytest.approx(expected_dhi, abs=1e-9)
    assert result["dni"] == pytest.approx(expected_dni, abs=1e-9)


@pytest.mark.parametrize("doy", [1, 80, 172, 266, 355, 366])
@pytest.mark.parametrize("zenith", [0.0, 30.0, 60.0, 75.0])
def test_erbs_day_and_zenith_dependence(doy, zenith):
    cos_z = np.cos(np.deg2rad(zenith))
    i0 = _extraterrestrial_dni(doy)
    ghi = 0.5 * i0 * cos_z  # GHI = 0.5 * extraterrestrial horizontal irradiance

    result = erbs(ghi, zenith, doy)

    expected_kt = 0.5  # Kt = (0.5 * I0 * cos(Z)) / (I0 * cos(Z))
    expected_df = (
        0.9511 - 0.1604 * 0.5 + 4.388 * 0.5**2
        - 16.638 * 0.5**3 + 12.336 * 0.5**4
    )  # Erbs polynomial at Kt = 0.5
    expected_dhi = expected_df * ghi  # DHI = DF * GHI
    expected_dni = (ghi - expected_dhi) / cos_z  # DNI = (GHI - DHI) / cos(Z)

    assert result["kt"] == pytest.approx(expected_kt, abs=1e-12)
    assert result["dhi"] == pytest.approx(expected_dhi, abs=1e-9)
    assert result["dni"] == pytest.approx(expected_dni, abs=1e-9)


def test_erbs_zero_irradiance():
    zenith = np.array([0.0, 45.0, 86.0, 87.0, 89.0, 100.0])
    ghi = np.zeros_like(zenith)

    result = erbs(ghi, zenith, 172)

    expected_kt = np.zeros_like(ghi)  # Kt = 0 / (I0 * max(cos(Z), 0.065))
    expected_dhi = np.zeros_like(ghi)  # DHI = (1 - 0.09 * 0) * 0
    expected_dni = np.zeros_like(ghi)  # DNI = (0 - 0) / cos(Z), or 0 above cutoff

    np.testing.assert_array_equal(result["kt"], expected_kt)
    np.testing.assert_array_equal(result["dhi"], expected_dhi)
    np.testing.assert_array_equal(result["dni"], expected_dni)


def test_erbs_default_min_cos_zenith():
    doy = 172
    zenith = 86.5
    cos_z = np.cos(np.deg2rad(zenith))
    i0 = _extraterrestrial_dni(doy)
    ghi = 0.2 * i0 * 0.065  # cos(86.5°) < 0.065, so the Kt denominator uses 0.065

    result = erbs(ghi, zenith, doy)

    expected_kt = 0.2  # Kt = (0.2 * I0 * 0.065) / (I0 * 0.065)
    expected_df = 0.982  # DF = 1 - 0.09 * 0.2
    expected_dhi = 0.982 * ghi  # DHI = DF * GHI
    expected_dni = (1 - expected_df) * ghi / cos_z  # DNI uses the actual cos(Z)

    assert result["kt"] == pytest.approx(expected_kt, abs=1e-12)
    assert result["dhi"] == pytest.approx(expected_dhi, abs=1e-9)
    assert result["dni"] == pytest.approx(expected_dni, abs=1e-9)


@pytest.mark.parametrize("min_cos_zenith", [0.05, 0.1, 0.2, 0.5])
def test_erbs_custom_min_cos_zenith(min_cos_zenith):
    doy = 100
    zenith = 85.0
    cos_z = np.cos(np.deg2rad(zenith))
    i0 = _extraterrestrial_dni(doy)
    ghi = 10.0

    result = erbs(ghi, zenith, doy, min_cos_zenith=min_cos_zenith)

    expected_kt = 10.0 / (i0 * max(cos_z, min_cos_zenith))  # Kt = GHI / I0h
    expected_df = 1 - 0.09 * expected_kt  # All selected Kt values are below 0.22
    expected_dhi = expected_df * 10.0  # DHI = DF * 10
    expected_dni = (10.0 - expected_dhi) / cos_z  # DNI = (10 - DHI) / cos(85°)

    assert result["kt"] == pytest.approx(expected_kt, abs=1e-12)
    assert result["dhi"] == pytest.approx(expected_dhi, abs=1e-9)
    assert result["dni"] == pytest.approx(expected_dni, abs=1e-9)


@pytest.mark.parametrize(
    "zenith, max_zenith",
    [
        (86.99, 87.0),
        (87.0, 87.0),
        (87.01, 87.0),
        (89.0, 87.0),
        (90.0, 87.0),
        (95.0, 87.0),
        (59.99, 60.0),
        (60.0, 60.0),
        (60.01, 60.0),
        (88.0, 89.0),
    ],
)
def test_erbs_max_zenith_cutoff(zenith, max_zenith):
    doy = 180
    cos_z = np.cos(np.deg2rad(zenith))
    i0 = _extraterrestrial_dni(doy)
    ghi = 0.1 * i0 * max(cos_z, 0.065)  # Choose GHI to give Kt = 0.1

    result = erbs(ghi, zenith, doy, max_zenith=max_zenith)

    expected_kt = 0.1  # Kt = GHI / (I0 * max(cos(Z), 0.065))
    if zenith > max_zenith:
        expected_dni = 0.0  # DNI = 0 above the specified zenith cutoff
        expected_dhi = ghi  # DHI = GHI - 0 * cos(Z)
    else:
        expected_dhi = 0.991 * ghi  # DHI = (1 - 0.09 * 0.1) * GHI
        expected_dni = (ghi - expected_dhi) / cos_z  # DNI = (GHI - DHI) / cos(Z)

    assert result["kt"] == pytest.approx(expected_kt, abs=1e-12)
    assert result["dhi"] == pytest.approx(expected_dhi, abs=1e-9)
    assert result["dni"] == pytest.approx(expected_dni, abs=1e-9)


def test_erbs_default_max_zenith():
    doy = 80
    zenith = np.array([87.0, 87.01, 89.0, 95.0])
    i0 = _extraterrestrial_dni(doy)
    ghi = np.full(zenith.shape, 0.1 * i0 * 0.065)

    result = erbs(ghi, zenith, doy)

    expected_kt = np.full(zenith.shape, 0.1)  # Kt = GHI / (I0 * 0.065)
    expected_dhi = ghi.copy()  # Above 87°, DHI = GHI - 0 * cos(Z)
    expected_dhi[0] = 0.991 * ghi[0]  # At 87°, DF = 1 - 0.09 * 0.1
    expected_dni = np.zeros_like(ghi)  # DNI = 0 for Z > 87°
    expected_dni[0] = (
        (ghi[0] - expected_dhi[0]) / np.cos(np.deg2rad(87.0))
    )  # At 87°, DNI = (GHI - DHI) / cos(87°)

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=0, atol=1e-9)


def test_erbs_vectorized_mixed_regimes():
    doy = np.array([1, 60, 120, 180, 240, 300, 365])
    zenith = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 86.5])
    cos_z = np.cos(np.deg2rad(zenith))
    i0 = _extraterrestrial_dni(doy)
    expected_kt = np.array([0.0, 0.1, 0.2, 0.4, 0.6, 0.85, 0.95])
    ghi = expected_kt * i0 * np.maximum(cos_z, 0.065)  # GHI = Kt * I0h

    result = erbs(ghi, zenith, doy)

    expected_df = np.array([
        1.0,  # DF = 1 - 0.09 * 0
        0.991,  # DF = 1 - 0.09 * 0.1
        0.982,  # DF = 1 - 0.09 * 0.2
        0.9511 - 0.1604 * 0.4 + 4.388 * 0.4**2
        - 16.638 * 0.4**3 + 12.336 * 0.4**4,  # Erbs polynomial at Kt = 0.4
        0.9511 - 0.1604 * 0.6 + 4.388 * 0.6**2
        - 16.638 * 0.6**3 + 12.336 * 0.6**4,  # Erbs polynomial at Kt = 0.6
        0.165,  # DF = 0.165 for Kt = 0.85 > 0.80
        0.165,  # DF = 0.165 for Kt = 0.95 > 0.80
    ])
    expected_dhi = expected_df * ghi  # DHI = DF * GHI elementwise
    expected_dni = (ghi - expected_dhi) / cos_z  # DNI = (GHI - DHI) / cos(Z)

    assert set(result.keys()) == {"dni", "dhi", "kt"}
    for key in ("dni", "dhi", "kt"):
        assert np.shape(result[key]) == ghi.shape

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=0, atol=1e-9)
