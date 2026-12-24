# generated: astra / informed / erbs-closure
import numpy as np
import pytest

from pvlib.irradiance import erbs


# Spencer extraterrestrial irradiance on day 1, when the day angle is zero.
# E0 = 1366.1 * (1.00011 + 0.034221*cos(0) + 0.00128*sin(0)
#                + 0.000719*cos(0) + 0.000077*sin(0)).
E0 = 1366.1 * (1.00011 + 0.034221 + 0.000719)


@pytest.mark.parametrize(
    "kt, expected_df",
    [
        (0.0, 1.0),  # DF = 1 - 0.09*0 = 1.
        (0.1, 0.991),  # DF = 1 - 0.09*0.1 = 0.991.
        (0.22, 0.9802),  # DF = 1 - 0.09*0.22 = 0.9802.
        # DF = 0.9511 - 0.1604*0.5 + 4.388*0.5**2
        #      - 16.638*0.5**3 + 12.336*0.5**4 = 0.65915.
        (0.5, 0.65915),
        # DF = 0.9511 - 0.1604*0.8 + 4.388*0.8**2
        #      - 16.638*0.8**3 + 12.336*0.8**4 = 0.1652696.
        (0.8, 0.1652696),
        (0.9, 0.165),  # DF = 0.165 for Kt > 0.8.
        (1.0, 0.165),  # DF = 0.165 for Kt > 0.8.
    ],
)
def test_erbs_diffuse_fraction_and_direct_irradiance(kt, expected_df):
    ghi = kt * E0  # GHI = Kt * E0 * cos(0 degrees).
    result = erbs(ghi, 0, 1)

    expected_kt = kt  # Kt = GHI / (E0 * 1).
    expected_dhi = expected_df * ghi  # DHI = DF * GHI.
    expected_dni = ghi - expected_dhi  # DNI = (GHI - DHI) / 1.

    assert set(result) == {"dni", "dhi", "kt"}
    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dhi"] == pytest.approx(expected_dhi)
    assert result["dni"] == pytest.approx(expected_dni)


def test_erbs_nonzero_zenith():
    ghi = 0.25 * E0  # GHI = 0.5 * E0 * cos(60 degrees).
    result = erbs(ghi, 60, 1)

    expected_kt = 0.5  # Kt = (0.25 * E0) / (0.5 * E0).
    # DF = 0.9511 - 0.1604*0.5 + 4.388*0.5**2
    #      - 16.638*0.5**3 + 12.336*0.5**4 = 0.65915.
    expected_dhi = 0.65915 * ghi  # DHI = 0.65915 * GHI.
    expected_dni = 0.6817 * ghi  # DNI = (1 - 0.65915) * GHI / 0.5.

    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dhi"] == pytest.approx(expected_dhi)
    assert result["dni"] == pytest.approx(expected_dni)


def test_erbs_irradiance_closure():
    ghi = np.array([50.0, 250.0, 500.0, 800.0, 1000.0])
    zenith = np.array([75.0, 60.0, 45.0, 30.0, 0.0])
    result = erbs(ghi, zenith, 1)

    # Rearranging DNI = (GHI - DHI) / cos(Z) gives
    # GHI = DHI + DNI * cos(Z).
    reconstructed_ghi = (
        result["dhi"] + result["dni"] * np.cos(np.deg2rad(zenith))
    )
    np.testing.assert_allclose(reconstructed_ghi, ghi, rtol=1e-12, atol=1e-12)


def test_erbs_clearness_index_upper_limit():
    ghi = 1.2 * E0
    result = erbs(ghi, 0, 1)

    expected_kt = 1.0  # Kt = min(1.2 * E0 / E0, 1).
    expected_dhi = 0.165 * ghi  # DF = 0.165 because Kt > 0.8.
    expected_dni = 0.835 * ghi  # DNI = (1 - 0.165) * GHI / 1.

    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dhi"] == pytest.approx(expected_dhi)
    assert result["dni"] == pytest.approx(expected_dni)


@pytest.mark.parametrize(
    "ghi",
    [0.0, -10.0, -100.0],
)
def test_erbs_nonpositive_irradiance(ghi):
    result = erbs(ghi, 45, 1)

    expected_kt = 0.0  # Kt = max(0, GHI / (E0 * cos(45 degrees))).
    expected_dhi = ghi  # DF = 1 - 0.09*0 = 1, so DHI = GHI.
    expected_dni = 0.0  # DNI = (GHI - GHI) / cos(45 degrees).

    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dhi"] == pytest.approx(expected_dhi)
    assert result["dni"] == pytest.approx(expected_dni)


@pytest.mark.parametrize("zenith", [87.1, 89.0, 90.0, 100.0])
def test_erbs_above_default_max_zenith(zenith):
    ghi = 0.5 * E0 * 0.065
    result = erbs(ghi, zenith, 1)

    expected_kt = 0.5  # Kt = (0.5 * E0 * 0.065) / (E0 * 0.065).
    expected_dni = 0.0  # DNI = 0 because Z > 87 degrees.
    expected_dhi = ghi  # DHI = GHI - 0 * cos(Z).

    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dni"] == pytest.approx(expected_dni)
    assert result["dhi"] == pytest.approx(expected_dhi)


def test_erbs_at_default_max_zenith():
    ghi = 0.9 * E0 * 0.065
    result = erbs(ghi, 87, 1)

    expected_kt = 0.9  # Kt = GHI / (E0 * max(cos(87 degrees), 0.065)).
    expected_dhi = 0.165 * ghi  # DF = 0.165 because Kt > 0.8.
    # Z = 87 is allowed. Only the Kt calculation uses the cosine floor.
    expected_dni = 0.835 * ghi / np.cos(np.deg2rad(87))  # (GHI - DHI) / cos(Z).

    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dhi"] == pytest.approx(expected_dhi)
    assert result["dni"] == pytest.approx(expected_dni)


def test_erbs_custom_min_cos_zenith():
    ghi = 0.08 * E0
    result = erbs(ghi, 60, 1, min_cos_zenith=0.8)

    expected_kt = 0.1  # Kt = (0.08 * E0) / (E0 * max(0.5, 0.8)).
    expected_dhi = 0.991 * ghi  # DHI = (1 - 0.09*0.1) * GHI.
    expected_dni = 0.018 * ghi  # DNI = (1 - 0.991) * GHI / 0.5.

    assert result["kt"] == pytest.approx(expected_kt)
    assert result["dhi"] == pytest.approx(expected_dhi)
    assert result["dni"] == pytest.approx(expected_dni)


def test_erbs_custom_max_zenith():
    ghi = np.array([0.45 * E0, 0.45 * E0])
    zenith = np.array([60.0, 61.0])
    result = erbs(ghi, zenith, 1, max_zenith=60)

    expected_kt = np.array([
        0.9,  # Kt = 0.45 * E0 / (E0 * 0.5).
        0.45 / np.cos(np.deg2rad(61)),  # Kt = GHI / (E0 * cos(61 degrees)).
    ])
    expected_dhi = np.array([
        0.165 * ghi[0],  # DF = 0.165 because Kt > 0.8.
        ghi[1],  # DHI = GHI - 0 * cos(61 degrees).
    ])
    expected_dni = np.array([
        1.67 * ghi[0],  # DNI = (1 - 0.165) * GHI / 0.5.
        0.0,  # DNI = 0 because 61 > max_zenith.
    ])

    np.testing.assert_allclose(result["kt"], expected_kt)
    np.testing.assert_allclose(result["dhi"], expected_dhi)
    np.testing.assert_allclose(result["dni"], expected_dni)


def test_erbs_array_of_days_and_irradiances():
    days = np.array([1, 91, 182, 274, 365])
    # Spencer day angle B = 2*pi*(day_of_year - 1)/365.
    angle = 2 * np.pi * (days - 1) / 365
    # Extraterrestrial normal irradiance = solar constant * distance factor.
    extra = 1366.1 * (
        1.00011
        + 0.034221 * np.cos(angle)
        + 0.00128 * np.sin(angle)
        + 0.000719 * np.cos(2 * angle)
        + 0.000077 * np.sin(2 * angle)
    )
    zenith = np.array([0.0, 30.0, 45.0, 60.0, 75.0])
    cos_z = np.cos(np.deg2rad(zenith))
    # GHI = Kt * extraterrestrial normal irradiance * cos(Z).
    expected_kt = np.array([0.1, 0.5, 0.9, 0.5, 0.1])
    ghi = expected_kt * extra * cos_z

    result = erbs(ghi, zenith, days)

    expected_df = np.array([
        0.991,  # 1 - 0.09*0.1.
        0.65915,  # 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.771.
        0.165,  # Constant diffuse fraction for Kt > 0.8.
        0.65915,  # 0.9511 - 0.0802 + 1.097 - 2.07975 + 0.771.
        0.991,  # 1 - 0.09*0.1.
    ])
    expected_dhi = expected_df * ghi  # DHI = DF * GHI.
    expected_dni = (1 - expected_df) * ghi / cos_z  # DNI = (GHI - DHI) / cos(Z).

    np.testing.assert_allclose(result["kt"], expected_kt, rtol=1e-12)
    np.testing.assert_allclose(result["dhi"], expected_dhi, rtol=1e-12)
    np.testing.assert_allclose(result["dni"], expected_dni, rtol=1e-12)
