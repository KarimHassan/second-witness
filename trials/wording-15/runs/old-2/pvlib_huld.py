import numpy as np
import pytest

from pvlib.pvarray import huld


K = (-4.0, -3.0, -0.8, 0.1, 0.05, -0.002)
PDC0 = 200.0


def test_reference_conditions_return_pdc0_with_explicit_k():
    # G' = 1, ln(G') = 0, T' = 0: P = 1 * 200 = 200
    assert huld(1000.0, 25.0, PDC0, k=K) == pytest.approx(200.0)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_reference_conditions_return_pdc0_with_default_k(cell_type, k_version):
    # G' = 1, T' = 0: every k term vanishes, so P = pdc0 = 200
    result = huld(1000.0, 25.0, PDC0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(200.0)


def test_irradiance_terms_only():
    # G' = 0.5, L = ln(0.5) = -0.69314718056, L^2 = 0.48045301392
    # 0.5 * (200 - 4*L - 3*L^2)
    # = 0.5 * (200 + 2.77258872224 - 1.44135904176) = 100.66561484024
    assert huld(500.0, 25.0, PDC0, k=K) == pytest.approx(100.66561484024)


def test_temperature_terms_only():
    # G' = 1, T' = 20: 200 - 0.8*20 - 0.002*400 = 183.2
    assert huld(1000.0, 45.0, PDC0, k=K) == pytest.approx(183.2)


def test_all_terms_combined():
    # G' = 0.5, T' = 20, L = -0.69314718056
    # 0.5 * (200 + 2.77258872224 - 1.44135904176 - 16
    #        - 1.38629436112 + 0.48045301392 - 0.8) = 91.81269416664
    assert huld(500.0, 45.0, PDC0, k=K) == pytest.approx(91.81269416664)


def test_natural_log_and_negative_temperature_difference():
    # G' = 1/e, ln(G') = -1, T' = -10
    # inside = 200 + 4 - 3 + 8 + 1 - 0.5 - 0.2 = 209.3
    # P = 209.3 / e
    result = huld(1000.0 / np.e, 15.0, PDC0, k=K)
    assert result == pytest.approx(209.3 / np.e)


def test_irradiance_above_reference():
    # G' = e, ln(G') = 1, T' = 0: e * (200 - 4 - 3) = 193 * e
    result = huld(1000.0 * np.e, 25.0, PDC0, k=K)
    assert result == pytest.approx(193.0 * np.e)


@pytest.mark.parametrize("cell_type, expected", [
    # G' = 0.5, T' = 20, P = 0.5 * 200 * (1 + sum of k' terms)
    # cSi: 100 * (1 + 0.011947777951 - 0.019441531208 - 0.09404
    #             - 0.002065578598 + 0.001633540247 + 0.002)
    ("cSi", 90.0034208392),
    # CIS: 100 * (1 + 0.003849739441 - 0.018605062511 - 0.07446
    #             + 0.012545963968 - 0.012068979710 + 0.0004)
    ("CIS", 91.1661661188),
    # CdTe: 100 * (1 + 0.032362348713 - 0.034998119346 - 0.04524
    #              - 0.003826172437 + 0.001527840584 - 0.0024)
    ("CdTe", 94.7425897514),
])
def test_pvgis5_default_coefficients(cell_type, expected):
    result = huld(500.0, 45.0, PDC0, cell_type=cell_type, k_version="pvgis5")
    assert result == pytest.approx(expected, rel=1e-9)


def test_default_k_version_is_pvgis5():
    # same cSi case as above: 90.0034208392
    result = huld(500.0, 45.0, PDC0, cell_type="cSi")
    assert result == pytest.approx(90.0034208392, rel=1e-9)


@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_scale_with_pdc0(k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 300 * P(1)
    unit = huld(500.0, 45.0, 1.0, cell_type="cSi", k_version=k_version)
    scaled = huld(500.0, 45.0, 300.0, cell_type="cSi", k_version=k_version)
    assert scaled == pytest.approx(300.0 * unit)


def test_explicit_k_takes_precedence_over_cell_type():
    # same as the all-terms case: 91.81269416664
    result = huld(500.0, 45.0, PDC0, k=K, cell_type="CdTe")
    assert result == pytest.approx(91.81269416664)


def test_array_inputs():
    # (1000, 25) -> 200; (500, 25) -> 100.66561484024
    # (1000, 45) -> 183.2; (500, 45) -> 91.81269416664
    irradiance = np.array([1000.0, 500.0, 1000.0, 500.0])
    temperature = np.array([25.0, 25.0, 45.0, 45.0])
    expected = np.array([200.0, 100.66561484024, 183.2, 91.81269416664])
    result = huld(irradiance, temperature, PDC0, k=K)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, PDC0)


# LOOKS WRONG: the Notes say power may be negative for "G' < 20 W/m^2", but I would expect "G_poa_eff < 20 W/m^2" (G' < 0.02), because G' = G/1000 is dimensionless.
