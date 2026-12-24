import numpy as np
import pytest

from pvlib.pvarray import huld

K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def test_explicit_k_reference_conditions_returns_pdc0():
    # G' = 1, log(G') = 0, T' = 0 -> P = pdc0 = 100
    assert huld(1000.0, 25.0, 100.0, k=K) == pytest.approx(100.0)


def test_explicit_k_temperature_terms_only():
    # G' = 1, T' = 10: 100 + 3*10 + 6*100 = 730
    assert huld(1000.0, 35.0, 100.0, k=K) == pytest.approx(730.0)


def test_explicit_k_irradiance_terms_only():
    # G' = e, natural log = 1, T' = 0: e * (100 + 1 + 2) = 103e
    assert huld(1000.0 * np.e, 25.0, 100.0, k=K) == pytest.approx(103.0 * np.e)


def test_explicit_k_all_terms_positive_log():
    # G' = e, L = 1, T' = 2: e * (100+1+2+6+8+10+24) = 151e
    assert huld(1000.0 * np.e, 27.0, 100.0, k=K) == pytest.approx(151.0 * np.e)


def test_explicit_k_all_terms_negative_log():
    # G' = 1/e, L = -1, T' = 2: (100-1+2+6-8+10+24)/e = 133/e
    assert huld(1000.0 / np.e, 27.0, 100.0, k=K) == pytest.approx(133.0 / np.e)


def test_explicit_k_negative_temperature_difference():
    # G' = e^2, L = 2, T' = -3: e^2 * (100+2+8-9-24-60+54) = 71e^2
    result = huld(1000.0 * np.e**2, 22.0, 100.0, k=K)
    assert result == pytest.approx(71.0 * np.e**2)


def test_explicit_k_is_not_scaled_by_pdc0():
    # G' = 1, T' = 1, k3 = -2: 250 - 2 = 248
    k = (0.0, 0.0, -2.0, 0.0, 0.0, 0.0)
    assert huld(1000.0, 26.0, 250.0, k=k) == pytest.approx(248.0)


def test_zero_k_is_linear_in_irradiance():
    # G' = 0.4: 0.4 * 300 = 120
    assert huld(400.0, 60.0, 300.0, k=(0, 0, 0, 0, 0, 0)) == pytest.approx(120.0)


def test_array_inputs():
    irradiance = np.array([1000.0, 1000.0 * np.e, 1000.0 / np.e])
    temp = np.array([35.0, 27.0, 27.0])
    # values as derived above: 730, 151e, 133/e
    expected = np.array([730.0, 151.0 * np.e, 133.0 / np.e])
    result = huld(irradiance, temp, 100.0, k=K)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_cell_type_reference_conditions_returns_pdc0(cell_type, k_version):
    # G' = 1, T' = 0 -> every k term vanishes -> pdc0
    result = huld(1000.0, 25.0, 200.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(200.0)


@pytest.mark.parametrize("cell_type, expected", [
    # G' = 1, T' = 10: 200 * (1 + 10*k3' + 100*k6')
    ("cSi", 190.696),   # 200 * (1 - 0.04702 + 0.0005)
    ("CIS", 192.574),   # 200 * (1 - 0.03723 + 0.0001)
    ("CdTe", 195.356),  # 200 * (1 - 0.02262 - 0.0006)
])
def test_pvgis5_temperature_coefficients(cell_type, expected):
    result = huld(1000.0, 35.0, 200.0, cell_type=cell_type,
                  k_version="pvgis5")
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("cell_type, factor", [
    # L = -1, T' = 0: 1 - k1' + k2'
    ("cSi", 0.976772),  # 1 + 0.017237 - 0.040465
    ("CIS", 0.966830),  # 1 + 0.005554 - 0.038724
    ("CdTe", 0.973845),  # 1 + 0.046689 - 0.072844
])
def test_pvgis5_low_irradiance_coefficients(cell_type, factor):
    # P = (1/e) * 200 * factor
    result = huld(1000.0 / np.e, 25.0, 200.0, cell_type=cell_type,
                  k_version="pvgis5")
    assert result == pytest.approx(200.0 * factor / np.e)


@pytest.mark.parametrize("cell_type, factor", [
    # L = 1, T' = 10: 1 + k1' + k2' + 10*(k3' + k4' + k5') + 100*k6'
    ("cSi", 0.898968),  # 1 - 0.057702 - 0.04383 + 0.0005
    ("CIS", 0.896982),  # 1 - 0.044278 - 0.05884 + 0.0001
    ("CdTe", 0.861597),  # 1 - 0.119533 - 0.01827 - 0.0006
])
def test_pvgis5_all_coefficients_default_version(cell_type, factor):
    # P = e * 200 * factor; k_version defaults to pvgis5
    result = huld(1000.0 * np.e, 35.0, 200.0, cell_type=cell_type)
    assert result == pytest.approx(200.0 * factor * np.e)


def test_explicit_k_takes_precedence_over_cell_type():
    # G' = 1, T' = 10: 730 from the supplied k
    result = huld(1000.0, 35.0, 100.0, k=K, cell_type="cSi")
    assert result == pytest.approx(730.0)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", I would expect "G_poa_eff < 20 W/m^2" or "G' < 0.02", because G' = G_poa_eff/1000 is dimensionless.
# LOOKS WRONG: the equations write "log", I would expect "ln" (natural logarithm) as in the Huld model, because "log" can be read as base 10.

# WORDING: "If ``'pvgis6'`` values are from [2]_", should be "If ``'pvgis6'``, values are from [2]_".
# WORDING: "temp_mod: numeric", should be "temp_mod : numeric".
