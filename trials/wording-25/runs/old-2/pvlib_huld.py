import numpy as np
import pytest

from pvlib.pvarray import huld

# Distinct coefficients, so that swapped terms change the result.
K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
PDC0 = 200.0

# Published PVGIS 5 / Huld et al. (2011) normalized coefficients k'
K_PVGIS5 = {
    'cSi': (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005),
    'CIS': (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001),
    'CdTe': (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006),
}


def test_reference_conditions_return_pdc0():
    # G'=1, log(G')=0, T'=0: P = pdc0 = 200
    assert huld(1000.0, 25.0, PDC0, k=K) == pytest.approx(200.0)


def test_temperature_above_reference():
    # G'=1, T'=10: 200 + 3*10 + 6*100 = 830
    assert huld(1000.0, 35.0, PDC0, k=K) == pytest.approx(830.0)


def test_temperature_below_reference():
    # G'=1, T'=-10: 200 - 3*10 + 6*100 = 770
    assert huld(1000.0, 15.0, PDC0, k=K) == pytest.approx(770.0)


def test_all_terms_with_log_equal_one():
    # G'=e, log=1, T'=10: e*(200 + 1 + 2 + 30 + 40 + 50 + 600) = 923*e
    result = huld(1000.0 * np.e, 35.0, PDC0, k=K)
    assert result == pytest.approx(923.0 * np.e)


def test_all_terms_with_log_equal_minus_one():
    # G'=1/e, log=-1, T'=10: (200 - 1 + 2 + 30 - 40 + 50 + 600)/e = 841/e
    result = huld(1000.0 / np.e, 35.0, PDC0, k=K)
    assert result == pytest.approx(841.0 / np.e)


@pytest.mark.parametrize('index, expected', [
    # G'=e^2, log=2, T'=10, pdc0=200; one nonzero coefficient equal to 1
    (0, 202.0),  # 200 + 2
    (1, 204.0),  # 200 + 2^2
    (2, 210.0),  # 200 + 10
    (3, 220.0),  # 200 + 10*2
    (4, 240.0),  # 200 + 10*2^2
    (5, 300.0),  # 200 + 10^2
])
def test_each_coefficient_multiplies_its_own_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(1000.0 * np.e**2, 35.0, PDC0, k=tuple(k))
    assert result == pytest.approx(expected * np.e**2)


def test_array_inputs_are_elementwise():
    irradiance = np.array([1000.0, 1000.0, 1000.0 * np.e])
    temperature = np.array([25.0, 35.0, 35.0])
    # 200; 830; 923*e (see the scalar cases above)
    expected = np.array([200.0, 830.0, 923.0 * np.e])
    result = huld(irradiance, temperature, PDC0, k=K)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize('cell_type, expected', [
    # G'=1, T'=10: 100*(1 + 10*k3' + 100*k6')
    ('cSi', 95.348),   # 100*(1 - 0.04702 + 0.0005)
    ('CIS', 96.287),   # 100*(1 - 0.03723 + 0.0001)
    ('CdTe', 97.678),  # 100*(1 - 0.02262 - 0.0006)
])
def test_default_temperature_coefficients(cell_type, expected):
    result = huld(1000.0, 35.0, 100.0, cell_type=cell_type)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_default_coefficients_all_terms(cell_type):
    # k = pdc0*k', G'=0.5, T'=20
    k1, k2, k3, k4, k5, k6 = K_PVGIS5[cell_type]
    log_g = np.log(0.5)
    expected = 0.5 * 300.0 * (
        1 + k1 * log_g + k2 * log_g**2 + k3 * 20 + k4 * 20 * log_g
        + k5 * 20 * log_g**2 + k6 * 400)
    result = huld(500.0, 45.0, 300.0, cell_type=cell_type)
    assert result == pytest.approx(expected)


def test_default_k_version_is_pvgis5():
    default = huld(500.0, 45.0, 300.0, cell_type='cSi')
    explicit = huld(500.0, 45.0, 300.0, cell_type='cSi', k_version='pvgis5')
    assert default == pytest.approx(explicit)


@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_defaults_reference_power_and_scaling(cell_type, k_version):
    # At reference conditions P = pdc0
    stc = huld(1000.0, 25.0, 250.0, cell_type=cell_type, k_version=k_version)
    assert stc == pytest.approx(250.0)
    # k = pdc0*k', so doubling pdc0 doubles the power
    small = huld(400.0, 50.0, 100.0, cell_type=cell_type, k_version=k_version)
    large = huld(400.0, 50.0, 200.0, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(2 * small)


def test_low_irradiance_power_is_not_clipped():
    # G'=0.001, log=-6.907755, log^2=47.717083, T'=0
    # 100*0.001*(1 + 0.119070 - 1.930872) = -0.081180
    result = huld(1.0, 25.0, 100.0, cell_type='cSi')
    assert result == pytest.approx(-0.081180, abs=1e-5)


def test_explicit_k_takes_precedence_over_cell_type():
    # k is given, so cell_type is not used: 830
    result = huld(1000.0, 35.0, PDC0, k=K, cell_type='cSi')
    assert result == pytest.approx(830.0)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, PDC0)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", I would expect "G_poa_eff < 20 W/m^2" (or G' < 0.02), because G' is defined as G_poa_eff/1000 and is dimensionless.
