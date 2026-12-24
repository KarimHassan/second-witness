import numpy as np
import pytest

from pvlib.pvarray import huld

K = (-1.0, -2.0, -0.5, 0.1, 0.05, -0.01)
CELL_TYPES = ['cSi', 'CIS', 'CdTe']
VERSIONS = ['pvgis5', 'pvgis6']


def test_reference_conditions_with_explicit_k():
    # G' = 1, T' = 0: 1 * (100 + 0) = 100
    assert huld(1000.0, 25.0, 100.0, k=K) == pytest.approx(100.0)


@pytest.mark.parametrize('temp_mod, expected', [
    # T' = 10: 100 - 0.5*10 - 0.01*100 = 94
    (35.0, 94.0),
    # T' = -10: 100 - 0.5*(-10) - 0.01*100 = 104
    (15.0, 104.0),
])
def test_temperature_terms_at_reference_irradiance(temp_mod, expected):
    assert huld(1000.0, temp_mod, 100.0, k=K) == pytest.approx(expected)


def test_half_irradiance_at_reference_temperature():
    # L = ln(0.5) = -0.6931471805599453, L^2 = 0.4804530139182014
    # 0.5 * (100 - 1*L - 2*L^2)
    # = 0.5 * (100 + 0.6931471805599453 - 0.9609060278364028)
    # = 49.86612057636177
    result = huld(500.0, 25.0, 100.0, k=K)
    assert result == pytest.approx(49.86612057636177)


def test_all_terms_together():
    # G' = 0.2, L = -1.6094379124341003, L^2 = 2.5902903939802346, T' = 20
    # k1*L = 1.6094379124341003
    # k2*L^2 = -5.180580787960469
    # k3*T' = -10
    # k4*T'*L = -3.2188758248682006
    # k5*T'*L^2 = 2.5902903939802346
    # k6*T'^2 = -4
    # 0.2 * (100 + sum) = 0.2 * 81.80027169358567 = 16.360054338717134
    result = huld(200.0, 45.0, 100.0, k=K)
    assert result == pytest.approx(16.360054338717134)


@pytest.mark.parametrize('index, expected', [
    # G' = 0.1, L = -2.302585092994046, L^2 = 5.301898110478399, T' = 10
    # 0.1 * (100 + L)
    (0, 9.769741490700595),
    # 0.1 * (100 + L^2)
    (1, 10.53018981104784),
    # 0.1 * (100 + 10)
    (2, 11.0),
    # 0.1 * (100 + 10*L)
    (3, 7.697414907005954),
    # 0.1 * (100 + 10*L^2)
    (4, 15.301898110478399),
    # 0.1 * (100 + 10^2)
    (5, 20.0),
])
def test_each_coefficient_multiplies_its_own_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(100.0, 35.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected)


def test_explicit_k_is_not_rescaled_by_pdc0():
    # T' = 10, G' = 1: 200 - 0.5*10 - 0.01*100 = 194
    assert huld(1000.0, 35.0, 200.0, k=K) == pytest.approx(194.0)


def test_array_inputs():
    irradiance = np.array([1000.0, 1000.0, 500.0])
    temperature = np.array([25.0, 35.0, 25.0])
    # values derived in the scalar tests above
    expected = np.array([100.0, 94.0, 49.86612057636177])
    result = huld(irradiance, temperature, 100.0, k=K)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
@pytest.mark.parametrize('k_version', VERSIONS)
def test_reference_conditions_with_default_k(cell_type, k_version):
    # G' = 1, T' = 0: every k term vanishes, so P = pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
@pytest.mark.parametrize('k_version', VERSIONS)
def test_default_k_scales_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P = G' * pdc0 * (1 + ...) is proportional to pdc0
    irradiance = np.array([200.0, 600.0, 1100.0])
    temperature = np.array([10.0, 40.0, 60.0])
    small = huld(irradiance, temperature, 1.0, cell_type=cell_type,
                 k_version=k_version)
    large = huld(irradiance, temperature, 300.0, cell_type=cell_type,
                 k_version=k_version)
    np.testing.assert_allclose(large, 300.0 * small)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
def test_default_k_version_is_pvgis5(cell_type):
    default = huld(300.0, 50.0, 100.0, cell_type=cell_type)
    explicit = huld(300.0, 50.0, 100.0, cell_type=cell_type,
                    k_version='pvgis5')
    assert default == pytest.approx(explicit)


def test_explicit_k_takes_precedence_over_cell_type():
    # T' = 10, G' = 1: 100 - 5 - 1 = 94
    result = huld(1000.0, 35.0, 100.0, k=K, cell_type='cSi')
    assert result == pytest.approx(94.0)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes say P may be negative for "G' < 20 W/m^2", I would expect "G_poa_eff < 20 W/m^2" (G' < 0.02), because G' is defined as the dimensionless ratio G_poa_eff/1000.
