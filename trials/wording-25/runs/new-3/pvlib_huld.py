import numpy as np
import pytest

from pvlib.pvarray import huld

# PVGIS 5 coefficients k' (Huld et al. 2011 / PVGIS documentation), k1..k6
PVGIS5 = {
    'cSi': (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005),
    'CIS': (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001),
    'CdTe': (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006),
}

K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


@pytest.mark.parametrize('index, expected', [
    # G' = 0.5, T' = 10, L = ln(0.5) = -0.69314718056, L^2 = 0.48045301392
    (0, 49.65342640972),    # 0.5 * (100 + L)
    (1, 50.24022650696),    # 0.5 * (100 + L^2)
    (2, 55.0),              # 0.5 * (100 + 10)
    (3, 46.53426409720),    # 0.5 * (100 + 10 * L)
    (4, 52.40226506959),    # 0.5 * (100 + 10 * L^2)
    (5, 100.0),             # 0.5 * (100 + 10^2)
])
def test_each_coefficient_multiplies_its_own_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(500.0, 35.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-10)


def test_all_terms_together():
    # G' = 1/e, ln G' = -1, T' = 2
    # (1000 - 1 + 2 + 3*2 - 4*2 + 5*2 + 6*4) / e = 1033 / e
    result = huld(1000.0 / np.e, 27.0, 1000.0, k=K)
    assert result == pytest.approx(1033.0 / np.e, rel=1e-10)


def test_temperature_below_reference():
    # G' = 1/e, ln G' = -1, T' = -10
    # (1000 - 1 + 2 - 30 + 40 - 50 + 600) / e = 1561 / e
    result = huld(1000.0 / np.e, 15.0, 1000.0, k=K)
    assert result == pytest.approx(1561.0 / np.e, rel=1e-10)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
def test_reference_conditions_give_pdc0(cell_type, k_version):
    # G' = 1, ln G' = 0, T' = 0, so P = 1 * pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0, rel=1e-12)


@pytest.mark.parametrize('cell_type, expected', [
    # G' = 1/e, T' = 0: P = 100 * (1 - k1 + k2) / e
    ('cSi', 97.6772 / np.e),    # 1 + 0.017237 - 0.040465 = 0.976772
    ('CIS', 96.6830 / np.e),    # 1 + 0.005554 - 0.038724 = 0.966830
    ('CdTe', 97.3845 / np.e),   # 1 + 0.046689 - 0.072844 = 0.973845
])
def test_pvgis5_irradiance_coefficients(cell_type, expected):
    result = huld(1000.0 / np.e, 25.0, 100.0, cell_type=cell_type)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('cell_type, expected', [
    # G' = 1, T' = 10: P = 100 * (1 + 10*k3 + 100*k6)
    ('cSi', 95.348),    # 1 - 0.04702 + 0.0005 = 0.95348
    ('CIS', 96.287),    # 1 - 0.03723 + 0.0001 = 0.96287
    ('CdTe', 97.678),   # 1 - 0.02262 - 0.0006 = 0.97678
])
def test_pvgis5_temperature_coefficients(cell_type, expected):
    result = huld(1000.0, 35.0, 100.0, cell_type=cell_type)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('cell_type, expected', [
    # G' = 1/e, T' = 10:
    # P = 100 * (1 - k1 + k2 + 10*k3 - 10*k4 + 10*k5 + 100*k6) / e
    # 0.976772 - 0.04702 - 0.00149 + 0.00170 + 0.0005 = 0.930462
    ('cSi', 93.0462 / np.e),
    # 0.966830 - 0.03723 + 0.00905 - 0.01256 + 0.0001 = 0.926190
    ('CIS', 92.6190 / np.e),
    # 0.973845 - 0.02262 - 0.00276 + 0.00159 - 0.0006 = 0.949455
    ('CdTe', 94.9455 / np.e),
])
def test_pvgis5_all_coefficients(cell_type, expected):
    result = huld(1000.0 / np.e, 35.0, 100.0, cell_type=cell_type,
                  k_version='pvgis5')
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_default_version_is_pvgis5(cell_type):
    default = huld(600.0, 40.0, 100.0, cell_type=cell_type)
    explicit = huld(600.0, 40.0, 100.0, cell_type=cell_type,
                    k_version='pvgis5')
    assert default == pytest.approx(explicit, rel=1e-12)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 3 * P(100)
    small = huld(400.0, 50.0, 100.0, cell_type=cell_type, k_version=k_version)
    large = huld(400.0, 50.0, 300.0, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(3.0 * small, rel=1e-10)


def test_explicit_k_takes_precedence_over_cell_type():
    # same arithmetic as test_all_terms_together: 1033 / e
    result = huld(1000.0 / np.e, 27.0, 1000.0, k=K, cell_type='cSi',
                  k_version='pvgis6')
    assert result == pytest.approx(1033.0 / np.e, rel=1e-10)


def test_low_irradiance_is_negative_and_not_clipped():
    # G' = 0.001, T' = 0, L = ln(0.001) = -6.907755
    # 0.001 * 100 * (1 - 0.017237*L - 0.040465*L^2), about -0.0812
    log_g = np.log(0.001)
    k = PVGIS5['cSi']
    expected = 0.1 * (1 + k[0] * log_g + k[1] * log_g**2)
    result = huld(1.0, 25.0, 100.0, cell_type='cSi')
    assert result < 0
    assert result == pytest.approx(expected, rel=1e-9)


def test_array_inputs():
    irradiance = np.array([1000.0, 1000.0 / np.e])
    temperature = np.array([25.0, 27.0])
    # first: G' = 1, T' = 0, so 1000; second: 1033 / e
    expected = np.array([1000.0, 1033.0 / np.e])
    result = huld(irradiance, temperature, 1000.0, k=K)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", but it should be G < 20 W/m^2 (or G' < 0.02), because G' = G/1000 is dimensionless.
# LOOKS WRONG: the equations are written with "log" and no base, but I would expect "ln" as in the Huld model, because a base-10 reading gives different power.

# WORDING: "If 'pvgis6' values are from [2]_" is missing a comma, and should read "If 'pvgis6', values are from [2]_".
