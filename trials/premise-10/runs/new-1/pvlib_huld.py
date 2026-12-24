import numpy as np
import pytest

from pvlib.pvarray import huld

# PVGIS 5 coefficients k' from the PVGIS documentation / Huld et al. (2011)
K_PVGIS5 = {
    'cSi': (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005),
    'CIS': (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001),
    'CdTe': (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006),
}


def expected_default(g, t, pdc0, cell_type):
    # G' * pdc0 * (1 + k1 lnG' + k2 ln^2G' + k3 T' + k4 T' lnG'
    #              + k5 T' ln^2G' + k6 T'^2), since k = pdc0 * k'
    k1, k2, k3, k4, k5, k6 = K_PVGIS5[cell_type]
    gp = g / 1000.0
    tp = t - 25.0
    lg = np.log(gp)
    return gp * pdc0 * (1 + k1 * lg + k2 * lg**2 + k3 * tp + k4 * tp * lg
                        + k5 * tp * lg**2 + k6 * tp**2)


def test_custom_k_log_equals_one():
    # G' = e, ln = 1, T' = 2
    # sum = 100 + 1 + 2 + 3*2 + 4*2 + 5*2 + 6*4 = 151, P = 151*e
    result = huld(1000 * np.e, 27, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(151 * np.e)


def test_custom_k_log_equals_minus_one():
    # G' = 1/e, ln = -1, T' = 2
    # sum = 100 - 1 + 2 + 6 - 8 + 10 + 24 = 133, P = 133/e
    result = huld(1000 / np.e, 27, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(133 / np.e)


def test_custom_k_negative_temperature_difference():
    # G' = e, ln = 1, T' = -10
    # sum = 100 + 1 + 2 - 30 - 40 - 50 + 600 = 583, P = 583*e
    result = huld(1000 * np.e, 15, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(583 * np.e)


@pytest.mark.parametrize('index, expected', [
    # G' = 0.5, T' = 10, pdc0 = 200, one coefficient equal to 1
    (0, 0.5 * (200 + np.log(0.5))),          # 0.5*(200 - 0.693147)
    (1, 0.5 * (200 + np.log(0.5)**2)),       # 0.5*(200 + 0.480453)
    (2, 105.0),                              # 0.5*(200 + 10)
    (3, 0.5 * (200 + 10 * np.log(0.5))),     # 0.5*(200 - 6.931472)
    (4, 0.5 * (200 + 10 * np.log(0.5)**2)),  # 0.5*(200 + 4.804530)
    (5, 150.0),                              # 0.5*(200 + 100)
])
def test_each_coefficient_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    assert huld(500, 35, 200, k=tuple(k)) == pytest.approx(expected)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
def test_reference_conditions_return_pdc0(cell_type, k_version):
    # G' = 1, ln = 0, T' = 0, so P = pdc0
    result = huld(1000, 25, 250, cell_type=cell_type, k_version=k_version)
    assert result == pytest.approx(250)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
@pytest.mark.parametrize('g, t', [(800, 45), (200, 10), (1100, 60)])
def test_pvgis5_default_coefficients(cell_type, g, t):
    result = huld(g, t, 250, cell_type=cell_type, k_version='pvgis5')
    assert result == pytest.approx(expected_default(g, t, 250, cell_type))


def test_default_k_version_is_pvgis5():
    result = huld(600, 40, 300, cell_type='cSi')
    assert result == pytest.approx(expected_default(600, 40, 300, 'cSi'))


def test_explicit_k_takes_precedence_over_cell_type():
    # all k zero: P = G' * pdc0 = 0.5 * 200 = 100
    result = huld(500, 40, 200, k=(0, 0, 0, 0, 0, 0), cell_type='cSi')
    assert result == pytest.approx(100.0)


def test_cdte_very_low_irradiance_is_negative():
    # G' = 0.01, ln = -4.605170, T' = 0
    # 0.01*100*(1 + 0.215011 - 1.544854) = -0.329843
    result = huld(10, 25, 100, cell_type='CdTe')
    assert result == pytest.approx(-0.329843, abs=1e-5)


def test_array_inputs():
    g = np.array([1000.0, 500.0])
    t = np.array([25.0, 35.0])
    # k3 = 1 only: [1*(200 + 0), 0.5*(200 + 10)] = [200, 105]
    result = huld(g, t, 200, k=(0, 0, 1, 0, 0, 0))
    np.testing.assert_allclose(result, [200.0, 105.0])


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000, 25, 100)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", I would expect "G < 20 W/m^2" or "G' < 0.02", because G' is defined as G/1000 and is dimensionless.
