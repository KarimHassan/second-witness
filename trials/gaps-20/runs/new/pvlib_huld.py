import numpy as np
import pytest

from pvlib.pvarray import huld

K = (-2.0, -3.0, -0.5, 0.1, 0.05, 0.01)
PDC0 = 100.0
E = np.e

# PVGIS documentation / Huld et al. 2011 coefficients k' (normalized by pdc0)
PVGIS5 = {
    'cSi': (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005),
    'CIS': (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001),
    'CdTe': (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006),
}


def test_reference_conditions_custom_k():
    # G'=1, ln=0, T'=0: P = 1 * 100 = 100
    assert huld(1000.0, 25.0, PDC0, k=K) == pytest.approx(100.0)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
def test_reference_conditions_default_k(cell_type, k_version):
    # G'=1, T'=0: every k term vanishes, P = pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0)


@pytest.mark.parametrize('index, term', [
    (0, 2.0),    # ln(G') = 2
    (1, 4.0),    # ln(G')^2 = 4
    (2, 10.0),   # T' = 35 - 25 = 10
    (3, 20.0),   # T' ln(G') = 10 * 2
    (4, 40.0),   # T' ln(G')^2 = 10 * 4
    (5, 100.0),  # T'^2 = 100
])
def test_each_coefficient_multiplies_its_term(index, term):
    k = [0.0] * 6
    k[index] = 1.0
    # G' = e^2, P = e^2 * (100 + term)
    result = huld(1000.0 * E**2, 35.0, PDC0, k=tuple(k))
    assert result == pytest.approx(E**2 * (100.0 + term))


def test_temperature_only():
    # G'=1, T'=10: 100 + (-0.5)(10) + 0.01(100) = 96
    assert huld(1000.0, 35.0, PDC0, k=K) == pytest.approx(96.0)


def test_high_irradiance_hot():
    # G'=e, ln=1, T'=10: e*(100 - 2 - 3 - 5 + 1 + 0.5 + 1) = 92.5e
    assert huld(1000.0 * E, 35.0, PDC0, k=K) == pytest.approx(92.5 * E)


def test_low_irradiance_cold():
    # G'=1/e, ln=-1, T'=-10: (100 + 2 - 3 + 5 + 1 - 0.5 + 1)/e = 105.5/e
    assert huld(1000.0 / E, 15.0, PDC0, k=K) == pytest.approx(105.5 / E)


def test_half_irradiance_natural_log():
    # G'=0.5, ln=-0.693147180560, ln^2=0.480453013918
    # 0.5*(100 + 1.386294361120 - 1.441359041755) = 49.972467659682
    assert huld(500.0, 25.0, PDC0, k=K) == pytest.approx(49.972467659682)


@pytest.mark.parametrize('cell_type, factor', [
    # 1 - k1 + k2 + 10*k3 - 10*k4 + 10*k5 + 100*k6
    # 1+.017237-.040465-.04702-.00149+.0017+.0005 = 0.930462
    ('cSi', 0.930462),
    # 1+.005554-.038724-.03723+.00905-.01256+.0001 = 0.92619
    ('CIS', 0.92619),
    # 1+.046689-.072844-.02262-.00276+.00159-.0006 = 0.949455
    ('CdTe', 0.949455),
])
def test_pvgis5_default_coefficients(cell_type, factor):
    # G'=1/e, T'=10: P = 200 * factor / e
    result = huld(1000.0 / E, 35.0, 200.0, cell_type=cell_type)
    assert result == pytest.approx(200.0 * factor / E, rel=1e-9)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_default_k_equals_pdc0_times_k_prime(cell_type):
    # k = pdc0 * k', pdc0 = 300
    k = tuple(300.0 * v for v in PVGIS5[cell_type])
    g = np.array([200.0, 600.0, 1100.0])
    t = np.array([5.0, 40.0, 65.0])
    np.testing.assert_allclose(
        huld(g, t, 300.0, cell_type=cell_type, k_version='pvgis5'),
        huld(g, t, 300.0, k=k), rtol=1e-9)


def test_default_k_version_is_pvgis5():
    implicit = huld(400.0, 50.0, 200.0, cell_type='cSi')
    explicit = huld(400.0, 50.0, 200.0, cell_type='cSi', k_version='pvgis5')
    assert implicit == pytest.approx(explicit)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
def test_default_k_power_proportional_to_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P(300 W) = 3 * P(100 W)
    small = huld(400.0, 50.0, 100.0, cell_type=cell_type, k_version=k_version)
    large = huld(400.0, 50.0, 300.0, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(3.0 * small)


def test_explicit_k_overrides_cell_type():
    # G'=1, T'=10: 96, as in test_temperature_only
    result = huld(1000.0, 35.0, PDC0, k=K, cell_type='CdTe')
    assert result == pytest.approx(96.0)


def test_array_input():
    g = np.array([1000.0, 1000.0 * E, 1000.0 / E])
    t = np.array([35.0, 35.0, 15.0])
    # values derived in the scalar tests above
    expected = np.array([96.0, 92.5 * E, 105.5 / E])
    np.testing.assert_allclose(huld(g, t, PDC0, k=K), expected, rtol=1e-9)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, PDC0)


# LOOKS WRONG: the Notes give the negative-power region as "G' < 20 W/m^2", but I would expect "G_poa_eff < 20 W/m^2" (or G' < 0.02), because G' is the dimensionless ratio G/1000.
