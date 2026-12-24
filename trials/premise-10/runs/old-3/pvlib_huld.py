import numpy as np
import pytest

from pvlib.pvarray import huld

# "log" is taken as the natural logarithm, as in Huld et al. (2011).
K = (-2.0, -3.0, -0.5, 0.1, 0.05, 0.001)
CELL_TYPES = ['cSi', 'CIS', 'CdTe']
VERSIONS = ['pvgis5', 'pvgis6']


def test_all_terms_combined():
    # G' = 0.5, T' = 10, L = ln(0.5) = -0.69314718056, L^2 = 0.48045301392
    # k1*L = 1.38629436112
    # k2*L^2 = -1.44135904176
    # k3*T' = -5
    # k4*T'*L = -0.69314718056
    # k5*T'*L^2 = 0.24022650696
    # k6*T'^2 = 0.1
    # P = 0.5 * (100 + sum of terms) = 0.5 * 94.59201464576 = 47.29600732288
    result = huld(500.0, 35.0, 100.0, k=K)
    assert result == pytest.approx(47.29600732288, rel=1e-9)


@pytest.mark.parametrize('k, expected', [
    # G' = 2, T' = 10, L = ln 2 = 0.69314718056, L^2 = 0.48045301392
    # 2 * (100 + 10*L) = 213.862943611
    ((10, 0, 0, 0, 0, 0), 213.862943611),
    # 2 * (100 + 10*L^2) = 209.609060278
    ((0, 10, 0, 0, 0, 0), 209.609060278),
    # 2 * (100 + 1*10) = 220
    ((0, 0, 1, 0, 0, 0), 220.0),
    # 2 * (100 + 2*10*L) = 227.725887222
    ((0, 0, 0, 2, 0, 0), 227.725887222),
    # 2 * (100 + 3*10*L^2) = 228.827180835
    ((0, 0, 0, 0, 3, 0), 228.827180835),
    # 2 * (100 + 0.3*10^2) = 260
    ((0, 0, 0, 0, 0, 0.3), 260.0),
])
def test_each_coefficient_multiplies_its_term(k, expected):
    result = huld(2000.0, 35.0, 100.0, k=k)
    assert result == pytest.approx(expected, rel=1e-9)


def test_temperature_below_reference():
    # G' = 1 so log terms vanish; T' = 5 - 25 = -20
    # P = 100 + (-0.5)*(-20) + 0.01*400 = 114
    result = huld(1000.0, 5.0, 100.0, k=(7, 8, -0.5, 9, 10, 0.01))
    assert result == pytest.approx(114.0, rel=1e-9)


def test_zero_coefficients_scale_with_irradiance():
    # P = G' * pdc0 = 0.2 * 250 = 50
    result = huld(200.0, 60.0, 250.0, k=(0, 0, 0, 0, 0, 0))
    assert result == pytest.approx(50.0, rel=1e-9)


def test_reference_conditions_with_explicit_k():
    # G' = 1, T' = 0, so every k term vanishes: P = pdc0 = 320
    assert huld(1000.0, 25.0, 320.0, k=K) == pytest.approx(320.0)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
@pytest.mark.parametrize('k_version', VERSIONS)
def test_reference_conditions_with_cell_type(cell_type, k_version):
    # G' = 1, T' = 0: P = pdc0 = 320
    result = huld(1000.0, 25.0, 320.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(320.0)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
@pytest.mark.parametrize('k_version', VERSIONS)
def test_default_coefficients_are_proportional_to_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P = G' * pdc0 * (...): P(300) = 3 * P(100)
    small = huld(400.0, 45.0, 100.0, cell_type=cell_type, k_version=k_version)
    large = huld(400.0, 45.0, 300.0, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(3 * small, rel=1e-9)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
def test_default_version_is_pvgis5(cell_type):
    default = huld(400.0, 45.0, 100.0, cell_type=cell_type)
    pvgis5 = huld(400.0, 45.0, 100.0, cell_type=cell_type, k_version='pvgis5')
    assert default == pytest.approx(pvgis5, rel=1e-12)


def test_explicit_k_takes_precedence_over_cell_type():
    # same arithmetic as test_all_terms_combined: 47.29600732288
    result = huld(500.0, 35.0, 100.0, k=K, cell_type='CdTe',
                  k_version='pvgis6')
    assert result == pytest.approx(47.29600732288, rel=1e-9)


def test_array_inputs():
    # first: G' = 1, T' = 0 -> 100
    # second: G' = 0.5, T' = 10 -> 47.29600732288
    result = huld(np.array([1000.0, 500.0]), np.array([25.0, 35.0]),
                  100.0, k=K)
    np.testing.assert_allclose(result, [100.0, 47.29600732288], rtol=1e-9)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", I would expect "G_poa_eff < 20 W/m^2" (or G' < 0.02), because G' is defined as G/1000 and is dimensionless.
