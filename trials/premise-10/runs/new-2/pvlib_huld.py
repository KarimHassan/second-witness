import numpy as np
import pytest

from pvlib.pvarray import huld

# Shorthand used in the comments below:
#   G' = G / 1000, T' = Tmod - 25, L = ln(G')
# "log" is taken as the natural logarithm, as in Huld et al. (2011).
# Default pvgis5 coefficients k' are those in the PVGIS documentation:
#   cSi : -0.017237, -0.040465, -0.004702,  0.000149,  0.000170,  0.000005
#   CIS : -0.005554, -0.038724, -0.003723, -0.000905, -0.001256,  0.000001
#   CdTe: -0.046689, -0.072844, -0.002262,  0.000276,  0.000159, -0.000006

CELL_TYPES = ['cSi', 'CIS', 'CdTe']


def test_zero_coefficients_give_linear_irradiance_scaling():
    result = huld(500.0, 60.0, 200.0, k=(0, 0, 0, 0, 0, 0))
    # G' * pdc0 = 0.5 * 200 = 100
    assert result == pytest.approx(100.0, rel=1e-9)


@pytest.mark.parametrize('index, expected', [
    # G' = 0.2, T' = -10, L = -1.609437912434, L^2 = 2.590290393980
    (0, 19.678112417513),  # 0.2 * (100 + L)          = 0.2 * 98.390562087566
    (1, 20.518058078796),  # 0.2 * (100 + L^2)        = 0.2 * 102.590290393980
    (2, 18.0),             # 0.2 * (100 + T')         = 0.2 * 90
    (3, 23.218875824868),  # 0.2 * (100 + T' * L)     = 0.2 * 116.094379124341
    (4, 14.819419212040),  # 0.2 * (100 + T' * L^2)   = 0.2 * 74.097096060198
    (5, 40.0),             # 0.2 * (100 + T'^2)       = 0.2 * 200
])
def test_each_coefficient_multiplies_its_documented_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(200.0, 15.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-9)


def test_all_terms_together_with_explicit_k():
    result = huld(500.0, 35.0, 100.0, k=(1, 2, 3, 4, 5, 6))
    # G' = 0.5, T' = 10, L = -0.693147180560, L^2 = 0.480453013918
    # 100 - 0.693147180560 + 0.960906027836 + 30 - 27.725887222398
    #     + 24.022650695910 + 600 = 726.564522320788
    # times 0.5 = 363.282261160394
    assert result == pytest.approx(363.282261160394, rel=1e-9)


@pytest.mark.parametrize('cell_type, expected', [
    # G' = 0.2, T' = 20, pdc0 = 100, so P = 20 * (1 + sum of k' terms)
    # 1 + 0.027741881297 - 0.104816100792 - 0.09404 - 0.004796124979
    #   + 0.008806987340 + 0.002 = 0.834896642866
    ('cSi', 16.697932857320),
    # 1 + 0.008938818165 - 0.100306405216 - 0.07446 + 0.029130826215
    #   - 0.065068094697 + 0.0004 = 0.798635144467
    ('CIS', 15.972702889340),
    # 1 + 0.075143046694 - 0.188687113459 - 0.04524 - 0.008884097277
    #   + 0.008237123453 - 0.0024 = 0.838168959411
    ('CdTe', 16.763379188220),
])
def test_pvgis5_default_coefficients(cell_type, expected):
    result = huld(200.0, 45.0, 100.0, cell_type=cell_type,
                  k_version='pvgis5')
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('cell_type', CELL_TYPES)
def test_default_k_version_is_pvgis5(cell_type):
    default = huld(200.0, 45.0, 100.0, cell_type=cell_type)
    explicit = huld(200.0, 45.0, 100.0, cell_type=cell_type,
                    k_version='pvgis5')
    assert default == pytest.approx(explicit, rel=1e-12)


@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
@pytest.mark.parametrize('cell_type', CELL_TYPES)
def test_reference_conditions_return_pdc0(cell_type, k_version):
    result = huld(1000.0, 25.0, 300.0, cell_type=cell_type,
                  k_version=k_version)
    # G' = 1, L = 0, T' = 0, so P = pdc0 = 300
    assert result == pytest.approx(300.0, rel=1e-9)


@pytest.mark.parametrize('k_version', ['pvgis5', 'pvgis6'])
@pytest.mark.parametrize('cell_type', CELL_TYPES)
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    small = huld(400.0, 50.0, 1.0, cell_type=cell_type, k_version=k_version)
    large = huld(400.0, 50.0, 250.0, cell_type=cell_type,
                 k_version=k_version)
    # k = pdc0 * k', so P is proportional to pdc0
    assert large == pytest.approx(250.0 * small, rel=1e-9)


def test_explicit_k_is_not_rescaled_by_pdc0():
    result = huld(200.0, 35.0, 250.0, k=(0, 0, -1.0, 0, 0, 0))
    # 0.2 * (250 - 1 * 10) = 48
    assert result == pytest.approx(48.0, rel=1e-9)


def test_explicit_k_takes_precedence_over_cell_type():
    result = huld(200.0, 35.0, 250.0, k=(0, 0, -1.0, 0, 0, 0),
                  cell_type='cSi')
    # cell_type is only used when k is not given: 0.2 * (250 - 10) = 48
    assert result == pytest.approx(48.0, rel=1e-9)


def test_array_inputs_are_evaluated_elementwise():
    irradiance = np.array([1000.0, 500.0, 200.0])
    temperature = np.array([25.0, 35.0, 15.0])
    result = huld(irradiance, temperature, 100.0, k=(0, 0, 1.0, 0, 0, 0))
    # 1.0 * (100 + 0) = 100
    # 0.5 * (100 + 10) = 55
    # 0.2 * (100 - 10) = 18
    np.testing.assert_allclose(result, [100.0, 55.0, 18.0], rtol=1e-9)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes give the low-irradiance limit as G' < 20 W/m^2, but I would expect G < 20 W/m^2 (or G' < 0.02), because G' = G/1000 is dimensionless.
