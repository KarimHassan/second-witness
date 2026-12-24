import numpy as np
import pytest

from pvlib.pvarray import huld


K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


@pytest.mark.parametrize("temp, expected", [
    (25.0, 100.0),  # G'=1, T'=0: 1*(100) = 100
    (35.0, 730.0),  # T'=10: 100 + 3*10 + 6*10**2 = 730
    (15.0, 670.0),  # T'=-10: 100 - 3*10 + 6*(-10)**2 = 670
])
def test_reference_irradiance(temp, expected):
    assert huld(1000.0, temp, 100.0, k=K) == pytest.approx(expected)


def test_all_terms_combined():
    # G'=0.5, T'=10, L=ln(0.5)=-0.69314718, L^2=0.48045301
    # 0.5*(100 + L + 2L^2 + 30 + 40L + 50L^2 + 600)
    # = 0.5*(730 + 41L + 52L^2) = 363.282261
    assert huld(500.0, 35.0, 100.0, k=K) == pytest.approx(363.282261, rel=1e-7)


@pytest.mark.parametrize("index, expected", [
    # G'=0.2, T'=20, L=ln(0.2)=-1.60943791, L^2=2.59029039
    (0, 19.678112418),  # 0.2*(100 + L)
    (1, 20.518058079),  # 0.2*(100 + L^2)
    (2, 24.0),          # 0.2*(100 + 20)
    (3, 13.562248350),  # 0.2*(100 + 20*L)
    (4, 30.361161576),  # 0.2*(100 + 20*L^2)
    (5, 100.0),         # 0.2*(100 + 20^2)
])
def test_each_coefficient_multiplies_its_own_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(200.0, 45.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-9)


def test_irradiance_above_reference():
    # G'=1.2, T'=0, L=ln(1.2)=0.18232156, L^2=0.03324115
    # 1.2*(100 + L + 2L^2) = 1.2*100.24880386 = 120.298565
    assert huld(1200.0, 25.0, 100.0, k=K) == pytest.approx(120.298565, rel=1e-7)


def test_zero_coefficients_scale_linearly_with_irradiance():
    # P = G'*pdc0: 0.1*250=25, 0.8*250=200, 1.1*250=275
    result = huld(np.array([100.0, 800.0, 1100.0]), 60.0, 250.0, k=(0,) * 6)
    np.testing.assert_allclose(result, [25.0, 200.0, 275.0])


def test_array_inputs():
    irradiance = np.array([1000.0, 500.0, 1000.0])
    temp = np.array([25.0, 35.0, 15.0])
    # values derived in the tests above: 100, 363.282261, 670
    result = huld(irradiance, temp, 100.0, k=K)
    np.testing.assert_allclose(result, [100.0, 363.282261, 670.0], rel=1e-7)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_defaults_give_pdc0_at_reference_conditions(cell_type, k_version):
    # G'=1 and T'=0 remove every k term: P = pdc0 = 200
    result = huld(1000.0, 25.0, 200.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(200.0)


@pytest.mark.parametrize("cell_type, expected", [
    # PVGIS 5 k' (Huld et al. 2011); G'=0.5, T'=20, pdc0=200
    # P = 0.5*200*(1 + k1 L + k2 L^2 + 20 k3 + 20 k4 L + 20 k5 L^2 + 400 k6)
    # L=ln(0.5)=-0.693147181, L^2=0.480453014
    # cSi: k'=(-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005)
    # 100*(1+.011947778-.019441531-.09404-.002065579+.001633540+.002)
    ("cSi", 90.003421),
    # CIS: k'=(-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001)
    # 100*(1+.003849739-.018605063-.07446+.012545964-.012068980+.0004)
    ("CIS", 91.166166),
    # CdTe: k'=(-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006)
    # 100*(1+.032362349-.034998119-.04524-.003826172+.001527841-.0024)
    ("CdTe", 94.742590),
])
def test_pvgis5_default_coefficients(cell_type, expected):
    result = huld(500.0, 45.0, 200.0, cell_type=cell_type, k_version="pvgis5")
    assert result == pytest.approx(expected, rel=1e-6)


def test_default_k_version_is_pvgis5():
    # same cSi case as above: 90.003421
    result = huld(500.0, 45.0, 200.0, cell_type="cSi")
    assert result == pytest.approx(90.003421, rel=1e-6)


def test_explicit_k_takes_precedence_over_cell_type():
    # all-zero k: P = 0.5*200 = 100
    result = huld(500.0, 45.0, 200.0, k=(0,) * 6, cell_type="cSi")
    assert result == pytest.approx(100.0)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# WORDING: "G' < 20 W/m^2" gives units to the dimensionless G', and should read "G_poa eff < 20 W/m^2" (that is, G' < 0.02).
