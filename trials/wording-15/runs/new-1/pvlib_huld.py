import numpy as np
import pytest

from pvlib.pvarray import huld

# log is the natural logarithm, as in Huld et al. (2011).
# For G = 500 W/m^2: G' = 0.5, L = ln(0.5) = -0.693147180560,
# L^2 = 0.480453013918

K = (-2.0, -5.0, -0.5, 0.1, 0.2, 0.01)


def test_reference_conditions_return_pdc0_with_explicit_k():
    # G' = 1, log(G') = 0, T' = 0, so P = 1 * pdc0 = 100
    assert huld(1000.0, 25.0, 100.0, k=K) == pytest.approx(100.0, rel=1e-12)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_reference_conditions_return_pdc0_with_cell_type(cell_type, k_version):
    # G' = 1 and T' = 0, so every k term vanishes and P = pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0, rel=1e-12)


def test_all_terms_with_explicit_k():
    # T' = 10
    # k1*L = 1.386294361120; k2*L^2 = -2.402265069591
    # k3*T' = -5; k4*T'*L = -0.693147180560
    # k5*T'*L^2 = 0.960906027836; k6*T'^2 = 1
    # P = 0.5 * (100 + 1.386294361120 - 2.402265069591 - 5
    #            - 0.693147180560 + 0.960906027836 + 1)
    #   = 0.5 * 95.251788138805 = 47.625894069403
    result = huld(500.0, 35.0, 100.0, k=K)
    assert result == pytest.approx(47.625894069403, rel=1e-10)


def test_low_irradiance_at_reference_temperature():
    # T' = 0
    # P = 0.5 * (100 + 1.386294361120 - 2.402265069591)
    #   = 0.5 * 98.984029291529 = 49.492014645765
    result = huld(500.0, 25.0, 100.0, k=K)
    assert result == pytest.approx(49.492014645765, rel=1e-10)


def test_temperature_above_reference_at_1000():
    # T' = 10: P = 100 + (-0.5)*10 + 0.01*100 = 96
    assert huld(1000.0, 35.0, 100.0, k=K) == pytest.approx(96.0, rel=1e-12)


def test_temperature_below_reference_at_1000():
    # T' = -10: P = 100 + (-0.5)*(-10) + 0.01*100 = 106
    assert huld(1000.0, 15.0, 100.0, k=K) == pytest.approx(106.0, rel=1e-12)


def test_irradiance_above_reference():
    # G' = 2, L = 0.693147180560, T' = 0
    # P = 2 * (100 - 2*0.693147180560 - 5*0.480453013918)
    #   = 2 * 96.211440569290 = 192.422881138579
    result = huld(2000.0, 25.0, 100.0, k=K)
    assert result == pytest.approx(192.422881138579, rel=1e-10)


def test_zero_coefficients_give_linear_model():
    # P = G' * pdc0 = 0.3 * 400 = 120
    result = huld(300.0, 60.0, 400.0, k=(0, 0, 0, 0, 0, 0))
    assert result == pytest.approx(120.0, rel=1e-12)


def test_pvgis5_csi_coefficients():
    # k' = (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005)
    # 1 + 0.011947777950 - 0.019441531208 - 0.04702 - 0.001032789299
    #   + 0.000816770124 + 0.0005 = 0.945770227567
    # P = 0.5 * 200 * 0.945770227567 = 94.5770227567
    result = huld(500.0, 35.0, 200.0, cell_type="cSi")
    assert result == pytest.approx(94.5770227567, rel=1e-9)


def test_pvgis5_cis_coefficients():
    # k' = (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001)
    # 1 + 0.003849739441 - 0.018605062511 - 0.03723 + 0.006272981984
    #   - 0.006034489855 + 0.0001 = 0.948353169059
    # P = 0.5 * 200 * 0.948353169059 = 94.8353169059
    result = huld(500.0, 35.0, 200.0, cell_type="CIS")
    assert result == pytest.approx(94.8353169059, rel=1e-9)


def test_pvgis5_cdte_coefficients():
    # k' = (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006)
    # 1 + 0.032362348713 - 0.034998119346 - 0.02262 - 0.001913086218
    #   + 0.000763920292 - 0.0006 = 0.972995063441
    # P = 0.5 * 200 * 0.972995063441 = 97.2995063441
    result = huld(500.0, 35.0, 200.0, cell_type="CdTe")
    assert result == pytest.approx(97.2995063441, rel=1e-9)


def test_default_k_version_is_pvgis5():
    default = huld(500.0, 35.0, 200.0, cell_type="cSi")
    explicit = huld(500.0, 35.0, 200.0, cell_type="cSi", k_version="pvgis5")
    assert default == pytest.approx(explicit, rel=1e-12)


@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_scale_with_pdc0(k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 3 * P(100)
    small = huld(400.0, 45.0, 100.0, cell_type="cSi", k_version=k_version)
    large = huld(400.0, 45.0, 300.0, cell_type="cSi", k_version=k_version)
    assert large == pytest.approx(3 * small, rel=1e-12)


def test_explicit_k_takes_precedence_over_cell_type():
    # same as test_all_terms_with_explicit_k: 47.625894069403
    result = huld(500.0, 35.0, 100.0, k=K, cell_type="CdTe")
    assert result == pytest.approx(47.625894069403, rel=1e-10)


def test_array_inputs():
    # values from the scalar cases above: 47.625894069403, 96, 106
    g = np.array([500.0, 1000.0, 1000.0])
    t = np.array([35.0, 35.0, 15.0])
    result = huld(g, t, 100.0, k=K)
    np.testing.assert_allclose(result, [47.625894069403, 96.0, 106.0],
                               rtol=1e-10)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# WORDING: "G' < 20 W/m^2" gives units to the dimensionless G', and should read "G_{poa eff} < 20 W/m^2" (that is, G' < 0.02).
