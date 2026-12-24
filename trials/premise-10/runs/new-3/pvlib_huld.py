import numpy as np
import pytest

from pvlib.pvarray import huld


# log is the natural logarithm, as in Huld et al. (2011)
# G' = 0.5 gives ln(G') = -0.69314718056 and ln^2(G') = 0.48045301392


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_reference_conditions_return_pdc0(cell_type, k_version):
    # G' = 1, T' = 0: every k term vanishes, so P = 1 * pdc0 = 300
    result = huld(1000.0, 25.0, 300.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(300.0)


def test_explicit_k_all_terms():
    # G' = 0.5, T' = 10, L = ln(0.5)
    # pdc0         = 100
    # 1*L          = -0.69314718056
    # 2*L^2        =  0.96090602784
    # 3*10         =  30
    # 4*10*L       = -27.7258872224
    # 5*10*L^2     =  24.022650696
    # 6*10^2       =  600
    # sum = 726.56452232088; times 0.5 = 363.28226116044
    result = huld(500.0, 35.0, 100.0, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(363.28226116044, rel=1e-9)


def test_explicit_k_below_reference_temperature():
    # G' = 0.2, T' = -10, L = -1.60943791243, L^2 = 2.59029039398
    # pdc0                = 250
    # -2*L                =  3.21887582487
    # -3*L^2              = -7.77087118194
    # -0.5*(-10)          =  5
    # 0.1*(-10)*L         =  1.60943791243
    # 0.05*(-10)*L^2      = -1.29514519699
    # -0.01*100           = -1
    # sum = 249.76229735837; times 0.2 = 49.95245947167
    k = (-2.0, -3.0, -0.5, 0.1, 0.05, -0.01)
    result = huld(200.0, 15.0, 250.0, k=k)
    assert result == pytest.approx(49.95245947167, rel=1e-9)


def test_temperature_terms_only_at_1000_wm2():
    # G' = 1, ln = 0, T' = 20: P = 100 + (-0.5)*20 + 0.01*400 = 94
    k = (7.0, 8.0, -0.5, 9.0, 10.0, 0.01)
    assert huld(1000.0, 45.0, 100.0, k=k) == pytest.approx(94.0)


def test_irradiance_above_reference():
    # G' = 2, T' = 0, L = 0.69314718056, L^2 = 0.48045301392
    # sum = 100 + 10*L + 20*L^2 = 100 + 6.9314718056 + 9.6090602784
    #     = 116.540532084; times 2 = 233.081064168
    k = (10.0, 20.0, 0.0, 0.0, 0.0, 0.0)
    result = huld(2000.0, 25.0, 100.0, k=k)
    assert result == pytest.approx(233.081064168, rel=1e-9)


def test_default_k_csi_pvgis5():
    # k' = (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005)
    # G' = 0.5, T' = 10
    # 1 + 0.01194777795 - 0.01944153121 - 0.04702 - 0.00103278930
    #   + 0.00081677012 + 0.0005 = 0.94577022756
    # P = 0.5 * 200 * 0.94577022756 = 94.577022756
    result = huld(500.0, 35.0, 200.0, cell_type="cSi")
    assert result == pytest.approx(94.577022756, rel=1e-8)


def test_default_k_cis_pvgis5():
    # k' = (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001)
    # G' = 0.5, T' = 10
    # 1 + 0.00384973944 - 0.01860506251 - 0.03723 + 0.00627298198
    #   - 0.00603448985 + 0.0001 = 0.94835316906
    # P = 100 * 0.94835316906 = 94.835316906
    result = huld(500.0, 35.0, 200.0, cell_type="CIS")
    assert result == pytest.approx(94.835316906, rel=1e-8)


def test_default_k_cdte_pvgis5():
    # k' = (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006)
    # G' = 0.5, T' = 10
    # 1 + 0.03236234872 - 0.03499811934 - 0.02262 - 0.00191308622
    #   + 0.00076392029 - 0.0006 = 0.97299506345
    # P = 100 * 0.97299506345 = 97.299506345
    result = huld(500.0, 35.0, 200.0, cell_type="CdTe")
    assert result == pytest.approx(97.299506345, rel=1e-8)


def test_default_k_version_is_pvgis5():
    default = huld(500.0, 35.0, 200.0, cell_type="cSi")
    explicit = huld(500.0, 35.0, 200.0, cell_type="cSi", k_version="pvgis5")
    assert default == pytest.approx(explicit)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
def test_pvgis6_differs_from_pvgis5(cell_type):
    old = huld(500.0, 35.0, 200.0, cell_type=cell_type, k_version="pvgis5")
    new = huld(500.0, 35.0, 200.0, cell_type=cell_type, k_version="pvgis6")
    assert not np.isclose(old, new, rtol=1e-6, atol=0)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_k_scales_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(400) = 400 * P(1)
    unit = huld(300.0, 50.0, 1.0, cell_type=cell_type, k_version=k_version)
    large = huld(300.0, 50.0, 400.0, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(400.0 * unit)


def test_explicit_k_takes_precedence_over_cell_type():
    # all k = 0: P = G' * pdc0 = 0.5 * 100 = 50
    result = huld(500.0, 35.0, 100.0, k=(0, 0, 0, 0, 0, 0), cell_type="cSi")
    assert result == pytest.approx(50.0)


def test_array_inputs():
    # all k = 0 except k3 = -1: P = G' * (100 - T')
    # 0.5 * (100 - 0) = 50; 1.0 * (100 - 10) = 90; 0.8 * (100 + 5) = 84
    irradiance = np.array([500.0, 1000.0, 800.0])
    temperature = np.array([25.0, 35.0, 20.0])
    result = huld(irradiance, temperature, 100.0, k=(0, 0, -1, 0, 0, 0))
    np.testing.assert_allclose(result, [50.0, 90.0, 84.0])


def test_very_low_irradiance_is_negative_with_default_k():
    # G' = 0.001, L = -6.9078, L^2 = 47.717, T' = 0
    # 1 + 0.119 - 1.931 = -0.812, so P < 0
    assert huld(1.0, 25.0, 100.0, cell_type="cSi") < 0


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", I would expect "G < 20 W/m^2" (or "G' < 0.02"), because G' = G/1000 is dimensionless.
