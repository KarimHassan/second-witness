import numpy as np
import pytest

from pvlib.pvarray import huld


K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


@pytest.mark.parametrize("pdc0", [1.0, 100.0, 350.0])
def test_reference_conditions_with_custom_k_return_pdc0(pdc0):
    # G' = 1, log(G') = 0, T' = 0, so P = 1 * pdc0
    assert huld(1000.0, 25.0, pdc0, k=K) == pytest.approx(pdc0, rel=1e-12)


@pytest.mark.parametrize("k, expected", [
    # G' = 0.2, T' = 20, L = ln(0.2) = -1.6094379124341, P = 0.2*(100 + term)
    # no coefficients: 0.2*100 = 20
    ((0, 0, 0, 0, 0, 0), 20.0),
    # k1: 0.2*(100 - 1.609437912434) = 19.678112417513
    ((1, 0, 0, 0, 0, 0), 19.678112417513),
    # k2: 0.2*(100 + 2.590290393980) = 20.518058078796
    ((0, 1, 0, 0, 0, 0), 20.518058078796),
    # k3: 0.2*(100 + 20) = 24
    ((0, 0, 1, 0, 0, 0), 24.0),
    # k4: 0.2*(100 + 20*(-1.609437912434)) = 13.562248350264
    ((0, 0, 0, 1, 0, 0), 13.562248350264),
    # k5: 0.2*(100 + 20*2.590290393980) = 30.361161575921
    ((0, 0, 0, 0, 1, 0), 30.361161575921),
    # k6: 0.2*(100 + 400) = 100
    ((0, 0, 0, 0, 0, 1), 100.0),
])
def test_each_term_of_equation(k, expected):
    assert huld(200.0, 45.0, 100.0, k=k) == pytest.approx(expected, rel=1e-10)


def test_all_terms_below_reference_irradiance():
    # G' = 0.5, T' = 10, L = ln(0.5)
    # 100 - 0.693147181 + 0.960906028 + 30 - 27.725887222
    #     + 24.022650696 + 600 = 726.564522321
    # P = 0.5 * 726.564522321 = 363.282261160
    result = huld(500.0, 35.0, 100.0, k=K)
    assert result == pytest.approx(363.282261160, rel=1e-9)


def test_all_terms_above_reference_irradiance_cold_module():
    # G' = 2, T' = -10, L = ln(2)
    # 100 + 0.693147181 + 0.960906028 - 30 - 27.725887222
    #     - 24.022650696 + 600 = 619.905515291
    # P = 2 * 619.905515291 = 1239.811030582
    result = huld(2000.0, 15.0, 100.0, k=K)
    assert result == pytest.approx(1239.811030582, rel=1e-9)


def test_array_inputs_are_evaluated_elementwise():
    g = np.array([1000.0, 500.0, 2000.0])
    t = np.array([25.0, 35.0, 15.0])
    # values from the reference-condition and all-terms calculations above
    expected = np.array([100.0, 363.282261160, 1239.811030582])
    np.testing.assert_allclose(huld(g, t, 100.0, k=K), expected, rtol=1e-9)


@pytest.mark.parametrize("cell_type, expected", [
    # G' = 0.5, T' = 10, pdc0 = 250, so P = 125 * (1 + polynomial in k')
    # cSi: 1 + 0.011947778 - 0.019441531 - 0.047020 - 0.001032789
    #      + 0.000816770 + 0.000500 = 0.945770228
    ("cSi", 118.2212785),
    # CIS: 1 + 0.003849739 - 0.018605063 - 0.037230 + 0.006272982
    #      - 0.006034490 + 0.000100 = 0.948353168
    ("CIS", 118.5441460),
    # CdTe: 1 + 0.032362349 - 0.034998119 - 0.022620 - 0.001913086
    #       + 0.000763920 - 0.000600 = 0.972995064
    ("CdTe", 121.6243830),
])
def test_pvgis5_default_coefficients(cell_type, expected):
    result = huld(500.0, 35.0, 250.0, cell_type=cell_type,
                  k_version="pvgis5")
    assert result == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_give_pdc0_at_reference(cell_type, k_version):
    # G' = 1 and T' = 0 remove every coefficient term, so P = pdc0
    result = huld(1000.0, 25.0, 300.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(300.0, rel=1e-12)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P = G' * pdc0 * (1 + ...), which is linear in pdc0
    g = np.array([200.0, 800.0, 1100.0])
    t = np.array([10.0, 40.0, 60.0])
    one = huld(g, t, 1.0, cell_type=cell_type, k_version=k_version)
    many = huld(g, t, 275.0, cell_type=cell_type, k_version=k_version)
    np.testing.assert_allclose(many, 275.0 * one, rtol=1e-12)


def test_default_k_version_is_pvgis5():
    default = huld(500.0, 35.0, 250.0, cell_type="cSi")
    explicit = huld(500.0, 35.0, 250.0, cell_type="cSi", k_version="pvgis5")
    assert default == pytest.approx(explicit, rel=1e-12)


def test_explicit_k_is_used_over_cell_type():
    # same all-terms value as computed above for k = K
    result = huld(500.0, 35.0, 100.0, k=K, cell_type="cSi")
    assert result == pytest.approx(363.282261160, rel=1e-9)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes give the low-irradiance limit as "G' < 20 W/m^2", I would expect "G_poa_eff < 20 W/m^2" or "G' < 0.02", because G' is defined as G/1000 and is dimensionless.
