import numpy as np
import pytest

from pvlib.pvarray import huld

# "log" is the natural logarithm, as in Huld et al. (2011).
# L = ln(0.5) = -0.693147180559945, L^2 = 0.480453013918201


def test_custom_k_all_terms():
    # G'=0.5, T'=10
    # inner = 100 + 1L + 2L^2 + 3*10 + 4*10L + 5*10L^2 + 6*100
    #       = 730 + 41L + 52L^2 = 726.564522320789
    # P = 0.5 * inner = 363.282261160394
    result = huld(500, 35, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(363.282261160394, rel=1e-10)


@pytest.mark.parametrize("k, expected", [
    # 0.5 * (100 + L)
    ((1, 0, 0, 0, 0, 0), 49.653426409720),
    # 0.5 * (100 + L^2)
    ((0, 1, 0, 0, 0, 0), 50.240226506959),
    # 0.5 * (100 + 10)
    ((0, 0, 1, 0, 0, 0), 55.0),
    # 0.5 * (100 + 10L)
    ((0, 0, 0, 1, 0, 0), 46.534264097200),
    # 0.5 * (100 + 10L^2)
    ((0, 0, 0, 0, 1, 0), 52.402265069591),
    # 0.5 * (100 + 10^2)
    ((0, 0, 0, 0, 0, 1), 100.0),
])
def test_each_coefficient_multiplies_its_own_term(k, expected):
    assert huld(500, 35, 100, k=k) == pytest.approx(expected, rel=1e-10)


def test_temperature_below_reference():
    # G'=1, ln(G')=0, T'=-10
    # P = 100 + 3*(-10) + 6*(-10)^2 = 670
    result = huld(1000, 15, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(670.0)


def test_low_irradiance_at_reference_temperature():
    # G'=0.2, T'=0, ln(0.2) = -1.609437912434100
    # P = 0.2 * (100 - 1.609437912434 + 2*2.590290393980)
    #   = 0.2 * 103.571142875526 = 20.714228575105
    result = huld(200, 25, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(20.714228575105, rel=1e-10)


def test_irradiance_above_reference():
    # G'=2, T'=0, ln(2) = 0.693147180560
    # P = 2 * (100 + 0.693147180560 + 2*0.480453013918)
    #   = 2 * 101.654053208396 = 203.308106416793
    result = huld(2000, 25, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(203.308106416793, rel=1e-10)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_reference_conditions_return_pdc0(cell_type, k_version):
    # G'=1, T'=0: every k term vanishes, so P = pdc0
    result = huld(1000, 25, 250, cell_type=cell_type, k_version=k_version)
    assert result == pytest.approx(250.0)


# PVGIS "current" k' values, with k = pdc0 * k'.
# G'=0.5, T'=10, pdc0=200, so P = 100 * (1 + k'1 L + k'2 L^2 + 10 k'3
#                                        + 10 k'4 L + 10 k'5 L^2 + 100 k'6)
@pytest.mark.parametrize("cell_type, expected", [
    # k' = (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005)
    # 100 * (1 + 0.011947778 - 0.019441531 - 0.047020
    #        - 0.001032789 + 0.000816770 + 0.000500)
    ("cSi", 94.577022757),
    # k' = (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001)
    # 100 * (1 + 0.003849739 - 0.018605063 - 0.037230
    #        + 0.006272982 - 0.006034490 + 0.000100)
    ("CIS", 94.835316906),
    # k' = (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006)
    # 100 * (1 + 0.032362349 - 0.034998119 - 0.022620
    #        - 0.001913086 + 0.000763920 - 0.000600)
    ("CdTe", 97.299506344),
])
def test_pvgis5_default_coefficients(cell_type, expected):
    result = huld(500, 35, 200, cell_type=cell_type, k_version="pvgis5")
    assert result == pytest.approx(expected, rel=1e-9)


def test_default_k_version_is_pvgis5():
    # same cSi case as above: 94.577022757
    result = huld(500, 35, 200, cell_type="cSi")
    assert result == pytest.approx(94.577022757, rel=1e-9)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 3 * P(100)
    small = huld(500, 35, 100, cell_type=cell_type, k_version=k_version)
    large = huld(500, 35, 300, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(3 * small)


def test_explicit_k_takes_precedence_over_cell_type():
    # k all zero: P = G' * pdc0 = 0.5 * 100 = 50
    result = huld(500, 35, 100, k=(0, 0, 0, 0, 0, 0), cell_type="cSi")
    assert result == pytest.approx(50.0)


def test_array_inputs():
    # element 0: G'=1, T'=0 -> 100
    # element 1: G'=1, T'=10 -> 100 + 30 + 600 = 730
    # element 2: G'=0.5, T'=10 -> 363.282261160394
    result = huld(np.array([1000.0, 1000.0, 500.0]),
                  np.array([25.0, 35.0, 35.0]),
                  100, k=(1, 2, 3, 4, 5, 6))
    np.testing.assert_allclose(result, [100.0, 730.0, 363.282261160394],
                               rtol=1e-10)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000, 25, 100)


# LOOKS WRONG: the Notes state "G' < 20 W/m^2", but I would expect "G_poa eff < 20 W/m^2" (or G' < 0.02), because G' is defined as G_poa eff / 1000 and is dimensionless.
