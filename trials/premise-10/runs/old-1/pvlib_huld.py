import numpy as np
import pytest

from pvlib.pvarray import huld

# "log" is taken as the natural logarithm, as in Huld et al. (2011).
K = (-2.0, -4.0, -0.5, 0.01, 0.02, 0.001)
CELL_TYPES = ["cSi", "CIS", "CdTe"]
VERSIONS = ["pvgis5", "pvgis6"]


def test_general_equation_with_all_terms():
    # G'=0.5, T'=20, L=ln(0.5)=-0.69314718056, L^2=0.48045301392
    # sum = 100 + 1.38629436 (k1) - 1.92181206 (k2) - 10 (k3)
    #       - 0.13862944 (k4) + 0.19218121 (k5) + 0.4 (k6) = 89.91803407
    # P = 0.5 * 89.91803407 = 44.95901704
    result = huld(500.0, 45.0, 100.0, k=K)
    assert result == pytest.approx(44.95901704, rel=1e-8)


@pytest.mark.parametrize("index, expected", [
    (0, 201.3862943611),  # 2*(100 + ln2), ln2=0.69314718056
    (1, 200.9609060278),  # 2*(100 + ln2^2), ln2^2=0.48045301392
    (2, 220.0),           # 2*(100 + 10)
    (3, 213.8629436112),  # 2*(100 + 10*ln2)
    (4, 209.6090602784),  # 2*(100 + 10*ln2^2)
    (5, 400.0),           # 2*(100 + 10^2)
])
def test_each_coefficient_multiplies_its_own_term(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    # G'=2000/1000=2, T'=35-25=10
    result = huld(2000.0, 35.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-10)


def test_zero_coefficients_give_linear_irradiance_response():
    # G'=0.8, P = 0.8 * 250 = 200
    result = huld(800.0, 60.0, 250.0, k=(0, 0, 0, 0, 0, 0))
    assert result == pytest.approx(200.0)


def test_negative_temperature_difference():
    # G'=1 so log terms vanish; T'=5-25=-20
    # P = 100 + (-0.5)(-20) + 0.001*400 = 110.4
    result = huld(1000.0, 5.0, 100.0, k=K)
    assert result == pytest.approx(110.4)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("k_version", VERSIONS)
def test_reference_conditions_return_pdc0(cell_type, k_version):
    # G'=1, log(G')=0, T'=0, so P = 1 * pdc0 = 320
    result = huld(1000.0, 25.0, 320.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(320.0)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("k_version", VERSIONS)
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 3 * P(100)
    small = huld(300.0, 50.0, 100.0, cell_type=cell_type, k_version=k_version)
    large = huld(300.0, 50.0, 300.0, cell_type=cell_type, k_version=k_version)
    assert large == pytest.approx(3 * small)


# PVGIS documentation k' values ("current"), with G'=0.5, T'=20, pdc0=100:
# P = 0.5*100*(1 + k1*L + k2*L^2 + 20*k3 + 20*k4*L + 20*k5*L^2 + 400*k6)
@pytest.mark.parametrize("cell_type, expected", [
    # 50*(1 + .01194778 - .01944153 - .09404 - .00206558 + .00163354 + .002)
    # = 50*0.90003421
    ("cSi", 45.0017104),
    # 50*(1 + .00384974 - .01860506 - .07446 + .01254596 - .01206898 + .0004)
    # = 50*0.91166166
    ("CIS", 45.5830830),
    # 50*(1 + .03236235 - .03499812 - .04524 - .00382617 + .00152784 - .0024)
    # = 50*0.94742590
    ("CdTe", 47.3712949),
])
def test_pvgis5_default_coefficients(cell_type, expected):
    result = huld(500.0, 45.0, 100.0, cell_type=cell_type, k_version="pvgis5")
    assert result == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_default_version_is_pvgis5(cell_type):
    default = huld(500.0, 45.0, 100.0, cell_type=cell_type)
    explicit = huld(500.0, 45.0, 100.0, cell_type=cell_type,
                    k_version="pvgis5")
    assert default == pytest.approx(explicit)


def test_explicit_k_takes_precedence_over_cell_type():
    # same arithmetic as the general equation test: 44.95901704
    result = huld(500.0, 45.0, 100.0, k=K, cell_type="cSi")
    assert result == pytest.approx(44.95901704, rel=1e-8)


def test_array_inputs():
    irradiance = np.array([1000.0, 500.0])
    temperature = np.array([5.0, 45.0])
    # first: 100 + 10 + 0.4 = 110.4; second: general equation = 44.95901704
    result = huld(irradiance, temperature, 100.0, k=K)
    np.testing.assert_allclose(result, [110.4, 44.95901704], rtol=1e-8)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes say "G' < 20 W/m^2", but I would expect "G_poa_eff < 20 W/m^2" (or G' < 0.02), because G' = G_poa_eff/1000 is dimensionless.
