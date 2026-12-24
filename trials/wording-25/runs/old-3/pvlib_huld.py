import numpy as np
import pytest

from pvlib.pvarray import huld

# "log" is taken as the natural logarithm, as in Huld et al. (2011).
K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)  # explicit coefficients, in W

# Published PVGIS5 k' coefficients (Huld et al. 2011 / PVGIS documentation)
CSI = (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005)


def test_reference_conditions_return_pdc0():
    # G'=1, log(G')=0, T'=0 -> P = 1 * 100 = 100
    assert huld(1000.0, 25.0, 100.0, k=K) == pytest.approx(100.0)


def test_temperature_terms_at_one_sun():
    # G'=1, T'=10: 100 + 3*10 + 6*100 = 730
    assert huld(1000.0, 35.0, 100.0, k=K) == pytest.approx(730.0)


def test_all_terms_above_25c():
    # G'=1/e, L=-1, T'=10:
    # 100 - 1 + 2 + 30 - 40 + 50 + 600 = 741; P = 741/e
    result = huld(1000.0 / np.e, 35.0, 100.0, k=K)
    assert result == pytest.approx(741.0 / np.e)


def test_all_terms_below_25c():
    # G'=1/e, L=-1, T'=-10:
    # 100 - 1 + 2 - 30 + 40 - 50 + 600 = 661; P = 661/e
    result = huld(1000.0 / np.e, 15.0, 100.0, k=K)
    assert result == pytest.approx(661.0 / np.e)


@pytest.mark.parametrize("index, term", [
    (0, -2.0),   # k1 * L = -2
    (1, 4.0),    # k2 * L^2 = 4
    (2, 10.0),   # k3 * T' = 10
    (3, -20.0),  # k4 * T' * L = 10 * -2
    (4, 40.0),   # k5 * T' * L^2 = 10 * 4
    (5, 100.0),  # k6 * T'^2 = 100
])
def test_each_coefficient_alone(index, term):
    # G'=exp(-2), L=-2, T'=10: P = (100 + term) * exp(-2)
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(1000.0 * np.exp(-2), 35.0, 100.0, k=tuple(k))
    assert result == pytest.approx((100.0 + term) * np.exp(-2))


@pytest.mark.parametrize("cell_type, factor", [
    # factor = 1 - k1 + k2 + 10*k3 - 10*k4 + 10*k5 + 100*k6
    # cSi: 1+.017237-.040465-.04702-.00149+.0017+.0005 = 0.930462
    ("cSi", 0.930462),
    # CIS: 1+.005554-.038724-.03723+.00905-.01256+.0001 = 0.92619
    ("CIS", 0.92619),
    # CdTe: 1+.046689-.072844-.02262-.00276+.00159-.0006 = 0.949455
    ("CdTe", 0.949455),
])
def test_pvgis5_default_coefficients(cell_type, factor):
    # G'=1/e, T'=10: P = (1/e) * 200 * factor
    result = huld(1000.0 / np.e, 35.0, 200.0, cell_type=cell_type,
                  k_version="pvgis5")
    assert result == pytest.approx(200.0 * factor / np.e, rel=1e-7)


def test_default_k_version_is_pvgis5():
    # G'=1, T'=10: 200 * (1 - 0.04702 + 0.0005) = 190.696
    result = huld(1000.0, 35.0, 200.0, cell_type="cSi")
    assert result == pytest.approx(190.696, rel=1e-7)


@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 300 * P(1)
    unit = huld(400.0, 45.0, 1.0, cell_type=cell_type, k_version=k_version)
    result = huld(400.0, 45.0, 300.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(300.0 * unit)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_at_reference_conditions(cell_type, k_version):
    # G'=1, T'=0: every k term vanishes -> P = pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0)


def test_explicit_k_equivalent_to_scaled_published_values():
    # k = pdc0 * k'; G'=1/e, T'=10: factor 0.930462 (see above)
    # P = 200 * 0.930462 / e
    k = tuple(200.0 * x for x in CSI)
    result = huld(1000.0 / np.e, 35.0, 200.0, k=k)
    assert result == pytest.approx(200.0 * 0.930462 / np.e, rel=1e-7)


def test_explicit_k_takes_precedence_over_cell_type():
    # cell_type is only used if k is not given: G'=1, T'=10 -> 730
    result = huld(1000.0, 35.0, 100.0, k=K, cell_type="cSi")
    assert result == pytest.approx(730.0)


def test_array_inputs():
    # (G'=1, T'=0) -> 100
    # (G'=1, T'=10) -> 730
    # (G'=1/e, T'=10) -> 741/e
    g = np.array([1000.0, 1000.0, 1000.0 / np.e])
    t = np.array([25.0, 35.0, 35.0])
    result = huld(g, t, 100.0, k=K)
    np.testing.assert_allclose(result, [100.0, 730.0, 741.0 / np.e])


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes state "G' < 20 W/m^2", but G' = G/1000 is dimensionless; I would expect G_poa_eff < 20 W/m^2 (or G' < 0.02).
