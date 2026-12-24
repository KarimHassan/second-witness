import numpy as np
import pytest

from pvlib.pvarray import huld

CELL_TYPES = ["cSi", "CIS", "CdTe"]
VERSIONS = ["pvgis5", "pvgis6"]
ZERO_K = (0, 0, 0, 0, 0, 0)

# L = ln(0.5) = -0.693147180560, L^2 = 0.480453013918


@pytest.mark.parametrize("index, expected", [
    # G' = 0.5, T' = 20, pdc0 = 100, only one coefficient equal to 1
    (0, 49.65342640972),   # 0.5 * (100 + L)
    (1, 50.24022650696),   # 0.5 * (100 + L^2)
    (2, 60.0),             # 0.5 * (100 + 20)
    (3, 43.0685281944),    # 0.5 * (100 + 20*L)
    (4, 54.8045301392),    # 0.5 * (100 + 20*L^2)
    (5, 250.0),            # 0.5 * (100 + 20^2)
])
def test_each_coefficient_term(index, expected):
    k = [0] * 6
    k[index] = 1
    result = huld(500, 45, 100, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-9)


def test_all_terms_together():
    # 0.5 * (100 + L + 2*L^2 + 3*20 + 4*20*L + 5*20*L^2 + 6*400)
    # = 0.5 * (100 - 0.693147 + 0.960906 + 60 - 55.451774
    #          + 48.045301 + 2400) = 1276.430643
    result = huld(500, 45, 100, k=(1, 2, 3, 4, 5, 6))
    assert result == pytest.approx(1276.430643, rel=1e-8)


def test_zero_coefficients_linear_in_irradiance():
    # P = G' * pdc0: 0.2*300 = 60, 1*300 = 300, 1.2*300 = 360
    result = huld(np.array([200.0, 1000.0, 1200.0]), 60, 300, k=ZERO_K)
    np.testing.assert_allclose(result, [60.0, 300.0, 360.0])


def test_temperature_below_reference():
    # G' = 1, T' = -15: 100 + 2*(-15) + 0.1*225 = 92.5
    result = huld(1000, 10, 100, k=(0, 0, 2, 0, 0, 0.1))
    assert result == pytest.approx(92.5)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_reference_conditions_give_pdc0(cell_type, version):
    # G' = 1 so log(G') = 0, T' = 0, hence P = pdc0
    result = huld(1000, 25, 250, cell_type=cell_type, k_version=version)
    assert result == pytest.approx(250)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_default_coefficients_scale_with_pdc0(cell_type, version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 3 * P(100)
    small = huld(400, 50, 100, cell_type=cell_type, k_version=version)
    large = huld(400, 50, 300, cell_type=cell_type, k_version=version)
    assert large == pytest.approx(3 * small)


@pytest.mark.parametrize("cell_type, expected", [
    # PVGIS k', G' = 0.5, T' = 20, P = 0.5 * 200 * (1 + sum of terms)
    # cSi: 100 * (1 + 0.011947778 - 0.019441531 - 0.09404
    #             - 0.002065579 + 0.001633540 + 0.002)
    ("cSi", 90.0034208),
    # CIS: 100 * (1 + 0.003849739 - 0.018605063 - 0.07446
    #             + 0.012545964 - 0.012068980 + 0.0004)
    ("CIS", 91.1661660),
    # CdTe: 100 * (1 + 0.032362349 - 0.034998119 - 0.04524
    #              - 0.003826172 + 0.001527841 - 0.0024)
    ("CdTe", 94.7425899),
])
def test_pvgis5_published_coefficients(cell_type, expected):
    result = huld(500, 45, 200, cell_type=cell_type, k_version="pvgis5")
    assert result == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_default_version_is_pvgis5(cell_type):
    default = huld(500, 45, 200, cell_type=cell_type)
    explicit = huld(500, 45, 200, cell_type=cell_type, k_version="pvgis5")
    assert default == pytest.approx(explicit)


def test_explicit_k_takes_precedence_over_cell_type():
    # zero k: P = 0.5 * 200 = 100
    result = huld(500, 45, 200, k=ZERO_K, cell_type="cSi")
    assert result == pytest.approx(100)


def test_array_inputs_elementwise():
    # k3 = -1: G' * (100 - T')
    # 0.5 * (100 - 0) = 50; 1.0 * (100 - 20) = 80
    result = huld(np.array([500.0, 1000.0]), np.array([25.0, 45.0]), 100,
                  k=(0, 0, -1, 0, 0, 0))
    np.testing.assert_allclose(result, [50.0, 80.0])


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000, 25, 100)


# LOOKS WRONG: the Notes state "G' < 20 W/m^2", I would expect "G_poa_eff < 20 W/m^2" (or G' < 0.02), because G' is defined as G/1000 and is dimensionless.
