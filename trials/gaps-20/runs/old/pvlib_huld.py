import numpy as np
import pytest

from pvlib.pvarray import huld

# log is the natural logarithm (ln), as in Huld et al. (2011).
K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def test_reference_conditions_with_explicit_k_returns_pdc0():
    # G' = 1, log(G') = 0, T' = 0 -> P = 1 * 100 = 100
    assert huld(1000.0, 25.0, 100.0, k=K) == pytest.approx(100.0)


def test_all_terms_above_reference_irradiance():
    # G' = e, L = 1, T' = 10
    # P = e * (100 + 1 + 2 + 30 + 40 + 50 + 600) = 823e
    result = huld(1000.0 * np.e, 35.0, 100.0, k=K)
    assert result == pytest.approx(823.0 * np.e)


def test_all_terms_below_reference_irradiance():
    # G' = 1/e, L = -1, T' = 10
    # P = (100 - 1 + 2 + 30 - 40 + 50 + 600) / e = 741/e
    result = huld(1000.0 / np.e, 35.0, 100.0, k=K)
    assert result == pytest.approx(741.0 / np.e)


@pytest.mark.parametrize("index, bracket", [
    (0, 98.0),   # 100 + 1*(-2)
    (1, 104.0),  # 100 + 1*(-2)**2
    (2, 130.0),  # 100 + 1*3*10 (coefficient set to 3)
    (3, 80.0),   # 100 + 1*10*(-2)
    (4, 140.0),  # 100 + 1*10*(-2)**2
    (5, 200.0),  # 100 + 1*10**2
])
def test_each_coefficient_multiplies_its_own_term(index, bracket):
    # G' = e**-2, L = -2, T' = 10; only one coefficient is non-zero
    k = [0.0] * 6
    k[index] = 3.0 if index == 2 else 1.0
    result = huld(1000.0 * np.exp(-2), 35.0, 100.0, k=tuple(k))
    # P = G' * bracket
    assert result == pytest.approx(bracket * np.exp(-2))


def test_half_irradiance_uses_natural_log():
    # G' = 0.5, L = -0.693147180559945, L**2 = 0.480453013918201
    # P = 0.5 * (100 - 6.93147180559945 + 0.960906027836402)
    #   = 47.014717111118476
    result = huld(500.0, 25.0, 100.0, k=(10.0, 2.0, 0.0, 0.0, 0.0, 0.0))
    assert result == pytest.approx(47.014717111118476)


def test_temperature_below_reference():
    # G' = 1, T' = 5 - 25 = -20
    # P = 100 + (-0.5)*(-20) + 0.01*400 = 100 + 10 + 4 = 114
    k = (0.0, 0.0, -0.5, 0.0, 0.0, 0.01)
    assert huld(1000.0, 5.0, 100.0, k=k) == pytest.approx(114.0)


def test_low_irradiance_negative_power_is_not_clipped():
    # G' = 0.01, L = -4.605170185988092
    # P = 0.01 * (100 - 230.2585092994046) = -1.302585092994046
    result = huld(10.0, 25.0, 100.0, k=(50.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert result == pytest.approx(-1.302585092994046)


def test_array_inputs_are_evaluated_elementwise():
    irradiance = np.array([1000.0 * np.e, 1000.0 / np.e, 1000.0])
    temp = np.array([35.0, 35.0, 25.0])
    # 823e and 741/e as above; 100 at reference conditions
    expected = np.array([823.0 * np.e, 741.0 / np.e, 100.0])
    result = huld(irradiance, temp, 100.0, k=K)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_give_pdc0_at_reference(cell_type, k_version):
    # G' = 1, T' = 0 -> every k term vanishes, P = pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_coefficients_scale_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P = G' * pdc0 * (1 + ...) and P(300) = 300 * P(1)
    unit = huld(600.0, 45.0, 1.0, cell_type=cell_type, k_version=k_version)
    scaled = huld(600.0, 45.0, 300.0, cell_type=cell_type,
                  k_version=k_version)
    assert scaled == pytest.approx(300.0 * unit)


def test_default_k_version_is_pvgis5():
    # omitting k_version must give the same number as 'pvgis5'
    default = huld(600.0, 45.0, 100.0, cell_type="cSi")
    explicit = huld(600.0, 45.0, 100.0, cell_type="cSi", k_version="pvgis5")
    assert default == pytest.approx(explicit)


def test_explicit_k_takes_precedence_over_cell_type():
    # k is given, so the cell_type lookup is unused: P = 823e
    result = huld(1000.0 * np.e, 35.0, 100.0, k=K, cell_type="cSi")
    assert result == pytest.approx(823.0 * np.e)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)

# NOT SETTLED: The default coefficient values are not given, so default-coefficient power away from reference conditions is untested; what are the six k' values for each cell_type and k_version?
# NOT SETTLED: At zero irradiance (night) the equation contains log(0) and 0 * inf; should the result be 0 (the limit, which I would expect) or NaN?
# NOT SETTLED: Slightly negative irradiance from sensor offset has no real logarithm; should it return 0, NaN or raise an error?
