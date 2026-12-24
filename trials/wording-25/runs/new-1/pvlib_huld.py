import numpy as np
import pytest

from pvlib.pvarray import huld

# Custom coefficients in watts (k = pdc0 * k'), all distinct
K = (-3.0, -5.0, -0.8, 0.05, 0.02, 0.001)

# PVGIS 5 coefficients k', as published in the PVGIS documentation
PVGIS5 = {
    'cSi': (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005),
    'CIS': (-0.005554, -0.038724, -0.003723, -0.000905, -0.001256, 0.000001),
    'CdTe': (-0.046689, -0.072844, -0.002262, 0.000276, 0.000159, -0.000006),
}


def expected_power(g, t, pdc0, k):
    gp = g / 1000.0
    tp = t - 25.0
    lg = np.log(gp)  # natural logarithm, as in Huld et al. (2011)
    k1, k2, k3, k4, k5, k6 = k
    return gp * (pdc0 + k1 * lg + k2 * lg**2 + k3 * tp + k4 * tp * lg
                 + k5 * tp * lg**2 + k6 * tp**2)


def test_reference_conditions_return_pdc0():
    # G' = 1, T' = 0, log(G') = 0, so P = 1 * pdc0 = 200
    assert huld(1000.0, 25.0, 200.0, k=K) == pytest.approx(200.0)


def test_temperature_terms_at_one_sun():
    # G' = 1, T' = 10: 200 + (-0.8)(10) + 0.001(100) = 192.1
    assert huld(1000.0, 35.0, 200.0, k=K) == pytest.approx(192.1)


def test_temperature_below_reference():
    # G' = 1, T' = -20: 200 + (-0.8)(-20) + 0.001(400) = 216.4
    assert huld(1000.0, 5.0, 200.0, k=K) == pytest.approx(216.4)


def test_log_terms_at_reference_temperature():
    # G' = 0.5, L = ln(0.5) = -0.69314718056, L^2 = 0.48045301392
    # 0.5 * (200 + (-3)L + (-5)L^2)
    # = 0.5 * (200 + 2.07944154168 - 2.40226506959) = 99.83858823604
    assert huld(500.0, 25.0, 200.0, k=K) == pytest.approx(99.83858823604)


@pytest.mark.parametrize('index', range(6))
def test_each_coefficient_multiplies_its_own_term(index):
    # only one k_i is nonzero: P = G' * (pdc0 + k_i * term_i)
    # G' = 0.4, T' = 15, L = ln(0.4)
    lg = np.log(0.4)
    terms = [lg, lg**2, 15.0, 15.0 * lg, 15.0 * lg**2, 225.0]
    k = [0.0] * 6
    k[index] = 0.7
    expected = 0.4 * (100.0 + 0.7 * terms[index])
    assert huld(400.0, 40.0, 100.0, k=tuple(k)) == pytest.approx(expected)


def test_full_equation_above_one_sun():
    # G' = 1.2, T' = 30, all six terms of the documented equation
    expected = expected_power(1200.0, 55.0, 200.0, K)
    assert huld(1200.0, 55.0, 200.0, k=K) == pytest.approx(expected)


@pytest.mark.parametrize('cell_type, expected', [
    # 100 * (1 + k3'*10 + k6'*100)
    ('cSi', 95.348),   # 100 * (1 - 0.04702 + 0.0005)
    ('CIS', 96.287),   # 100 * (1 - 0.03723 + 0.0001)
    ('CdTe', 97.678),  # 100 * (1 - 0.02262 - 0.0006)
])
def test_default_coefficients_scaled_by_pdc0(cell_type, expected):
    result = huld(1000.0, 35.0, 100.0, cell_type=cell_type)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_pvgis5_full_equation(cell_type):
    # k = pdc0 * k', G' = 0.3, T' = 20
    k = tuple(250.0 * x for x in PVGIS5[cell_type])
    expected = expected_power(300.0, 45.0, 250.0, k)
    result = huld(300.0, 45.0, 250.0, cell_type=cell_type,
                  k_version='pvgis5')
    assert result == pytest.approx(expected)


def test_default_k_version_is_pvgis5():
    default = huld(300.0, 45.0, 250.0, cell_type='cSi')
    explicit = huld(300.0, 45.0, 250.0, cell_type='cSi', k_version='pvgis5')
    assert default == pytest.approx(explicit)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_pvgis6_differs_from_pvgis5(cell_type):
    old = huld(300.0, 45.0, 250.0, cell_type=cell_type, k_version='pvgis5')
    new = huld(300.0, 45.0, 250.0, cell_type=cell_type, k_version='pvgis6')
    assert not np.isclose(old, new, rtol=1e-6, atol=0)


@pytest.mark.parametrize('cell_type', ['cSi', 'CIS', 'CdTe'])
def test_pvgis6_power_proportional_to_pdc0(cell_type):
    # k = pdc0 * k', so P is linear in pdc0: P(300) = 3 * P(100)
    small = huld(300.0, 45.0, 100.0, cell_type=cell_type, k_version='pvgis6')
    large = huld(300.0, 45.0, 300.0, cell_type=cell_type, k_version='pvgis6')
    assert large == pytest.approx(3.0 * small)


def test_explicit_k_overrides_cell_type():
    # same as the G' = 1, T' = 10 case: 192.1
    result = huld(1000.0, 35.0, 200.0, k=K, cell_type='cSi')
    assert result == pytest.approx(192.1)


def test_low_irradiance_power_can_be_negative():
    # CdTe, G' = 0.01, L = -4.605170186, L^2 = 21.207592
    # 0.01 * 100 * (1 + 0.215011 - 1.544846) = -0.329835
    result = huld(10.0, 25.0, 100.0, cell_type='CdTe')
    assert result == pytest.approx(-0.329835, abs=1e-5)


def test_array_inputs_are_elementwise():
    g = np.array([200.0, 600.0, 1000.0])
    t = np.array([10.0, 40.0, 25.0])
    expected = expected_power(g, t, 200.0, K)
    result = huld(g, t, 200.0, k=K)
    np.testing.assert_allclose(result, expected)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 100.0)


# LOOKS WRONG: the Notes state "G' < 20 W/m^2", but I would expect "G_eff < 20 W/m^2" or "G' < 0.02", because G' = G_eff/1000 is dimensionless.

# WORDING: "temp_mod: numeric" lacks the space before the colon, and should be "temp_mod : numeric".
# WORDING: "If 'pvgis6' values are from" is missing a comma, and should be "If 'pvgis6', values are from".
