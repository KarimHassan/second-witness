import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata

REL = 1e-9


def base(Re, Pr):
    # Documented equation without F: Nu = 0.0138 * Re^0.85 * Pr^0.8
    return 0.0138 * np.power(Re, 0.85) * np.power(Pr, 0.8)


def test_no_correction_data():
    # 0.0138 * 1e5^0.85 (17782.794) * 1.2^0.8 (1.157031) = about 283.938
    expected = base(1e5, 1.2)
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=REL)


def test_documented_example():
    # E = (600 - 650)/(700 - 650) = -1, so F uses n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = about 1.029615
    # Nu = 283.938 * 1.029615 = 292.347342800
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=REL)


def test_pseudocritical_below_bulk():
    # E = (650 - 700)/(750 - 700) = -1
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = (3000/2000)^1.63 = about 1.93655
    # Nu = 237.044 * 1.93655 = about 459.05
    expected = base(5e4, 2.0) * 1.5**1.63
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=700.0, T_w=750.0, T_pc=650.0)
    assert result == pytest.approx(expected, rel=REL)


def test_pseudocritical_between_bulk_and_wall():
    # E = (650 - 600)/(700 - 600) = 0.5
    # n1 = -0.77*(1 + 1/2) + 1.49 = 0.335
    # F = 0.67 * 2^-0.05 * 1.5^0.335 = about 0.741336
    # Nu = 237.044 * 0.741336 = about 175.73
    expected = base(5e4, 2.0) * 0.67 * 2.0**-0.05 * 1.5**0.335
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    assert result == pytest.approx(expected, rel=REL)


def test_pseudocritical_above_wall():
    # E = (800 - 600)/(700 - 600) = 2, so F = 1
    # Nu = 0.0138 * 5e4^0.85 * 2^0.8 = about 237.044
    expected = base(5e4, 2.0)
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=800.0)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T_pc, F", [
    # E = -0.01: F = 0.8^n2, n2 = 1.44*(1 + 1/1.25) - 0.53 = 2.062
    (599.0, 0.8**2.062),
    # E = 0.01: F = 0.67 * 1.25^-0.05 * 0.8^n1
    # n1 = -0.77*(1 + 1/1.25) + 1.49 = 0.104
    (601.0, 0.67 * 1.25**-0.05 * 0.8**0.104),
    # E = 0.99: same middle-range expression
    (699.0, 0.67 * 1.25**-0.05 * 0.8**0.104),
    # E = 1.01: F = 1
    (701.0, 1.0),
])
def test_branch_selection_near_limits(T_pc, F):
    # E = (T_pc - 600)/(700 - 600); Cp_avg/Cp_b = 2400/3000 = 0.8
    expected = base(2e5, 1.5) * F
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=1.25, Cp_avg=2400.0,
                         Cp_b=3000.0, T_b=600.0, T_w=700.0, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T_pc", [550.0, 650.0])
def test_unit_heat_capacity_ratio(T_pc):
    # Cp_avg/Cp_b = 1, so any power of it is 1
    # E = -0.5: F = 1
    # E = 0.5: F = 0.67 * 2^-0.05
    F = 1.0 if T_pc == 550.0 else 0.67 * 2.0**-0.05
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=2500.0,
                         Cp_b=2500.0, T_b=600.0, T_w=700.0, T_pc=T_pc)
    assert result == pytest.approx(base(1e5, 1.2) * F, rel=REL)


def test_temperatures_without_property_data_are_uncorrected():
    # Pr_pc, Cp_avg and Cp_b are absent, so no correction: Nu = base
    result = Nu_Yamagata(Re=1e5, Pr=1.2, T_b=600.0, T_w=700.0, T_pc=650.0)
    assert result == pytest.approx(base(1e5, 1.2), rel=REL)


# LOOKS WRONG: the leading constant is 0.0138, I would expect 0.0135, because that is the value I recall reviews giving for the Yamagata et al. (1972) correlation; check it against the paper (these tests and the example follow 0.0138).
# LOOKS WRONG: the notes say [3] did not test the correlation and [2] reported no results, then say it ranked second best in both (MAD 11.5% in [2]), and these statements contradict each other.
# LOOKS WRONG: the example uses T_pc=600 K, I would expect a value above water's critical temperature of about 647 K, because the correlation is for supercritical water and its pseudocritical temperature lies above that point.

# WORDING: "decrees Celsius" should be "degrees Celsius".
# WORDING: T_b and T_w are typed as int in the signature, but should be float, as the parameter list says.
