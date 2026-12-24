import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def base(Re, Pr):
    # Documented uncorrected form: Nu = 0.0138 Re^0.85 Pr^0.8
    return 0.0138 * Re**0.85 * Pr**0.8


def test_docstring_example():
    # E = (600-650)/(700-650) = -1, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1+1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)^1.87 = 1.02961
    # Nu = 0.0138 * 1e5^0.85 * 1.2^0.8 * F = 283.94 * 1.02961 = 292.35
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (1e5, 1.2), (5e5, 7.0)])
def test_without_correction_data(Re, Pr):
    # F = 1, so Nu = 0.0138 Re^0.85 Pr^0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(base(Re, Pr), rel=1e-10)


@pytest.mark.parametrize("Cp_avg", [1000.0, 3000.0])
def test_negative_ratio_uses_n2(Cp_avg):
    # E = (600-650)/(700-650) = -1
    # n2 = 1.44*(1+1/1.5) - 0.53 = 1.87
    # Cp_avg=1000: F = 0.5^1.87 = 0.2736, Nu = 283.94*F = 77.68
    # Cp_avg=3000: F = 1.5^1.87 = 2.1345, Nu = 283.94*F = 606.06
    expected = base(1e5, 1.2) * (Cp_avg / 2000.0)**1.87
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=Cp_avg,
                         Cp_b=2000.0, T_b=650.0, T_w=700.0, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("T_pc", [610.0, 650.0, 690.0])
def test_intermediate_ratio_uses_n1(T_pc):
    # E = (T_pc-600)/(700-600) = 0.1, 0.5, 0.9
    # n1 = -0.77*(1+1/1.5) + 1.49 = 0.2066667
    # F = 0.67 * 1.5^-0.05 * 1.5^0.2066667 = 0.7139
    # Nu = 283.94 * 0.7139 = 202.72
    n1 = -0.77 * (1 + 1 / 1.5) + 1.49
    expected = base(1e5, 1.2) * 0.67 * 1.5**-0.05 * 1.5**n1
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=1e-10)


def test_intermediate_ratio_other_Pr_pc():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1+1/3) + 1.49 = 0.4633333
    # F = 0.67 * 3^-0.05 * 0.5^0.4633333
    n1 = -0.77 * (1 + 1 / 3.0) + 1.49
    expected = base(5e4, 2.0) * 0.67 * 3.0**-0.05 * 0.5**n1
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=3.0, Cp_avg=2000.0,
                         Cp_b=4000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_negative_ratio_other_Pr_pc():
    # E = (600-650)/(700-650) = -1
    # n2 = 1.44*(1+1/3) - 0.53 = 1.39
    # F = 0.5^1.39
    expected = base(5e4, 2.0) * 0.5**1.39
    result = Nu_Yamagata(Re=5e4, Pr=2.0, Pr_pc=3.0, Cp_avg=2000.0,
                         Cp_b=4000.0, T_b=650.0, T_w=700.0, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_ratio_above_one_has_no_correction():
    # E = (750-600)/(700-600) = 1.5 > 1, so F = 1
    # Nu = 0.0138 * 1e5^0.85 * 1.2^0.8 = 283.94
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=750.0)
    assert result == pytest.approx(base(1e5, 1.2), rel=1e-10)


def test_cooled_wall_ratio_above_one():
    # E = (600-700)/(650-700) = 2 > 1, so F = 1
    # Nu = 283.94
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=700.0, T_w=650.0, T_pc=600.0)
    assert result == pytest.approx(base(1e5, 1.2), rel=1e-10)


def test_returns_finite_positive_scalar():
    # Nu = 0.0138 * 1e5^0.85 * 1.2^0.8 = 283.94, which is finite and positive
    result = Nu_Yamagata(Re=1e5, Pr=1.2)
    assert np.isscalar(result)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: the leading constant is stated as 0.0138, I would expect 0.0135, because that is the value I recall for Yamagata et al. (1972); check the paper, since the tests and the example follow 0.0138.
# LOOKS WRONG: the Notes say [2] reported no results and [3] did not test the correlation, then rank it second best in both, I would expect one consistent account, because these statements contradict each other.
# LOOKS WRONG: the example uses T_pc=600 K, I would expect a value above about 647 K for supercritical water, because the pseudocritical temperature lies above the critical temperature.
# LOOKS WRONG: T_b and T_w are typed as int, I would expect float, because they are temperatures in kelvin like T_pc.
