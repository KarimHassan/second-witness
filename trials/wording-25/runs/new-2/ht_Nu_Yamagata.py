import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def test_docstring_example():
    # E = (600-650)/(700-650) = -1 < 0, so F = (Cp_avg/Cp_b)**n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # F = (2080.845/2048.621)**1.87 = 1.029615
    # Nu = 0.0138 * 17782.794 * 1.157031 * 1.029615 = 292.3473
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


def test_no_extra_information_gives_uncorrected_value():
    # F = 1
    # Nu = 0.0138 * 1e5**0.85 * 1.2**0.8 = 0.0138 * 17782.794 * 1.157031 = 283.938
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    assert Nu_Yamagata(Re=1e5, Pr=1.2) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Re, Pr", [(5e4, 2.0), (2e5, 0.9), (8e5, 7.0)])
def test_uncorrected_reynolds_and_prandtl_dependence(Re, Pr):
    # Nu = 0.0138 * Re**0.85 * Pr**0.8, with F = 1
    expected = 0.0138 * Re**0.85 * Pr**0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(expected, rel=1e-10)


def test_ratio_above_one_gives_unit_factor():
    # E = (600-500)/(550-500) = 2 > 1, so F = 1
    # Nu = 0.0138 * 17782.794 * 1.157031 * 1 = 283.938
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=500.0, T_w=550.0, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_intermediate_ratio_heating():
    # E = (650-600)/(700-600) = 0.5
    # n1 = -0.77*(1 + 1/1.5) + 1.49 = 0.206667
    # F = 0.67 * 1.5**-0.05 * (3000/2000)**0.206667 = 0.67 * 1.5**0.156667 = 0.713941
    # Nu = 283.938 * 0.713941 = 202.715
    n1 = -0.77 * (1 + 1 / 1.5) + 1.49
    F = 0.67 * 1.5**-0.05 * 1.5**n1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * F
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc", [0.8, 1.0, 3.0, 8.0])
@pytest.mark.parametrize("T_pc", [610.0, 650.0, 690.0])
def test_intermediate_ratio_various_pseudocritical_prandtl(Pr_pc, T_pc):
    # E = (T_pc-600)/100 = 0.1, 0.5 or 0.9
    # n1 = -0.77*(1 + 1/Pr_pc) + 1.49
    # F = 0.67 * Pr_pc**-0.05 * (5000/2500)**n1
    n1 = -0.77 * (1 + 1 / Pr_pc) + 1.49
    F = 0.67 * Pr_pc**-0.05 * 2.0**n1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * F
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=Pr_pc, Cp_avg=5000.0,
                         Cp_b=2500.0, T_b=600.0, T_w=700.0, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=1e-10)


def test_intermediate_ratio_equal_heat_capacities():
    # E = 0.5, Cp_avg/Cp_b = 1, so F = 0.67 * 2**-0.05 = 0.647178
    # Nu = 283.938 * 0.647178 = 183.759
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 0.67 * 2.0**-0.05
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_negative_ratio_bulk_above_pseudocritical():
    # E = (600-650)/(700-650) = -1
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = (1500/2000)**1.63 = 0.625677
    # Nu = 283.938 * 0.625677 = 177.654
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 0.75**1.63
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=2.0, Cp_avg=1500.0,
                         Cp_b=2000.0, T_b=650.0, T_w=700.0, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("Pr_pc, n2", [
    (1.0, 2.35),  # 1.44*2 - 0.53
    (4.0, 1.27),  # 1.44*1.25 - 0.53
    (8.0, 1.09),  # 1.44*1.125 - 0.53
])
def test_negative_ratio_exponent(Pr_pc, n2):
    # E = (600-650)/(700-650) = -1, so F = (4000/2000)**n2 = 2**n2
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 2.0**n2
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=Pr_pc, Cp_avg=4000.0,
                         Cp_b=2000.0, T_b=650.0, T_w=700.0, T_pc=600.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_result_is_finite_positive_scalar():
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600.0, T_w=700.0, T_pc=650.0)
    assert np.isscalar(result)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: the leading constant is 0.0138, I would expect 0.0135, because that is the value I recall from reviews quoting Yamagata et al. (1972); check the paper, since the tests and example follow 0.0138.
# LOOKS WRONG: the notes say [2] and [3] did not test or report this correlation, then say it was second best in both databases; these contradict each other, so the citations or results need checking.

# WORDING: "decrees Celsius" should be "degrees Celsius".
# WORDING: T_b and T_w are typed as int in the signature but documented as float; the type label should be float.
