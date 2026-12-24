import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata

RE = 1e5
PR = 1.2
REL = 1e-9


def correction(Pr_pc, Cp_avg, Cp_b, T_b, T_w, T_pc):
    """Return F as Nu(with corrections) / Nu(without), independent of the leading constant."""
    corrected = Nu_Yamagata(RE, PR, Pr_pc=Pr_pc, Cp_avg=Cp_avg, Cp_b=Cp_b,
                            T_b=T_b, T_w=T_w, T_pc=T_pc)
    return corrected / Nu_Yamagata(RE, PR)


def test_reynolds_exponent():
    # Nu(2e5)/Nu(1e5) = 2^0.85 = 1.802501
    ratio = Nu_Yamagata(2e5, PR) / Nu_Yamagata(1e5, PR)
    assert ratio == pytest.approx(2.0**0.85, rel=REL)


def test_prandtl_exponent():
    # Nu(Pr=2.4)/Nu(Pr=1.2) = 2^0.8 = 1.741101
    ratio = Nu_Yamagata(RE, 2.4) / Nu_Yamagata(RE, 1.2)
    assert ratio == pytest.approx(2.0**0.8, rel=REL)


@pytest.mark.parametrize("Pr_pc, expected", [
    # E = (650-660)/(700-660) = -0.25
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87; F = 1.5^1.87 = 2.13447
    (1.5, 1.5**(1.44*(1.0 + 1.0/1.5) - 0.53)),
    # n2 = 1.44*(1 + 1/3) - 0.53 = 1.39; F = 1.5^1.39 = 1.75699
    (3.0, 1.5**(1.44*(1.0 + 1.0/3.0) - 0.53)),
])
def test_correction_bulk_above_pseudocritical(Pr_pc, expected):
    F = correction(Pr_pc, 3000.0, 2000.0, 660.0, 700.0, 650.0)
    assert F == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("Pr_pc, expected", [
    # E = (650-630)/(670-630) = 0.5
    # n1 = -0.77*(1 + 1/1.5) + 1.49 = 0.206667
    # F = 0.67 * 1.5^-0.05 * 1.5^0.206667 = 0.71394
    (1.5, 0.67 * 1.5**-0.05 * 1.5**(-0.77*(1.0 + 1.0/1.5) + 1.49)),
    # n1 = -0.77*(1 + 1/3) + 1.49 = 0.463333
    # F = 0.67 * 3^-0.05 * 1.5^0.463333 = 0.76526
    (3.0, 0.67 * 3.0**-0.05 * 1.5**(-0.77*(1.0 + 1.0/3.0) + 1.49)),
])
def test_correction_pseudocritical_between_bulk_and_wall(Pr_pc, expected):
    F = correction(Pr_pc, 3000.0, 2000.0, 630.0, 670.0, 650.0)
    assert F == pytest.approx(expected, rel=REL)


def test_correction_wall_below_pseudocritical_is_unity():
    # E = (650-600)/(620-600) = 2.5 > 1, so F = 1
    F = correction(1.5, 3000.0, 2000.0, 600.0, 620.0, 650.0)
    assert F == pytest.approx(1.0, rel=REL)


def test_correction_cp_average_below_bulk():
    # E = -0.25; Cp ratio = 1000/2000 = 0.5; n2 = 1.87; F = 0.5^1.87 = 0.27358
    F = correction(1.5, 1000.0, 2000.0, 660.0, 700.0, 650.0)
    assert F == pytest.approx(0.5**1.87, rel=REL)


def test_correction_equal_cp_between_bulk_and_wall():
    # E = 0.5; Cp ratio = 1; F = 0.67 * 1.5^-0.05 = 0.65655
    F = correction(1.5, 2000.0, 2000.0, 630.0, 670.0, 650.0)
    assert F == pytest.approx(0.67 * 1.5**-0.05, rel=REL)


def test_correction_equal_cp_bulk_above_pseudocritical():
    # E = -0.25; Cp ratio = 1; F = 1^n2 = 1
    F = correction(1.5, 2000.0, 2000.0, 660.0, 700.0, 650.0)
    assert F == pytest.approx(1.0, rel=REL)


def test_result_is_positive_and_finite():
    Nu = Nu_Yamagata(RE, PR)
    assert np.isfinite(Nu)
    assert Nu > 0

# NOT SETTLED: The leading constant is documented as 0.0138, but I recall Yamagata et al. (1972) giving 0.0135, which I would expect (about 2.2% lower, and the docstring example follows 0.0138). Which does the paper print? No test here depends on it.
# NOT SETTLED: The inequalities leave E = (T_pc - T_b)/(T_w - T_b) exactly 0 (T_b = T_pc) and exactly 1 (T_w = T_pc) unassigned, and the neighbouring branches give different F. Which branch applies at each?
