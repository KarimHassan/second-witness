import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata

RTOL = 1e-10


def test_docstring_example():
    # E = (600 - 650)/(700 - 650) = -1 < 0, so F = (Cp_avg/Cp_b)**n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 2.40 - 0.53 = 1.87
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    # 0.0138 * 17782.7941 * 1.1570309 * 1.0296155 = 292.3473
    assert result == pytest.approx(292.347342800, rel=1e-6)


def test_no_correction_data():
    # F = 1: Nu = 0.0138 * (1e5)**0.85 * 1.2**0.8
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8  # about 283.938
    np.testing.assert_allclose(Nu_Yamagata(Re=1e5, Pr=1.2), expected, rtol=RTOL)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (5e4, 3.0), (8e5, 7.5)])
def test_base_correlation_over_several_inputs(Re, Pr):
    # Nu = 0.0138 * Re**0.85 * Pr**0.8, with F = 1
    expected = 0.0138 * np.power(Re, 0.85) * np.power(Pr, 0.8)
    np.testing.assert_allclose(Nu_Yamagata(Re=Re, Pr=Pr), expected, rtol=RTOL)


def test_ratio_above_one_gives_unit_factor():
    # E = (600 - 500)/(550 - 500) = 2 > 1, so F = 1 despite Cp_avg != Cp_b
    result = Nu_Yamagata(Re=2e5, Pr=1.5, Pr_pc=2.0, Cp_avg=9000.0,
                         Cp_b=6000.0, T_b=500, T_w=550, T_pc=600.0)
    expected = 0.0138 * 2e5**0.85 * 1.5**0.8  # F = 1
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("Pr_pc, n1", [
    (1.5, 1.49 - 0.77 * (5.0 / 3.0)),  # 1.49 - 1.2833333 = 0.2066667
    (2.0, 0.335),                      # 1.49 - 0.77*1.5 = 0.335
    (8.0, 0.62375),                    # 1.49 - 0.77*1.125 = 0.62375
])
def test_ratio_between_zero_and_one(Pr_pc, n1):
    # E = (650 - 600)/(700 - 600) = 0.5
    result = Nu_Yamagata(Re=1e5, Pr=1.3, Pr_pc=Pr_pc, Cp_avg=9000.0,
                         Cp_b=6000.0, T_b=600, T_w=700, T_pc=650.0)
    # F = 0.67 * Pr_pc**-0.05 * (9000/6000 = 1.5)**n1
    F = 0.67 * Pr_pc**-0.05 * 1.5**n1
    expected = 0.0138 * 1e5**0.85 * 1.3**0.8 * F
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("Pr_pc, n2", [
    (1.5, 1.87),  # 1.44*(5/3) - 0.53 = 1.87
    (2.0, 1.63),  # 1.44*1.5 - 0.53 = 1.63
    (8.0, 1.09),  # 1.44*1.125 - 0.53 = 1.09
])
def test_ratio_below_zero(Pr_pc, n2):
    # E = (650 - 670)/(720 - 670) = -0.4
    result = Nu_Yamagata(Re=3e5, Pr=2.0, Pr_pc=Pr_pc, Cp_avg=4000.0,
                         Cp_b=5000.0, T_b=670, T_w=720, T_pc=650.0)
    # F = (4000/5000 = 0.8)**n2
    expected = 0.0138 * 3e5**0.85 * 2.0**0.8 * 0.8**n2
    np.testing.assert_allclose(result, expected, rtol=RTOL)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I would expect 0.0135, as I recall it from Yamagata et al. (1972); the docstring example and these tests follow 0.0138, so passing them does not verify it against the paper.
# LOOKS WRONG: the Notes say [3] considered the correlation but did not test it, then say it was second best in that database; one of these statements (or its reference number) should be corrected.
# LOOKS WRONG: the Notes say [2] reported no results for the correlation, then give it a MAD of 11.5% in [2]; the two statements need reconciling or the database distinction made explicit.
# LOOKS WRONG: the example uses T_pc = 600 K, but for supercritical water I would expect a value above the critical temperature of about 647 K, so the example is not a physical water state.
# LOOKS WRONG: T_b and T_w are annotated as int, but I would expect float, since they are temperatures in kelvin like T_pc.
