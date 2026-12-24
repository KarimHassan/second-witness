import numpy as np
import pytest

from ht.conv_supercritical import Nu_Yamagata


def test_docstring_example():
    # E = (600 - 650)/(700 - 650) = -1 < 0, so F = (Cp_avg/Cp_b)^n2
    # n2 = 1.44*(1 + 1/1.5) - 0.53 = 1.87
    # Nu = 0.0138 * 1e5^0.85 * 1.2^0.8 * (2080.845/2048.621)^1.87 = about 292.35
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2080.845,
                         Cp_b=2048.621, T_b=650, T_w=700, T_pc=600.0)
    assert result == pytest.approx(292.347342800, rel=1e-8)


@pytest.mark.parametrize("Re, Pr", [(1e4, 0.9), (1e5, 1.2), (5e5, 4.0)])
def test_no_extra_information_gives_uncorrected_value(Re, Pr):
    # F = 1, so Nu = 0.0138 * Re^0.85 * Pr^0.8
    expected = 0.0138 * Re**0.85 * Pr**0.8
    assert Nu_Yamagata(Re=Re, Pr=Pr) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("T_pc", [600.5, 601.0, 650.0, 699.0, 699.5])
def test_pseudocritical_between_bulk_and_wall(T_pc):
    # E = (T_pc - 600)/(700 - 600), which lies between 0 and 1
    # n1 = -0.77*(1 + 1/2) + 1.49 = 0.335
    # F = 0.67 * 2^-0.05 * (3000/2000)^0.335
    expected = 0.0138 * 1e5**0.85 * 1.5**0.8 * 0.67 * 2.0**-0.05 * 1.5**0.335
    result = Nu_Yamagata(Re=1e5, Pr=1.5, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=1e-10)


def test_middle_region_other_prandtl_and_cp_ratio():
    # E = (650 - 620)/(680 - 620) = 0.5
    # n1 = -0.77*(1 + 1/4) + 1.49 = 0.5275
    # F = 0.67 * 4^-0.05 * (5000/8000)^0.5275
    expected = 0.0138 * 2e5**0.85 * 3.0**0.8 * 0.67 * 4.0**-0.05 * 0.625**0.5275
    result = Nu_Yamagata(Re=2e5, Pr=3.0, Pr_pc=4.0, Cp_avg=5000.0,
                         Cp_b=8000.0, T_b=620, T_w=680, T_pc=650.0)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("T_pc", [599.5, 599.0, 550.0, 400.0])
def test_pseudocritical_below_bulk(T_pc):
    # E = (T_pc - 600)/(700 - 600) < 0
    # n2 = 1.44*(1 + 1/2) - 0.53 = 1.63
    # F = (3000/2000)^1.63, without the 0.67*Pr_pc^-0.05 factor
    expected = 0.0138 * 1e5**0.85 * 1.5**0.8 * 1.5**1.63
    result = Nu_Yamagata(Re=1e5, Pr=1.5, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("T_pc", [700.5, 701.0, 750.0, 900.0])
def test_pseudocritical_above_wall(T_pc):
    # E = (T_pc - 600)/(700 - 600) > 1, so F = 1
    # Nu = 0.0138 * 1e5^0.85 * 1.5^0.8
    expected = 0.0138 * 1e5**0.85 * 1.5**0.8
    result = Nu_Yamagata(Re=1e5, Pr=1.5, Pr_pc=2.0, Cp_avg=3000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=T_pc)
    assert result == pytest.approx(expected, rel=1e-10)


def test_unit_cp_ratio_below_bulk_gives_no_correction():
    # E = (600 - 650)/(700 - 650) = -1, F = 1^n2 = 1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=650, T_w=700, T_pc=600.0)
    assert np.isclose(result, expected, rtol=1e-10, atol=0.0)


def test_unit_cp_ratio_middle_region_keeps_prefactor():
    # E = (650 - 600)/(700 - 600) = 0.5, F = 0.67 * 1.5^-0.05 * 1^n1
    expected = 0.0138 * 1e5**0.85 * 1.2**0.8 * 0.67 * 1.5**-0.05
    result = Nu_Yamagata(Re=1e5, Pr=1.2, Pr_pc=1.5, Cp_avg=2000.0,
                         Cp_b=2000.0, T_b=600, T_w=700, T_pc=650.0)
    assert np.isclose(result, expected, rtol=1e-10, atol=0.0)


# LOOKS WRONG: the leading constant is stated as 0.0138, but I would expect 0.0135, the value I recall from Yamagata et al. (1972); the example and these tests follow 0.0138, so check it against the paper.
# LOOKS WRONG: the notes say [3] considered but did not test the correlation and [2] reported no results, then give second-best rankings for both; I would expect one account per source, possibly with different reference numbers.
# LOOKS WRONG: T_b and T_w are annotated as int, but I would expect float, because they are temperatures in K and T_pc is a float.
