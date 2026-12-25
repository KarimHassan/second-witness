import math

import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction_polyprotic


# --- Reduction to the monoprotic case (single pKa) ---------------------------

def test_single_pka_base_at_pka_equals_one_half():
    # base, n=1: Z = 1 + 10^(pKa - pH) = 1 + 10^0 = 2  ->  f = 1/2
    assert neutral_fraction_polyprotic(7.0, [7.0], "base") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_acid_at_pka_equals_one_half():
    # acid, n=1: Z = 1 + 10^(pH - pKa) = 1 + 10^0 = 2  ->  f = 1/2
    assert neutral_fraction_polyprotic(7.0, [7.0], "acid") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_base_two_units_below_pka():
    # base: Z = 1 + 10^(5.0 - 7.0) = 1 + 0.01 = 1.01  ->  f = 1/1.01 = 0.99009900990099...
    assert neutral_fraction_polyprotic(7.0, [5.0], "base") == pytest.approx(
        0.9900990099009901, rel=1e-12
    )


def test_single_pka_acid_two_units_above_pka():
    # acid: Z = 1 + 10^(9.0 - 7.0) = 1 + 100 = 101  ->  f = 1/101 = 0.00990099009900990
    assert neutral_fraction_polyprotic(9.0, [7.0], "acid") == pytest.approx(
        0.009900990099009901, rel=1e-12
    )


# --- Multi-site partition function: Z = 1 + sum_k prod_{i<=k} 10^(pKa_i - pH) -

def test_diprotic_base_chloroquine_at_blood_ph():
    # pKas (10.2, 8.4) at pH 7.4, base:
    #   term1 = 10^(10.2-7.4) = 10^2.8          = 630.9573445
    #   term2 = term1 * 10^(8.4-7.4) = 10^3.8   = 6309.573445
    #   Z = 1 + 630.9573445 + 6309.573445       = 6941.530789
    #   f = 1/Z                                 = 1.4406043e-4
    assert neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base") == pytest.approx(
        1.4406043e-4, rel=1e-6
    )


def test_diprotic_base_chloroquine_at_lysosomal_ph():
    # pKas (10.2, 8.4) at pH 4.5, base:
    #   term1 = 10^(10.2-4.5) = 10^5.7          = 501187.2336
    #   term2 = term1 * 10^(8.4-4.5) = 10^9.6   = 3981071705.5
    #   Z = 1 + 501187.2336 + 3981071705.5      = 3981572893.7
    #   f = 1/Z                                 = 2.5115693e-10
    assert neutral_fraction_polyprotic(4.5, [10.2, 8.4], "base") == pytest.approx(
        2.5115693e-10, rel=1e-6
    )


def test_diprotic_acid_three_sites_of_difference():
    # pKas (3.0, 4.0) at pH 5.0, acid (exponents flip sign):
    #   term1 = 10^(5.0-3.0) = 100
    #   term2 = 100 * 10^(5.0-4.0) = 1000
    #   Z = 1 + 100 + 1000 = 1101  ->  f = 1/1101 = 9.0826521e-4
    assert neutral_fraction_polyprotic(5.0, [3.0, 4.0], "acid") == pytest.approx(
        9.0826521344232516e-4, rel=1e-9
    )


def test_triprotic_base_integer_exponents():
    # pKas (9.0, 8.0, 7.0) at pH 7.0, base:
    #   term1 = 10^(9-7) = 100
    #   term2 = 100 * 10^(8-7) = 1000
    #   term3 = 1000 * 10^(7-7) = 1000
    #   Z = 1 + 100 + 1000 + 1000 = 2101  ->  f = 1/2101 = 4.7596383e-4
    assert neutral_fraction_polyprotic(7.0, [9.0, 8.0, 7.0], "base") == pytest.approx(
        4.7596382674916707e-4, rel=1e-9
    )


def test_triprotic_acid_integer_exponents():
    # pKas (5.0, 6.0, 7.0) at pH 7.0, acid:
    #   term1 = 10^(7-5) = 100
    #   term2 = 100 * 10^(7-6) = 1000
    #   term3 = 1000 * 10^(7-7) = 1000
    #   Z = 1 + 100 + 1000 + 1000 = 2101  ->  f = 1/2101 = 4.7596383e-4
    assert neutral_fraction_polyprotic(7.0, [5.0, 6.0, 7.0], "acid") == pytest.approx(
        4.7596382674916707e-4, rel=1e-9
    )


def test_acid_is_mirror_image_of_base_about_the_ph():
    # base exponents (pKa_i - pH) for pKas (9,8) at pH 7 are (+2,+1);
    # acid exponents (pH - pKa_i) for pKas (5,6) at pH 7 are also (+2,+1);
    # same Z = 1 + 100 + 1000 = 1101, so the two calls must agree exactly.
    base = neutral_fraction_polyprotic(7.0, [9.0, 8.0], "base")
    acid = neutral_fraction_polyprotic(7.0, [5.0, 6.0], "acid")
    assert base == pytest.approx(acid, rel=1e-12)
    assert base == pytest.approx(1.0 / 1101.0, rel=1e-12)  # 1/(1+100+1000)


# --- General properties implied by f = 1/Z with Z = 1 + (positive terms) ------

def test_fraction_is_bounded_in_zero_one_over_wide_ph_range():
    # Every term in Z is a positive power of ten, so Z >= 1 and 0 < f <= 1.
    for pH in np.linspace(0.0, 14.0, 29):
        for ion_type, pkas in (("base", [10.2, 8.4]), ("acid", [3.1, 4.9, 6.2])):
            f = neutral_fraction_polyprotic(float(pH), pkas, ion_type)
            assert 0.0 < f <= 1.0


def test_base_fraction_increases_monotonically_with_ph():
    # base terms 10^(pKa_i - pH) shrink as pH rises, so Z falls and f = 1/Z rises.
    vals = [neutral_fraction_polyprotic(float(pH), [10.2, 8.4], "base")
            for pH in np.linspace(2.0, 13.0, 23)]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_acid_fraction_decreases_monotonically_with_ph():
    # acid terms 10^(pH - pKa_i) grow as pH rises, so Z grows and f = 1/Z falls.
    vals = [neutral_fraction_polyprotic(float(pH), [3.1, 4.9], "acid")
            for pH in np.linspace(2.0, 13.0, 23)]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_base_fraction_tends_to_one_far_above_highest_pka():
    # pH 30 vs pKas (10.2, 8.4): terms are 10^-19.8 and 10^-41.4, so Z = 1 + ~0
    # -> f = 1 to within double precision.
    assert neutral_fraction_polyprotic(30.0, [10.2, 8.4], "base") == pytest.approx(1.0, abs=1e-15)


def test_acid_fraction_tends_to_zero_far_above_pkas():
    # pH 14 vs pKas (3.0, 4.0), acid:
    #   term1 = 10^11, term2 = 10^11 * 10^10 = 10^21
    #   Z = 1 + 1e11 + 1e21 = 1.00000000001e21  ->  f = 9.99999999990e-22
    f = neutral_fraction_polyprotic(14.0, [3.0, 4.0], "acid")
    assert f == pytest.approx(9.9999999999e-22, rel=1e-6)


def test_adding_a_second_protonation_site_lowers_the_neutral_fraction():
    # Z gains a strictly positive term 10^(pKa1-pH)*10^(pKa2-pH) when a second
    # site is added, so f must strictly decrease: mono 1/(1+10^2.8)=1.58213e-3
    # vs di 1/6941.530789 = 1.4406043e-4.
    mono = neutral_fraction_polyprotic(7.4, [10.2], "base")
    di = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert mono == pytest.approx(1.5821341e-3, rel=1e-6)  # 1/(1 + 630.9573445)
    assert di < mono


def test_accepts_tuple_and_numpy_array_pka_containers():
    # Z does not depend on the container type; all three must give 1/6941.530789.
    expected = 1.4406043e-4
    for pkas in ([10.2, 8.4], (10.2, 8.4), np.array([10.2, 8.4])):
        assert neutral_fraction_polyprotic(7.4, pkas, "base") == pytest.approx(
            expected, rel=1e-6
        )


def test_returns_plain_finite_float():
    f = neutral_fraction_polyprotic(5.0, [8.0, 6.0], "base")
    assert isinstance(f, float)
    assert math.isfinite(f)


def test_half_unit_offsets_give_exact_power_of_ten_arithmetic():
    # pKas (7.5, 6.5) at pH 6.5, base:
    #   term1 = 10^(7.5-6.5) = 10
    #   term2 = 10 * 10^(6.5-6.5) = 10
    #   Z = 1 + 10 + 10 = 21  ->  f = 1/21 = 0.047619047619...
    assert neutral_fraction_polyprotic(6.5, [7.5, 6.5], "base") == pytest.approx(
        1.0 / 21.0, rel=1e-12
    )


# NOT SETTLED: the quoted "~2.3e5x lysosomal accumulation" for chloroquine has no
# stated reference pH pair — the doc's own formula gives 5.7e5 for pH 7.4 -> 4.5
# and 2.3e5 only for pH 7.4 -> 4.7; which cytosolic/lysosomal pH values define it?
# NOT SETTLED: the successive product Pi_{i<=k} makes Z depend on the order of
# `pKas` (base [10.2, 8.4] gives Z=6941.5 but [8.4, 10.2] gives Z=6320.6 at pH 7.4)
# — must the caller pass them in a specific order, or does the function sort them?
