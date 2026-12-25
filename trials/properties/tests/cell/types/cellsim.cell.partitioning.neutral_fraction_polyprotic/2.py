"""Tests for cellsim.cell.partitioning.neutral_fraction_polyprotic.

Model under test (from the docstring):

    base : Z = 1 + sum_k prod_{i<=k} 10**(pKa_i - pH)
    acid : Z = 1 + sum_k prod_{i<=k} 10**(pH - pKa_i)
    f_neutral = 1 / Z

All expected values below are computed by hand from that formula; the
arithmetic is shown in a comment beside each one.
"""

import math

import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction_polyprotic


# ----------------------------------------------------------------------
# Single pKa: must reduce exactly to the monoprotic model
# ----------------------------------------------------------------------

def test_single_pka_base_at_pka_is_one_half():
    # Z = 1 + 10**(7.0 - 7.0) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(7.0, [7.0], "base") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_acid_at_pka_is_one_half():
    # Z = 1 + 10**(4.5 - 4.5) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(4.5, [4.5], "acid") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_base_two_units_above_pka():
    # Z = 1 + 10**(8.0 - 10.0) = 1 + 0.01 = 1.01  ->  f = 1/1.01 = 0.990099009900990
    assert neutral_fraction_polyprotic(
        10.0, [8.0], "base"
    ) == pytest.approx(0.9900990099009901, rel=1e-10)


def test_single_pka_base_one_unit_below_pka():
    # Z = 1 + 10**(8.0 - 7.0) = 1 + 10 = 11  ->  f = 1/11 = 0.0909090909...
    assert neutral_fraction_polyprotic(
        7.0, [8.0], "base"
    ) == pytest.approx(0.09090909090909091, rel=1e-10)


def test_single_pka_acid_two_units_above_pka():
    # Z = 1 + 10**(6.0 - 4.0) = 1 + 100 = 101  ->  f = 1/101 = 0.00990099009900990
    assert neutral_fraction_polyprotic(
        6.0, [4.0], "acid"
    ) == pytest.approx(0.009900990099009901, rel=1e-10)


def test_single_pka_acid_two_units_below_pka():
    # Z = 1 + 10**(4.0 - 6.0) = 1 + 0.01 = 1.01  ->  f = 1/1.01 = 0.990099009900990
    assert neutral_fraction_polyprotic(
        4.0, [6.0], "acid"
    ) == pytest.approx(0.9900990099009901, rel=1e-10)


# ----------------------------------------------------------------------
# Diprotic: the successive-protonation partition function
# ----------------------------------------------------------------------

def test_diprotic_base_chloroquine_at_cytosolic_ph():
    # pKas (10.2, 8.4) as listed in the docstring, pH 7.4
    # term1 = 10**(10.2 - 7.4) = 10**2.8  = 630.9573444801932
    # term2 = term1 * 10**(8.4 - 7.4) = 10**3.8 = 6309.573444801932
    # Z = 1 + 630.9573444801932 + 6309.573444801932 = 6941.530789282125
    # f = 1 / 6941.530789282125 = 1.4406049...e-4
    assert neutral_fraction_polyprotic(
        7.4, [10.2, 8.4], "base"
    ) == pytest.approx(1.4406049e-4, rel=1e-5)


def test_diprotic_base_chloroquine_at_lysosomal_ph():
    # pKas (10.2, 8.4), pH 4.7
    # term1 = 10**(10.2 - 4.7) = 10**5.5 = 316227.7660168379
    # term2 = term1 * 10**(8.4 - 4.7) = 10**9.2 = 1584893192.4611135
    # Z = 1 + 316227.7660168379 + 1584893192.4611135 = 1585209421.2271304
    # f = 1 / 1585209421.2271304 = 6.308325...e-10
    assert neutral_fraction_polyprotic(
        4.7, [10.2, 8.4], "base"
    ) == pytest.approx(6.308325e-10, rel=1e-5)


def test_diprotic_base_neutral_fraction_ratio_across_the_lysosomal_gradient():
    # Pure consequence of the stated formula (not of the docstring's "~2.3e5"
    # figure, whose pH pair is not stated):
    # f(7.4)/f(4.7) = Z(4.7)/Z(7.4)
    #              = 1585209421.2271304 / 6941.530789282125 = 228365.97
    ratio = (
        neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
        / neutral_fraction_polyprotic(4.7, [10.2, 8.4], "base")
    )
    assert ratio == pytest.approx(228365.97, rel=1e-4)


def test_diprotic_base_with_equal_pkas_at_that_ph():
    # pKas (5.0, 5.0), pH 5.0
    # term1 = 10**0 = 1 ; term2 = 1 * 10**0 = 1
    # Z = 1 + 1 + 1 = 3  ->  f = 1/3 = 0.3333333333333333
    assert neutral_fraction_polyprotic(
        5.0, [5.0, 5.0], "base"
    ) == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_diprotic_base_with_equal_pkas_one_unit_below():
    # pKas (7.0, 7.0), pH 6.0
    # term1 = 10**1 = 10 ; term2 = 10 * 10**1 = 100
    # Z = 1 + 10 + 100 = 111  ->  f = 1/111 = 0.009009009009009009
    assert neutral_fraction_polyprotic(
        6.0, [7.0, 7.0], "base"
    ) == pytest.approx(0.009009009009009009, rel=1e-10)


def test_diprotic_acid_with_equal_pkas_one_unit_above():
    # acid, pKas (4.0, 4.0), pH 5.0  -> exponents flip sign
    # term1 = 10**(5-4) = 10 ; term2 = 10 * 10**(5-4) = 100
    # Z = 1 + 10 + 100 = 111  ->  f = 1/111 = 0.009009009009009009
    assert neutral_fraction_polyprotic(
        5.0, [4.0, 4.0], "acid"
    ) == pytest.approx(0.009009009009009009, rel=1e-10)


# ----------------------------------------------------------------------
# Triprotic
# ----------------------------------------------------------------------

def test_triprotic_base_three_sites():
    # base, pKas (9.0, 7.0, 5.0), pH 6.0
    # term1 = 10**(9-6) = 1000
    # term2 = 1000 * 10**(7-6) = 10000
    # term3 = 10000 * 10**(5-6) = 1000
    # Z = 1 + 1000 + 10000 + 1000 = 12002  ->  f = 1/12002 = 8.331944675887352e-05
    assert neutral_fraction_polyprotic(
        6.0, [9.0, 7.0, 5.0], "base"
    ) == pytest.approx(8.331944675887352e-05, rel=1e-9)


def test_triprotic_acid_three_sites():
    # acid, pKas (4.0, 6.0, 8.0), pH 7.0  -> exponents flip sign
    # term1 = 10**(7-4) = 1000
    # term2 = 1000 * 10**(7-6) = 10000
    # term3 = 10000 * 10**(7-8) = 1000
    # Z = 1 + 1000 + 10000 + 1000 = 12002  ->  f = 1/12002 = 8.331944675887352e-05
    assert neutral_fraction_polyprotic(
        7.0, [4.0, 6.0, 8.0], "acid"
    ) == pytest.approx(8.331944675887352e-05, rel=1e-9)


def test_tetraprotic_base_all_sites_at_the_ph():
    # base, pKas (6.0, 6.0, 6.0, 6.0), pH 6.0 -> every term is 1
    # Z = 1 + 1 + 1 + 1 + 1 = 5  ->  f = 1/5 = 0.2
    assert neutral_fraction_polyprotic(
        6.0, [6.0, 6.0, 6.0, 6.0], "base"
    ) == pytest.approx(0.2, rel=1e-12)


# ----------------------------------------------------------------------
# General properties implied by f = 1/Z with Z >= 1
# ----------------------------------------------------------------------

def test_result_is_a_float_in_the_unit_interval():
    f = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert isinstance(f, float)
    assert 0.0 < f <= 1.0


def test_fraction_bounded_by_one_for_many_ph_values_and_both_ion_types():
    for pH in np.linspace(1.0, 13.0, 25):
        for ion_type in ("base", "acid"):
            f = neutral_fraction_polyprotic(float(pH), [9.0, 6.0], ion_type)
            assert 0.0 < f <= 1.0
            assert math.isfinite(f)


def test_base_neutral_fraction_increases_with_ph():
    # Z_base terms are 10**(pKa_i - pH), all decreasing in pH -> f = 1/Z increases
    values = [
        neutral_fraction_polyprotic(float(pH), [10.2, 8.4], "base")
        for pH in np.linspace(3.0, 13.0, 21)
    ]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_acid_neutral_fraction_decreases_with_ph():
    # Z_acid terms are 10**(pH - pKa_i), all increasing in pH -> f = 1/Z decreases
    values = [
        neutral_fraction_polyprotic(float(pH), [4.0, 6.0], "acid")
        for pH in np.linspace(1.0, 11.0, 21)
    ]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_base_approaches_one_far_above_all_pkas():
    # pH 20, pKas (10.2, 8.4): term1 = 10**-9.8 = 1.5849e-10,
    # term2 = 10**-21.4 = 3.98e-22 ; Z = 1 + 1.5849e-10 + ~0
    # f = 1/Z = 1 - 1.5849e-10 (to first order)
    assert neutral_fraction_polyprotic(
        20.0, [10.2, 8.4], "base"
    ) == pytest.approx(1.0 - 1.5849e-10, rel=1e-9)


def test_acid_approaches_one_far_below_all_pkas():
    # pH -2, pKas (4.0, 6.0): term1 = 10**(-2-4) = 1e-6,
    # term2 = 1e-6 * 10**(-2-6) = 1e-14
    # Z = 1 + 1e-6 + 1e-14 = 1.00000100000001
    # f = 1/Z = 0.999999000001...
    assert neutral_fraction_polyprotic(
        -2.0, [4.0, 6.0], "acid"
    ) == pytest.approx(0.9999990000019999, rel=1e-12)


def test_acid_and_base_are_mirror_images_under_sign_flip():
    # 10**(pH - pKa_i) == 10**((-pKa_i) - (-pH)), so
    # f_acid(pH, pKas) == f_base(-pH, [-p for p in pKas])
    pH = 6.3
    pkas = [4.1, 5.9, 7.2]
    assert neutral_fraction_polyprotic(pH, pkas, "acid") == pytest.approx(
        neutral_fraction_polyprotic(-pH, [-p for p in pkas], "base"), rel=1e-12
    )


def test_adding_an_extra_protonation_site_can_only_lower_the_neutral_fraction():
    # Each extra k adds a non-negative term to Z, so f = 1/Z cannot increase.
    mono = neutral_fraction_polyprotic(7.4, [10.2], "base")
    di = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    tri = neutral_fraction_polyprotic(7.4, [10.2, 8.4, 6.0], "base")
    assert mono > di > tri


def test_pka_container_type_does_not_change_the_result():
    expected = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert neutral_fraction_polyprotic(7.4, (10.2, 8.4), "base") == pytest.approx(
        expected, rel=1e-12
    )
    assert neutral_fraction_polyprotic(
        7.4, np.array([10.2, 8.4]), "base"
    ) == pytest.approx(expected, rel=1e-12)


def test_single_pka_given_as_bare_sequence_lengths_agree():
    # A one-element container must behave like the monoprotic model:
    # Z = 1 + 10**(8.4 - 7.4) = 1 + 10 = 11 -> f = 1/11 = 0.09090909090909091
    for container in ([8.4], (8.4,), np.array([8.4])):
        assert neutral_fraction_polyprotic(7.4, container, "base") == pytest.approx(
            0.09090909090909091, rel=1e-10
        )


# NOT SETTLED: the pKa list is order-dependent under the stated Z (for pH 7.4,
# [10.2, 8.4] gives Z = 6941.53 but [8.4, 10.2] gives 1 + 10 + 6309.57 = 6320.57);
# must callers supply pKas in descending order for a base and ascending for an
# acid, or does the function sort them itself?
# NOT SETTLED: the "~2.3e5x lysosomal accumulation" figure has no formula or pH
# pair attached; which two pH values and which ratio of neutral fractions (or of
# total concentrations) does that number come from?
