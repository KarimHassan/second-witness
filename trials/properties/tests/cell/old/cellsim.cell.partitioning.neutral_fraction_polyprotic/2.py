"""Tests for cellsim.cell.partitioning.neutral_fraction_polyprotic.

All expected values are derived only from the documented partition function

    base:  Z = 1 + sum_k prod_{i<=k} 10**(pKa_i - pH)
    acid:  Z = 1 + sum_k prod_{i<=k} 10**(pH - pKa_i)
    f_neutral = 1 / Z
"""

import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction_polyprotic


def test_single_pka_base_at_its_pka_is_one_half():
    # Z = 1 + 10**(7.0 - 7.0) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(7.0, [7.0], "base") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_acid_at_its_pka_is_one_half():
    # Z = 1 + 10**(4.5 - 4.5) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(4.5, [4.5], "acid") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_base_two_units_below_pka():
    # Z = 1 + 10**(9.4 - 7.4) = 1 + 100 = 101  ->  f = 1/101 = 9.900990099e-03
    expected = 1.0 / 101.0
    assert neutral_fraction_polyprotic(7.4, [9.4], "base") == pytest.approx(expected, rel=1e-12)


def test_single_pka_acid_two_units_above_pka():
    # Z = 1 + 10**(6.0 - 4.0) = 1 + 100 = 101  ->  f = 1/101 = 9.900990099e-03
    expected = 1.0 / 101.0
    assert neutral_fraction_polyprotic(6.0, [4.0], "acid") == pytest.approx(expected, rel=1e-12)


def test_single_pka_base_far_above_pka_tends_to_one():
    # Z = 1 + 10**(4.0 - 10.0) = 1 + 1e-6 = 1.000001  ->  f = 9.99999e-01
    expected = 1.0 / (1.0 + 10.0 ** -6.0)
    assert neutral_fraction_polyprotic(10.0, [4.0], "base") == pytest.approx(expected, rel=1e-12)


def test_single_pka_acid_far_below_pka_tends_to_one():
    # Z = 1 + 10**(4.0 - 10.0) = 1.000001  ->  f = 9.99999e-01
    expected = 1.0 / (1.0 + 10.0 ** -6.0)
    assert neutral_fraction_polyprotic(4.0, [10.0], "acid") == pytest.approx(expected, rel=1e-12)


def test_diprotic_base_chloroquine_at_plasma_ph():
    # pKas (10.2, 8.4) at pH 7.4:
    #   k=1: 10**(10.2-7.4) = 10**2.8  = 6.309573e+02
    #   k=2: 10**2.8 * 10**(8.4-7.4) = 10**3.8 = 6.309573e+03
    #   Z = 1 + 630.9573 + 6309.5734 = 6.94153e+03  ->  f = 1.440606e-04
    expected = 1.0 / (1.0 + 10.0 ** 2.8 + 10.0 ** 3.8)
    got = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert got == pytest.approx(expected, rel=1e-10)
    assert got == pytest.approx(1.440606e-04, rel=1e-5)


def test_diprotic_base_chloroquine_at_lysosomal_ph():
    # pKas (10.2, 8.4) at pH 4.5:
    #   k=1: 10**(10.2-4.5) = 10**5.7 = 5.011872e+05
    #   k=2: 10**5.7 * 10**(8.4-4.5) = 10**9.6 = 3.981072e+09
    #   Z = 1 + 5.011872e5 + 3.981072e9 = 3.981573e+09  ->  f = 2.511566e-10
    expected = 1.0 / (1.0 + 10.0 ** 5.7 + 10.0 ** 9.6)
    got = neutral_fraction_polyprotic(4.5, [10.2, 8.4], "base")
    assert got == pytest.approx(expected, rel=1e-10)
    assert got == pytest.approx(2.511566e-10, rel=1e-5)


def test_triprotic_base_explicit_integer_powers():
    # pKas (9.0, 7.0, 5.0) at pH 6.0:
    #   k=1: 10**(9-6) = 1e3
    #   k=2: 1e3 * 10**(7-6) = 1e4
    #   k=3: 1e4 * 10**(5-6) = 1e3
    #   Z = 1 + 1000 + 10000 + 1000 = 12001 + 1 = 12002  ->  f = 1/12002 = 8.331945e-05
    expected = 1.0 / 12002.0
    assert neutral_fraction_polyprotic(6.0, [9.0, 7.0, 5.0], "base") == pytest.approx(
        expected, rel=1e-10
    )


def test_triprotic_acid_explicit_integer_powers():
    # pKas (3.0, 5.0, 7.0) at pH 6.0, exponents flipped to (pH - pKa_i):
    #   k=1: 10**(6-3) = 1e3
    #   k=2: 1e3 * 10**(6-5) = 1e4
    #   k=3: 1e4 * 10**(6-7) = 1e3
    #   Z = 1 + 1000 + 10000 + 1000 = 12002  ->  f = 1/12002 = 8.331945e-05
    expected = 1.0 / 12002.0
    assert neutral_fraction_polyprotic(6.0, [3.0, 5.0, 7.0], "acid") == pytest.approx(
        expected, rel=1e-10
    )


def test_diprotic_acid_matches_partition_function():
    # pKas (3.1, 4.8) at pH 7.0:
    #   k=1: 10**(7.0-3.1) = 10**3.9 = 7.943282e+03
    #   k=2: 10**3.9 * 10**(7.0-4.8) = 10**6.1 = 1.258925e+06
    #   Z = 1 + 7943.282 + 1258925.4 = 1.266870e+06  ->  f = 7.893483e-07
    expected = 1.0 / (1.0 + 10.0 ** 3.9 + 10.0 ** 6.1)
    got = neutral_fraction_polyprotic(7.0, [3.1, 4.8], "acid")
    assert got == pytest.approx(expected, rel=1e-10)
    assert got == pytest.approx(7.893483e-07, rel=1e-5)


def test_acid_is_mirror_image_of_base_about_a_reflection_point():
    # Reflecting pH and every pKa about c = 10 turns (pH - pKa) into (pKa' - pH'),
    # so the base and acid partition functions coincide term by term:
    #   base: pKas (10.2, 8.4) at pH 7.4 -> 1 + 10**2.8 + 10**3.8
    #   acid: pKas (9.8, 11.6) at pH 12.6 -> 1 + 10**(12.6-9.8) + 10**2.8 * 10**(12.6-11.6)
    #                                     = 1 + 10**2.8 + 10**3.8
    base = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    acid = neutral_fraction_polyprotic(12.6, [9.8, 11.6], "acid")
    assert base == pytest.approx(acid, rel=1e-10)


def test_single_pka_list_equals_monoprotic_closed_form():
    # "Reduces exactly to neutral_fraction for a single pKa":
    # base, pH 5.0, pKa 8.0 -> Z = 1 + 10**3 = 1001 -> f = 1/1001 = 9.990010e-04
    expected = 1.0 / 1001.0
    assert neutral_fraction_polyprotic(5.0, [8.0], "base") == pytest.approx(expected, rel=1e-12)


def test_second_site_multiplies_the_charged_states():
    # Adding a second basic site multiplies the k=2 term in by 10**(pKa_2 - pH):
    #   one site:  Z1 = 1 + 10**(10.2-7.4) = 1 + 10**2.8 = 631.9573
    #   two sites: Z2 = Z1 + 10**2.8 * 10**(8.4-7.4) = 631.9573 + 6309.5734 = 6941.5307
    # so f(two sites) < f(one site), i.e. the diprotic drug is far less neutral.
    one = neutral_fraction_polyprotic(7.4, [10.2], "base")
    two = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert one == pytest.approx(1.0 / (1.0 + 10.0 ** 2.8), rel=1e-12)
    assert two == pytest.approx(1.0 / (1.0 + 10.0 ** 2.8 + 10.0 ** 3.8), rel=1e-10)
    assert two < one


def test_base_neutral_fraction_increases_with_ph():
    # Every term 10**(pKa_i - pH) shrinks as pH rises, so Z falls and f = 1/Z rises.
    values = [neutral_fraction_polyprotic(pH, [10.2, 8.4], "base") for pH in np.arange(3.0, 12.1, 0.5)]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_acid_neutral_fraction_decreases_with_ph():
    # Every term 10**(pH - pKa_i) grows as pH rises, so Z grows and f = 1/Z falls.
    values = [neutral_fraction_polyprotic(pH, [3.1, 4.8], "acid") for pH in np.arange(1.0, 10.1, 0.5)]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_fraction_is_bounded_in_zero_one_over_wide_grid():
    # Z = 1 + (non-negative terms) >= 1, so 0 < f = 1/Z <= 1 always.
    for pH in np.arange(0.0, 14.01, 0.5):
        for ion_type, pKas in (("base", [10.2, 8.4]), ("acid", [3.1, 4.8, 9.0])):
            f = neutral_fraction_polyprotic(float(pH), pKas, ion_type)
            assert 0.0 < f <= 1.0


def test_base_approaches_one_well_above_all_pkas():
    # pKas (4.0, 3.0) at pH 12.0: terms 10**-8 and 10**-8 * 10**-9 = 10**-17
    #   Z = 1 + 1e-8 + 1e-17  ->  f = 1 - 1e-8 (to within 1e-16)
    expected = 1.0 / (1.0 + 1e-8 + 1e-17)
    got = neutral_fraction_polyprotic(12.0, [4.0, 3.0], "base")
    assert got == pytest.approx(expected, rel=1e-12)
    assert got < 1.0


def test_accepts_numpy_array_of_pkas():
    # Same arithmetic as the chloroquine plasma case: Z = 1 + 10**2.8 + 10**3.8
    expected = 1.0 / (1.0 + 10.0 ** 2.8 + 10.0 ** 3.8)
    got = neutral_fraction_polyprotic(7.4, np.array([10.2, 8.4]), "base")
    assert got == pytest.approx(expected, rel=1e-10)


def test_accepts_tuple_of_pkas():
    # Z = 1 + 10**(9-6) + 1e3*10**(7-6) + 1e4*10**(5-6) = 12002 -> f = 8.331945e-05
    expected = 1.0 / 12002.0
    assert neutral_fraction_polyprotic(6.0, (9.0, 7.0, 5.0), "base") == pytest.approx(
        expected, rel=1e-10
    )


def test_returns_a_real_scalar():
    got = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert np.isscalar(got) or np.ndim(got) == 0
    assert float(got) == pytest.approx(1.0 / (1.0 + 10.0 ** 2.8 + 10.0 ** 3.8), rel=1e-10)


def test_tetraprotic_base_nested_products():
    # pKas (8.0, 7.0, 6.0, 5.0) at pH 5.0:
    #   k=1: 10**3 = 1e3
    #   k=2: 1e3 * 10**2 = 1e5
    #   k=3: 1e5 * 10**1 = 1e6
    #   k=4: 1e6 * 10**0 = 1e6
    #   Z = 1 + 1e3 + 1e5 + 1e6 + 1e6 = 2101001  ->  f = 4.759637e-07
    expected = 1.0 / 2101001.0
    assert neutral_fraction_polyprotic(5.0, [8.0, 7.0, 6.0, 5.0], "base") == pytest.approx(
        expected, rel=1e-10
    )


def test_base_and_acid_differ_for_the_same_pkas():
    # pH 7.0, pKas (9.0, 8.0):
    #   base: Z = 1 + 10**2 + 10**2 * 10**1 = 1 + 100 + 1000 = 1101   -> f = 9.082652e-04
    #   acid: Z = 1 + 10**-2 + 10**-2 * 10**-1 = 1 + 0.01 + 0.001 = 1.011 -> f = 9.891197e-01
    assert neutral_fraction_polyprotic(7.0, [9.0, 8.0], "base") == pytest.approx(
        1.0 / 1101.0, rel=1e-10
    )
    assert neutral_fraction_polyprotic(7.0, [9.0, 8.0], "acid") == pytest.approx(
        1.0 / 1.011, rel=1e-10
    )


# NOT SETTLED: the "~2.3e5x lysosomal accumulation" figure has no stated formula or
# compartment pH pair (f(7.4)/f(4.5) from the given Z is 5.74e5, while f(7.4)/f(4.7)
# is 2.28e5) — which pH values and which ratio definition does the author mean?
# NOT SETTLED: pKa_1...pKa_n is order-dependent in the nested products (for a base,
# [10.2, 8.4] and [8.4, 10.2] give different Z) — must callers pass them in a fixed
# order (descending for bases, ascending for acids?), or does the function sort them?
