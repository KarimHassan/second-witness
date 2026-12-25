"""Tests for cellsim.cell.partitioning.neutral_fraction_polyprotic.

The docstring gives the formula explicitly, so most expected values are
computed from it directly:

    base :  Z = 1 + sum_k prod_{i<=k} 10^(pKa_i - pH),  f = 1/Z
    acid :  Z = 1 + sum_k prod_{i<=k} 10^(pH - pKa_i),  f = 1/Z
"""

import math

import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction_polyprotic


# ---------------------------------------------------------------------------
# Exact values from the stated partition function
# ---------------------------------------------------------------------------


def test_monoprotic_base_at_pka_is_one_half():
    # one pKa, pH == pKa:  Z = 1 + 10^0 = 2  ->  f = 1/2 = 0.5
    got = neutral_fraction_polyprotic(8.0, [8.0], "base")
    assert math.isclose(got, 0.5, rel_tol=1e-9)


def test_monoprotic_acid_at_pka_is_one_half():
    # one pKa, pH == pKa:  Z = 1 + 10^0 = 2  ->  f = 1/2 = 0.5
    got = neutral_fraction_polyprotic(4.0, [4.0], "acid")
    assert math.isclose(got, 0.5, rel_tol=1e-9)


def test_monoprotic_base_matches_single_pka_formula():
    # pH 6.0, pKa 8.0:  Z = 1 + 10^(8.0-6.0) = 1 + 100 = 101
    #                   f = 1/101 = 9.9009900990e-3
    got = neutral_fraction_polyprotic(6.0, [8.0], "base")
    assert math.isclose(got, 9.9009900990e-3, rel_tol=1e-7)


def test_monoprotic_acid_matches_single_pka_formula():
    # pH 6.0, pKa 4.0:  Z = 1 + 10^(6.0-4.0) = 1 + 100 = 101
    #                   f = 1/101 = 9.9009900990e-3
    got = neutral_fraction_polyprotic(6.0, [4.0], "acid")
    assert math.isclose(got, 9.9009900990e-3, rel_tol=1e-7)


def test_monoprotic_base_reduces_to_sigmoid_over_many_ph():
    # "Reduces exactly to neutral_fraction for a single pKa":
    # f(pH) = 1 / (1 + 10^(pKa - pH)) for every pH
    pka = 7.5
    for ph in [3.0, 5.0, 6.5, 7.5, 8.25, 10.0, 12.0]:
        expected = 1.0 / (1.0 + 10.0 ** (pka - ph))
        assert math.isclose(
            neutral_fraction_polyprotic(ph, [pka], "base"), expected, rel_tol=1e-9
        )


def test_monoprotic_acid_reduces_to_sigmoid_over_many_ph():
    # acid: exponents flip sign -> f(pH) = 1 / (1 + 10^(pH - pKa))
    pka = 4.5
    for ph in [1.0, 3.0, 4.5, 6.0, 7.4, 9.0]:
        expected = 1.0 / (1.0 + 10.0 ** (ph - pka))
        assert math.isclose(
            neutral_fraction_polyprotic(ph, [pka], "acid"), expected, rel_tol=1e-9
        )


def test_diprotic_base_chloroquine_at_cytosolic_ph():
    # pKas (10.2, 8.4), pH 7.4
    # t1 = 10^(10.2-7.4) = 10^2.8      = 630.9573445
    # t2 = t1 * 10^(8.4-7.4) = t1*10   = 6309.573445
    # Z  = 1 + 630.9573445 + 6309.573445 = 6941.530790
    # f  = 1/6941.530790 = 1.4406044e-4
    got = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert math.isclose(got, 1.4406044e-4, rel_tol=1e-5)


def test_diprotic_base_chloroquine_at_lysosomal_ph():
    # pKas (10.2, 8.4), pH 4.7
    # t1 = 10^(10.2-4.7) = 10^5.5       = 316227.766
    # t2 = t1 * 10^(8.4-4.7) = 10^9.2   = 1584893192.46
    # Z  = 1 + 316227.766 + 1584893192.46 = 1585209421.2
    # f  = 1/1585209421.2 = 6.30834e-10
    got = neutral_fraction_polyprotic(4.7, [10.2, 8.4], "base")
    assert math.isclose(got, 6.30834e-10, rel_tol=1e-4)


def test_diprotic_base_two_pka_general_case():
    # pKas (9.0, 6.0), pH 5.0
    # t1 = 10^(9.0-5.0) = 1e4
    # t2 = 1e4 * 10^(6.0-5.0) = 1e5
    # Z  = 1 + 1e4 + 1e5 = 110001  ->  f = 1/110001 = 9.0908264e-6
    got = neutral_fraction_polyprotic(5.0, [9.0, 6.0], "base")
    assert math.isclose(got, 9.0908264e-6, rel_tol=1e-6)


def test_diprotic_acid_two_pka_general_case():
    # acid, pKas (3.0, 5.0), pH 6.0 ; exponents flip sign
    # t1 = 10^(6.0-3.0) = 1e3
    # t2 = 1e3 * 10^(6.0-5.0) = 1e4
    # Z  = 1 + 1e3 + 1e4 = 11001  ->  f = 1/11001 = 9.0901736e-5
    got = neutral_fraction_polyprotic(6.0, [3.0, 5.0], "acid")
    assert math.isclose(got, 9.0901736e-5, rel_tol=1e-6)


def test_triprotic_base_three_pka_general_case():
    # base, pKas (9.0, 7.0, 5.0), pH 5.0
    # t1 = 10^(9-5) = 1e4
    # t2 = 1e4 * 10^(7-5) = 1e6
    # t3 = 1e6 * 10^(5-5) = 1e6
    # Z  = 1 + 1e4 + 1e6 + 1e6 = 2010001 -> f = 1/2010001 = 4.9751244e-7
    got = neutral_fraction_polyprotic(5.0, [9.0, 7.0, 5.0], "base")
    assert math.isclose(got, 4.9751244e-7, rel_tol=1e-7)


def test_triprotic_acid_three_pka_general_case():
    # acid, pKas (2.0, 4.0, 6.0), pH 7.0
    # t1 = 10^(7-2) = 1e5
    # t2 = 1e5 * 10^(7-4) = 1e8
    # t3 = 1e8 * 10^(7-6) = 1e9
    # Z  = 1 + 1e5 + 1e8 + 1e9 = 1100100001 -> f = 9.0900826e-10
    got = neutral_fraction_polyprotic(7.0, [2.0, 4.0, 6.0], "acid")
    assert math.isclose(got, 9.0900826e-10, rel_tol=1e-6)


def test_accepts_tuple_and_numpy_array_of_pkas():
    # same pKas, three container types -> identical value
    # pH 7.4, pKas (10.2, 8.4): f = 1/6941.530790 = 1.4406044e-4 (see above)
    as_list = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    as_tuple = neutral_fraction_polyprotic(7.4, (10.2, 8.4), "base")
    as_array = neutral_fraction_polyprotic(7.4, np.array([10.2, 8.4]), "base")
    assert math.isclose(as_list, as_tuple, rel_tol=1e-12)
    assert math.isclose(as_list, as_array, rel_tol=1e-12)
    assert math.isclose(as_list, 1.4406044e-4, rel_tol=1e-5)


def test_extra_site_at_far_ph_barely_changes_result():
    # base pKas (9.0, 2.0) at pH 8.0: the second site is 6 log units below pH
    # t1 = 10^(9-8) = 10 ; t2 = 10 * 10^(2-8) = 1e-5
    # Z = 1 + 10 + 1e-5 = 11.00001 -> f = 0.090909008
    # i.e. essentially the monoprotic value 1/11 = 0.0909090909
    got = neutral_fraction_polyprotic(8.0, [9.0, 2.0], "base")
    assert math.isclose(got, 0.090909008, rel_tol=1e-7)
    assert math.isclose(got, 1.0 / 11.0, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# Structural properties: bounds, monotonicity, discrimination
# ---------------------------------------------------------------------------


def test_result_is_finite_and_within_zero_to_one():
    # f = 1/Z with Z = 1 + (sum of positive terms) >= 1, so 0 < f <= 1 always,
    # and f is a fraction of molecules so it cannot leave [0, 1] under any
    # sign convention.
    for ph in [1.0, 4.7, 7.4, 9.0, 13.0]:
        for pkas in ([8.0], [10.2, 8.4], [9.0, 7.0, 5.0], [3.0, 5.0]):
            for ion in ("base", "acid"):
                got = neutral_fraction_polyprotic(ph, pkas, ion)
                assert np.isfinite(got)
                assert 0.0 < got <= 1.0


def test_base_neutral_fraction_increases_with_ph():
    # A base is protonated (charged) at low pH, so the neutral fraction must
    # rise monotonically with pH for any sensible formulation.
    phs = [2.0, 4.7, 6.0, 7.4, 9.0, 11.0, 13.0]
    vals = [neutral_fraction_polyprotic(p, [10.2, 8.4], "base") for p in phs]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_acid_neutral_fraction_decreases_with_ph():
    # An acid deprotonates (becomes charged) as pH rises, so its neutral
    # fraction must fall monotonically with pH.
    phs = [1.0, 3.0, 4.5, 6.0, 7.4, 9.0, 11.0]
    vals = [neutral_fraction_polyprotic(p, [3.0, 5.0], "acid") for p in phs]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_adding_a_protonation_site_cannot_raise_neutral_fraction():
    # Z gains a strictly positive term for each extra site, so f = 1/Z can only
    # shrink: more ionisable sites means more charged states.
    one = neutral_fraction_polyprotic(5.0, [9.0], "base")
    two = neutral_fraction_polyprotic(5.0, [9.0, 7.0], "base")
    three = neutral_fraction_polyprotic(5.0, [9.0, 7.0, 5.0], "base")
    assert three < two < one


def test_higher_base_pka_lowers_neutral_fraction():
    # A stronger base (higher pKa) is more protonated at fixed pH, so less of
    # it is neutral; true for any monotone formulation of the quantity.
    weaker = neutral_fraction_polyprotic(7.4, [8.0, 6.0], "base")
    stronger = neutral_fraction_polyprotic(7.4, [11.0, 9.0], "base")
    assert stronger < weaker


def test_lower_acid_pka_lowers_neutral_fraction():
    # A stronger acid (lower pKa) is more deprotonated at fixed pH.
    weaker = neutral_fraction_polyprotic(7.4, [8.0, 10.0], "acid")
    stronger = neutral_fraction_polyprotic(7.4, [2.0, 4.0], "acid")
    assert stronger < weaker


def test_different_inputs_give_different_results():
    # sanity: the function is not a constant
    vals = {
        neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base"),
        neutral_fraction_polyprotic(4.7, [10.2, 8.4], "base"),
        neutral_fraction_polyprotic(7.4, [4.0], "acid"),
        neutral_fraction_polyprotic(7.4, [8.0], "base"),
    }
    assert len(vals) == 4


def test_base_far_above_all_pkas_is_essentially_fully_neutral():
    # pH 14 with pKas (10.2, 8.4):
    # t1 = 10^(10.2-14) = 10^-3.8 = 1.58489e-4
    # t2 = t1 * 10^(8.4-14) = 10^-9.4 = 3.98107e-10
    # Z = 1.000158489 -> f = 0.99984154
    got = neutral_fraction_polyprotic(14.0, [10.2, 8.4], "base")
    assert math.isclose(got, 0.99984154, rel_tol=1e-7)
    assert got < 1.0


def test_acid_far_below_all_pkas_is_essentially_fully_neutral():
    # pH 0 with pKas (4.0, 6.0):
    # t1 = 10^(0-4) = 1e-4 ; t2 = 1e-4 * 10^(0-6) = 1e-10
    # Z = 1.0001000001 -> f = 0.99990000
    got = neutral_fraction_polyprotic(0.0, [4.0, 6.0], "acid")
    assert math.isclose(got, 0.9999000, rel_tol=1e-6)
    assert got < 1.0


def test_polyprotic_base_traps_harder_than_monoprotic():
    # "Diprotic bases trap far harder than the monoprotic model allows":
    # the neutral-fraction ratio f(pH_out)/f(pH_in) must be larger for the
    # diprotic drug than for a monoprotic one with the same leading pKa.
    mono = neutral_fraction_polyprotic(7.4, [10.2], "base") / \
        neutral_fraction_polyprotic(4.7, [10.2], "base")
    di = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base") / \
        neutral_fraction_polyprotic(4.7, [10.2, 8.4], "base")
    assert di > mono


def test_chloroquine_trapping_ratio_matches_documented_magnitude():
    # Docstring: chloroquine (pKa 10.2, 8.4) predicts ~2.3e5x accumulation.
    # With the stated Z and a lysosomal pH of 4.7:
    #   f(7.4) = 1.4406044e-4 ; f(4.7) = 6.30834e-10
    #   ratio  = 1.4406044e-4 / 6.30834e-10 = 2.2837e5
    out = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    inn = neutral_fraction_polyprotic(4.7, [10.2, 8.4], "base")
    ratio = out / inn
    assert 1.5e5 < ratio < 3.5e5  # wide: the lysosomal pH is not stated


def test_results_are_plain_finite_floats():
    got = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert isinstance(got, float) or np.isscalar(got)
    assert np.isfinite(float(got))


def test_function_is_pure_and_does_not_mutate_pka_input():
    pkas = [10.2, 8.4]
    first = neutral_fraction_polyprotic(7.4, pkas, "base")
    second = neutral_fraction_polyprotic(7.4, pkas, "base")
    assert pkas == [10.2, 8.4]
    assert first == second


@pytest.mark.parametrize(
    "ph,pkas,expected",
    [
        # base, pH 7.0, pKas (7.0, 7.0): t1 = 1, t2 = 1 -> Z = 3, f = 1/3
        (7.0, [7.0, 7.0], 1.0 / 3.0),
        # base, pH 7.0, pKas (7.0, 7.0, 7.0): Z = 1+1+1+1 = 4, f = 0.25
        (7.0, [7.0, 7.0, 7.0], 0.25),
    ],
)
def test_degenerate_equal_pkas_count_each_state(ph, pkas, expected):
    got = neutral_fraction_polyprotic(ph, pkas, "base")
    assert math.isclose(got, expected, rel_tol=1e-9)


# NOT SETTLED: the accepted spellings of `ion_type` — are "base"/"acid" the
# only labels, and is the comparison case-insensitive?
# NOT SETTLED: the required order of `pKas` — Z's intermediate products are
# order-dependent ([10.2, 8.4] and [8.4, 10.2] give different f), so must the
# list be descending for a base and ascending for an acid, or is it sorted
# internally?
