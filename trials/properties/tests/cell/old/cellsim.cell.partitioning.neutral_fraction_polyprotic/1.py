"""Tests for cellsim.cell.partitioning.neutral_fraction_polyprotic.

Specification under test (from the function's own docstring):

    Z = 1 + sum_k prod_{i<=k} 10^(pKa_i - pH)        (base)
    Z = 1 + sum_k prod_{i<=k} 10^(pH - pKa_i)        (acid)
    f_neutral = 1 / Z

and it must reduce exactly to the monoprotic `neutral_fraction` for a
single pKa.  Every expected number below is derived from those two lines
only; the arithmetic is written out next to each value.
"""

import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction_polyprotic


# ---------------------------------------------------------------------------
# single ionisable site: must reduce to the monoprotic Henderson-Hasselbalch
# ---------------------------------------------------------------------------


def test_single_pka_base_at_its_pka_is_one_half():
    # Z = 1 + 10^(7.0 - 7.0) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(7.0, [7.0], "base") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_acid_at_its_pka_is_one_half():
    # Z = 1 + 10^(7.0 - 7.0) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(7.0, [7.0], "acid") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_base_two_units_below_pka():
    # base, pH 6.0, pKa 8.0: Z = 1 + 10^(8.0-6.0) = 1 + 100 = 101
    # f = 1/101 = 0.00990099009900990...
    assert neutral_fraction_polyprotic(6.0, [8.0], "base") == pytest.approx(1.0 / 101.0, rel=1e-12)


def test_single_pka_acid_two_units_above_pka():
    # acid, pH 6.0, pKa 4.0: Z = 1 + 10^(6.0-4.0) = 1 + 100 = 101
    # f = 1/101 = 0.00990099009900990...
    assert neutral_fraction_polyprotic(6.0, [4.0], "acid") == pytest.approx(1.0 / 101.0, rel=1e-12)


def test_single_pka_base_well_above_pka_is_almost_all_neutral():
    # base, pH 9.0, pKa 5.0: Z = 1 + 10^(5.0-9.0) = 1 + 1e-4 = 1.0001
    # f = 1/1.0001 = 0.99990000999900...
    assert neutral_fraction_polyprotic(9.0, [5.0], "base") == pytest.approx(
        1.0 / 1.0001, rel=1e-12
    )


def test_single_pka_acid_well_below_pka_is_almost_all_neutral():
    # acid, pH 3.0, pKa 7.0: Z = 1 + 10^(3.0-7.0) = 1 + 1e-4 = 1.0001
    # f = 1/1.0001 = 0.99990000999900...
    assert neutral_fraction_polyprotic(3.0, [7.0], "acid") == pytest.approx(
        1.0 / 1.0001, rel=1e-12
    )


def test_single_pka_agrees_with_monoprotic_neutral_fraction():
    # "Reduces exactly to `neutral_fraction` for a single pKa."
    try:
        from cellsim.cell.partitioning import neutral_fraction
    except ImportError:  # pragma: no cover - only if the helper is not public
        pytest.skip("monoprotic neutral_fraction not importable from this module")
    for ion_type in ("base", "acid"):
        for pH in (4.7, 6.0, 7.0, 7.4, 9.5):
            for pKa in (4.0, 6.5, 8.4, 10.2):
                assert neutral_fraction_polyprotic(pH, [pKa], ion_type) == pytest.approx(
                    neutral_fraction(pH, pKa, ion_type), rel=1e-12, abs=1e-18
                )


# ---------------------------------------------------------------------------
# two ionisable sites
# ---------------------------------------------------------------------------


def test_diprotic_base_both_pkas_equal_to_ph():
    # base, pH 7.0, pKas (7.0, 7.0):
    #   k=1: 10^(7-7) = 1
    #   k=2: 10^(7-7) * 10^(7-7) = 1
    #   Z = 1 + 1 + 1 = 3  ->  f = 1/3 = 0.333333...
    assert neutral_fraction_polyprotic(7.0, [7.0, 7.0], "base") == pytest.approx(
        1.0 / 3.0, rel=1e-12
    )


def test_diprotic_base_simple_powers_of_ten():
    # base, pH 6.0, pKas (8.0, 7.0):
    #   k=1: 10^(8-6) = 100
    #   k=2: 10^(8-6) * 10^(7-6) = 100 * 10 = 1000
    #   Z = 1 + 100 + 1000 = 1101  ->  f = 1/1101 = 9.0826521344e-4
    assert neutral_fraction_polyprotic(6.0, [8.0, 7.0], "base") == pytest.approx(
        1.0 / 1101.0, rel=1e-12
    )


def test_diprotic_acid_simple_powers_of_ten():
    # acid, pH 7.0, pKas (4.0, 5.0):
    #   k=1: 10^(7-4) = 1000
    #   k=2: 10^(7-4) * 10^(7-5) = 1000 * 100 = 100000
    #   Z = 1 + 1000 + 100000 = 101001  ->  f = 1/101001 = 9.900892070e-6
    assert neutral_fraction_polyprotic(7.0, [4.0, 5.0], "acid") == pytest.approx(
        1.0 / 101001.0, rel=1e-12
    )


def test_base_and_acid_are_mirror_images_about_the_ph():
    # base, pH 7.0, pKas (8.0, 6.0):
    #   k=1: 10^(8-7) = 10 ; k=2: 10^1 * 10^(6-7) = 10 * 0.1 = 1
    #   Z = 1 + 10 + 1 = 12  ->  f = 1/12
    # acid, pH 7.0, pKas (6.0, 8.0):
    #   k=1: 10^(7-6) = 10 ; k=2: 10 * 10^(7-8) = 1
    #   Z = 1 + 10 + 1 = 12  ->  f = 1/12
    f_base = neutral_fraction_polyprotic(7.0, [8.0, 6.0], "base")
    f_acid = neutral_fraction_polyprotic(7.0, [6.0, 8.0], "acid")
    assert f_base == pytest.approx(1.0 / 12.0, rel=1e-12)
    assert f_acid == pytest.approx(1.0 / 12.0, rel=1e-12)
    assert f_base == pytest.approx(f_acid, rel=1e-12)


def test_chloroquine_diprotic_base_at_lysosomal_ph():
    # chloroquine pKas (10.2, 8.4), pH 4.7:
    #   k=1: 10^(10.2-4.7) = 10^5.5  = 3.1622776602e5
    #   k=2: 10^5.5 * 10^(8.4-4.7) = 10^(5.5+3.7) = 10^9.2 = 1.5848931925e9
    #   Z = 1 + 3.1622776602e5 + 1.5848931925e9 = 1.5852094203e9
    #   f = 1/Z = 6.3083402e-10
    expected = 1.0 / (1.0 + 10.0**5.5 + 10.0**9.2)
    got = neutral_fraction_polyprotic(4.7, [10.2, 8.4], "base")
    assert got == pytest.approx(expected, rel=1e-10)
    assert got == pytest.approx(6.3083402e-10, rel=1e-6)


def test_chloroquine_diprotic_base_at_cytosolic_ph():
    # chloroquine pKas (10.2, 8.4), pH 7.4:
    #   k=1: 10^(10.2-7.4) = 10^2.8 = 6.3095734448e2
    #   k=2: 10^2.8 * 10^(8.4-7.4) = 10^3.8 = 6.3095734448e3
    #   Z = 1 + 630.95734448 + 6309.5734448 = 6941.5307893
    #   f = 1/Z = 1.4406093e-4
    expected = 1.0 / (1.0 + 10.0**2.8 + 10.0**3.8)
    got = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert got == pytest.approx(expected, rel=1e-10)
    assert got == pytest.approx(1.4406093e-4, rel=1e-6)


# ---------------------------------------------------------------------------
# three ionisable sites
# ---------------------------------------------------------------------------


def test_triprotic_base_three_successive_terms():
    # base, pH 5.0, pKas (9.0, 7.0, 5.0):
    #   k=1: 10^(9-5) = 1e4
    #   k=2: 1e4 * 10^(7-5) = 1e4 * 1e2 = 1e6
    #   k=3: 1e6 * 10^(5-5) = 1e6 * 1 = 1e6
    #   Z = 1 + 1e4 + 1e6 + 1e6 = 2010001  ->  f = 1/2010001 = 4.97512189e-7
    assert neutral_fraction_polyprotic(5.0, [9.0, 7.0, 5.0], "base") == pytest.approx(
        1.0 / 2010001.0, rel=1e-12
    )


def test_triprotic_acid_three_successive_terms():
    # acid, pH 9.0, pKas (5.0, 7.0, 9.0):
    #   k=1: 10^(9-5) = 1e4
    #   k=2: 1e4 * 10^(9-7) = 1e6
    #   k=3: 1e6 * 10^(9-9) = 1e6
    #   Z = 1 + 1e4 + 1e6 + 1e6 = 2010001  ->  f = 1/2010001 = 4.97512189e-7
    assert neutral_fraction_polyprotic(9.0, [5.0, 7.0, 9.0], "acid") == pytest.approx(
        1.0 / 2010001.0, rel=1e-12
    )


def test_extra_site_strictly_lowers_the_neutral_fraction_for_a_base():
    # Each extra protonation site adds a strictly positive term to Z, so f
    # must fall:  Z1 = 1 + 10^(8-5) = 1001          -> f = 1/1001
    #             Z2 = 1 + 1000 + 1000*10^(6-5)     = 1 + 1000 + 10000 = 11001
    f1 = neutral_fraction_polyprotic(5.0, [8.0], "base")
    f2 = neutral_fraction_polyprotic(5.0, [8.0, 6.0], "base")
    assert f1 == pytest.approx(1.0 / 1001.0, rel=1e-12)
    assert f2 == pytest.approx(1.0 / 11001.0, rel=1e-12)
    assert f2 < f1


# ---------------------------------------------------------------------------
# general properties implied by f = 1/Z with Z >= 1
# ---------------------------------------------------------------------------


def test_result_is_a_bounded_probability():
    # Z = 1 + (non-negative terms) >= 1, so 0 < 1/Z <= 1 always.
    cases = [
        (4.7, [10.2, 8.4], "base"),
        (7.4, [10.2, 8.4], "base"),
        (2.0, [4.0, 5.0, 6.0], "acid"),
        (12.0, [4.0, 5.0, 6.0], "acid"),
        (7.0, [7.0], "base"),
        (0.0, [14.0], "base"),
    ]
    for pH, pKas, ion_type in cases:
        f = neutral_fraction_polyprotic(pH, pKas, ion_type)
        assert 0.0 < f <= 1.0


def test_base_neutral_fraction_increases_monotonically_with_ph():
    # Every term 10^(sum(pKa_i) - k*pH) decreases as pH rises, so Z falls and
    # f = 1/Z rises.
    values = [
        neutral_fraction_polyprotic(pH, [10.2, 8.4], "base")
        for pH in (3.0, 4.7, 6.0, 7.4, 9.0, 11.0, 13.0)
    ]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_acid_neutral_fraction_decreases_monotonically_with_ph():
    # Every term 10^(k*pH - sum(pKa_i)) grows as pH rises, so Z rises and f falls.
    values = [
        neutral_fraction_polyprotic(pH, [4.0, 5.0], "acid")
        for pH in (1.0, 3.0, 4.0, 5.0, 7.0, 9.0, 11.0)
    ]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_very_basic_ph_drives_a_base_to_fully_neutral():
    # base, pH 20.0, pKas (10.2, 8.4): terms are 10^-9.8 and 10^-21.6,
    # Z = 1 + 1.58e-10 + 2.5e-22  ->  f = 0.999999999842...
    assert neutral_fraction_polyprotic(20.0, [10.2, 8.4], "base") == pytest.approx(
        1.0, rel=1e-9
    )


def test_accepts_tuple_list_and_numpy_array_identically():
    # Same pKa set, three containers: Z = 1 + 10^(8-6) + 10^(8-6)*10^(7-6) = 1101
    expected = 1.0 / 1101.0
    as_list = neutral_fraction_polyprotic(6.0, [8.0, 7.0], "base")
    as_tuple = neutral_fraction_polyprotic(6.0, (8.0, 7.0), "base")
    as_array = neutral_fraction_polyprotic(6.0, np.array([8.0, 7.0]), "base")
    assert as_list == pytest.approx(expected, rel=1e-12)
    assert as_tuple == pytest.approx(expected, rel=1e-12)
    assert as_array == pytest.approx(expected, rel=1e-12)


def test_returns_a_real_python_scalar():
    # f = 1/2 for a single pKa at pH == pKa; the return must be a plain number,
    # not an array, so it can be multiplied into scalar partitioning maths.
    f = neutral_fraction_polyprotic(7.0, [7.0], "base")
    assert isinstance(f, (float, np.floating))
    assert np.isscalar(f) or np.ndim(f) == 0
    assert np.isfinite(f)
    assert f == pytest.approx(0.5, rel=1e-12)


def test_does_not_mutate_the_input_pka_array():
    pKas = np.array([10.2, 8.4])
    before = pKas.copy()
    neutral_fraction_polyprotic(4.7, pKas, "base")
    assert np.array_equal(pKas, before)


# NOT SETTLED: the ~2.3e5 chloroquine accumulation figure is quoted without the
# pH pair or the formula behind it (f_neutral(cytosol)/f_neutral(lysosome) at
# pH 7.4/4.7 reproduces it, but nothing states those values or that ratio) —
# which compartment pHs and which ratio definition does the docstring mean?
# NOT SETTLED: whether the caller must supply pKas already ordered by
# successive protonation (descending for a base, ascending for an acid) or the
# function sorts them — Z is order-dependent, so [8.4, 10.2] and [10.2, 8.4]
# give different answers; must the input be pre-sorted?
