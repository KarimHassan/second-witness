import math

import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction_polyprotic


# ---------------------------------------------------------------------------
# Exact values from Z = 1 + Σ_k Π_{i≤k} 10^(pKa_i − pH)  (base), f = 1/Z
# ---------------------------------------------------------------------------


def test_single_pka_base_at_its_pka_is_one_half():
    # n=1, pH == pKa: Z = 1 + 10^(7.5-7.5) = 1 + 1 = 2  ->  f = 1/2 = 0.5
    assert neutral_fraction_polyprotic(7.5, [7.5], "base") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_acid_at_its_pka_is_one_half():
    # n=1 acid, exponent flips: Z = 1 + 10^(4.8-4.8) = 2  ->  f = 0.5
    assert neutral_fraction_polyprotic(4.8, [4.8], "acid") == pytest.approx(0.5, rel=1e-12)


def test_single_pka_base_one_unit_above_ph():
    # Z = 1 + 10^(8.0-7.0) = 1 + 10 = 11  ->  f = 1/11 = 0.09090909090909091
    got = neutral_fraction_polyprotic(7.0, [8.0], "base")
    assert got == pytest.approx(0.09090909090909091, rel=1e-10)


def test_single_pka_acid_two_units_below_ph():
    # Z = 1 + 10^(6.0-4.0) = 1 + 100 = 101  ->  f = 1/101 = 0.009900990099009901
    got = neutral_fraction_polyprotic(6.0, [4.0], "acid")
    assert got == pytest.approx(0.009900990099009901, rel=1e-10)


def test_diprotic_base_chloroquine_at_cytosolic_ph():
    # pKas (10.2, 8.4) at pH 7.4:
    #   k=1: 10^(10.2-7.4) = 10^2.8 = 630.9573444801932
    #   k=2: 10^2.8 * 10^(8.4-7.4) = 10^3.8 = 6309.573444801932
    #   Z = 1 + 630.9573444801932 + 6309.573444801932 = 6941.530789282125
    #   f = 1/6941.530789282125 = 1.440604e-4
    got = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    assert got == pytest.approx(1.440604e-4, rel=1e-6)


def test_diprotic_base_chloroquine_at_lysosomal_ph():
    # pKas (10.2, 8.4) at pH 4.5:
    #   k=1: 10^(10.2-4.5) = 10^5.7  = 501187.2336272722
    #   k=2: 10^5.7 * 10^(8.4-4.5) = 10^9.6 = 3981071705.534972
    #   Z = 1 + 501187.2336272722 + 3981071705.534972 = 3981572893.7686
    #   f = 1/3981572893.7686 = 2.511569e-10
    got = neutral_fraction_polyprotic(4.5, [10.2, 8.4], "base")
    assert got == pytest.approx(2.511569e-10, rel=1e-6)


def test_triprotic_base_exact_value():
    # pKas (9, 8, 7) at pH 7:
    #   k=1: 10^(9-7) = 100
    #   k=2: 100 * 10^(8-7) = 1000
    #   k=3: 1000 * 10^(7-7) = 1000
    #   Z = 1 + 100 + 1000 + 1000 = 2101  ->  f = 1/2101 = 4.759638267491671e-4
    got = neutral_fraction_polyprotic(7.0, [9.0, 8.0, 7.0], "base")
    assert got == pytest.approx(4.759638267491671e-4, rel=1e-10)


def test_diprotic_acid_exact_value():
    # acid pKas (4.0, 5.0) at pH 6.0, exponents flip to 10^(pH - pKa_i):
    #   k=1: 10^(6-4) = 100
    #   k=2: 100 * 10^(6-5) = 1000
    #   Z = 1 + 100 + 1000 = 1101  ->  f = 1/1101 = 9.082652134423251e-4
    got = neutral_fraction_polyprotic(6.0, [4.0, 5.0], "acid")
    assert got == pytest.approx(9.082652134423251e-4, rel=1e-10)


def test_reduces_exactly_to_monoprotic_formula_over_a_grid():
    # Docstring: "Reduces exactly to neutral_fraction for a single pKa",
    # i.e. 1/(1 + 10^(pKa - pH)) for a base and 1/(1 + 10^(pH - pKa)) for an acid.
    for pH in (3.0, 5.0, 7.0, 7.4, 9.0, 11.0):
        for pKa in (4.0, 6.5, 8.4, 10.2):
            expected_base = 1.0 / (1.0 + 10.0 ** (pKa - pH))
            expected_acid = 1.0 / (1.0 + 10.0 ** (pH - pKa))
            assert neutral_fraction_polyprotic(pH, [pKa], "base") == pytest.approx(
                expected_base, rel=1e-10
            )
            assert neutral_fraction_polyprotic(pH, [pKa], "acid") == pytest.approx(
                expected_acid, rel=1e-10
            )


def test_full_partition_function_over_many_cases():
    # Direct re-evaluation of Z = 1 + Σ_k Π_{i≤k} 10^(s*(pKa_i - pH)), s = +1 base / -1 acid.
    cases = [
        (7.4, [10.2, 8.4], "base"),
        (5.0, [10.2, 8.4], "base"),
        (7.4, [9.0, 7.0, 5.0], "base"),
        (6.0, [3.5, 4.5, 5.5], "acid"),
        (2.0, [3.5, 4.5], "acid"),
        (8.0, [4.3], "acid"),
    ]
    for pH, pkas, ion in cases:
        sign = 1.0 if ion == "base" else -1.0
        Z = 1.0
        prod = 1.0
        for pka in pkas:
            prod *= 10.0 ** (sign * (pka - pH))
            Z += prod
        assert neutral_fraction_polyprotic(pH, pkas, ion) == pytest.approx(1.0 / Z, rel=1e-10)


def test_accepts_tuple_and_numpy_array_identically_to_list():
    # 10^(9.1-7.4)=10^1.7=50.118723, 10^(1.7+ (7.9-7.4))=10^2.2=158.48932
    # Z = 1 + 50.118723 + 158.48932 = 209.608043 -> f = 1/209.608043 = 4.770801e-3
    expected = 4.770801e-3
    as_list = neutral_fraction_polyprotic(7.4, [9.1, 7.9], "base")
    as_tuple = neutral_fraction_polyprotic(7.4, (9.1, 7.9), "base")
    as_array = neutral_fraction_polyprotic(7.4, np.array([9.1, 7.9]), "base")
    assert as_list == pytest.approx(expected, rel=1e-6)
    assert as_tuple == pytest.approx(expected, rel=1e-10 + 0.0, abs=0.0) or as_tuple == pytest.approx(
        as_list, rel=1e-12
    )
    assert as_array == pytest.approx(as_list, rel=1e-12)


# ---------------------------------------------------------------------------
# Structural properties forced by the definition of a neutral fraction
# ---------------------------------------------------------------------------


def test_result_is_always_a_finite_fraction_between_zero_and_one():
    # f = 1/Z with Z = 1 + (positive terms) >= 1, so 0 < f <= 1 for every input.
    for pH, pkas, ion in [
        (1.0, [10.2, 8.4], "base"),
        (7.4, [10.2, 8.4], "base"),
        (13.0, [10.2, 8.4], "base"),
        (1.0, [3.1, 4.4, 5.9], "acid"),
        (7.4, [3.1, 4.4, 5.9], "acid"),
        (13.0, [3.1, 4.4, 5.9], "acid"),
    ]:
        f = neutral_fraction_polyprotic(pH, pkas, ion)
        assert math.isfinite(f)
        assert 0.0 < f <= 1.0


def test_base_neutral_fraction_increases_with_ph():
    # Each term 10^(pKa_i - pH) shrinks as pH rises, so Z falls and f = 1/Z rises.
    vals = [neutral_fraction_polyprotic(pH, [10.2, 8.4], "base") for pH in [4.0, 5.0, 6.0, 7.4, 9.0, 11.0]]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_acid_neutral_fraction_decreases_with_ph():
    # For an acid the exponents are (pH - pKa_i), so every term grows with pH and f falls.
    vals = [neutral_fraction_polyprotic(pH, [3.5, 5.0], "acid") for pH in [2.0, 3.0, 4.0, 5.0, 7.0, 9.0]]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_adding_a_protonation_site_lowers_the_neutral_fraction():
    # Appending a pKa adds a strictly positive term to Z, so f must strictly decrease:
    # this is the "each site multiplies the number of charged states" claim.
    f1 = neutral_fraction_polyprotic(5.0, [10.2], "base")
    f2 = neutral_fraction_polyprotic(5.0, [10.2, 8.4], "base")
    f3 = neutral_fraction_polyprotic(5.0, [10.2, 8.4, 6.0], "base")
    assert f3 < f2 < f1


def test_distinct_inputs_give_distinct_results():
    a = neutral_fraction_polyprotic(7.4, [10.2, 8.4], "base")
    b = neutral_fraction_polyprotic(4.5, [10.2, 8.4], "base")
    c = neutral_fraction_polyprotic(7.4, [6.0, 4.0], "base")
    assert a != b and a != c and b != c


def test_base_far_above_all_pkas_is_essentially_fully_neutral():
    # pH 14 with pKas (10.2, 8.4): terms 10^-3.8 = 1.5849e-4 and 10^-9.4 = 3.981e-10,
    # Z = 1.000158493...  ->  f = 0.99984153
    f = neutral_fraction_polyprotic(14.0, [10.2, 8.4], "base")
    assert f == pytest.approx(0.99984153, rel=1e-6)
    assert f < 1.0


def test_acid_far_below_all_pkas_is_essentially_fully_neutral():
    # pH 1 with pKas (3.5, 5.0): terms 10^-2.5 = 3.16228e-3 and 10^-6.5 = 3.1623e-7,
    # Z = 1.003162595...  ->  f = 0.996847378
    f = neutral_fraction_polyprotic(1.0, [3.5, 5.0], "acid")
    assert f == pytest.approx(0.996847378, rel=1e-6)
    assert f < 1.0


def test_base_and_acid_are_mirror_images_about_the_ph_axis():
    # Flipping the exponent sign is the same as reflecting pH and the pKas about any point:
    # base(pH, pKas) == acid(-pH, -pKas) term by term, so use pH -> 14-pH, pKa -> 14-pKa.
    base = neutral_fraction_polyprotic(6.0, [10.2, 8.4], "base")
    acid = neutral_fraction_polyprotic(14.0 - 6.0, [14.0 - 10.2, 14.0 - 8.4], "acid")
    assert base == pytest.approx(acid, rel=1e-10)


# LOOKS WRONG: the quoted chloroquine figure of ~2.3e5× — with pKa 10.2/8.4 and the stated Z,
#   the acid/base ratio f(7.4)/f(4.5) for a lysosomal pH of 4.5 is 3.98157e9/6941.53 = 5.74e5,
#   and only a lysosomal pH near 4.7 reproduces 2.3e5; the assumed lysosomal pH is not stated.
# LOOKS WRONG: "f_neutral = 1/Z" is called the neutral fraction of a polyprotic base, but the
#   sum only runs over successive protonations of the neutral form; a base whose sites can also
#   deprotonate (or a zwitterionic drug) needs terms with 10^(pH − pKa) too, so this is the
#   neutral fraction only under the stated one-sided convention.

# NOT SETTLED: which strings `ion_type` accepts ("base"/"acid", "weak base", case sensitivity)
#   is never stated — what is the exact accepted vocabulary?
# NOT SETTLED: pKa₁…pKa_n is not defined as ascending or descending, yet the partial-product sum
#   is order-dependent (e.g. [9,8,7] gives Z=2101 at pH 7 but [7,8,9] gives Z=1012) — must the
#   caller pass macroscopic pKas in a fixed order, or does the function sort them?
