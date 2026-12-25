"""Tests for cellsim.cell.partitioning.accumulation_ratio_polyprotic.

The documentation states only that the function returns the steady-state
total_in/total_out for a polyprotic drug.  No formula, no pKa-ordering
convention and no list of accepted ion_type strings is given, so these tests
check only the properties that follow from the quantity being a ratio
f(pH_in)/f(pH_out) of compartment totals, plus the direction of ion trapping
implied by calling a drug an acid or a base.
"""

import math

import numpy as np
import pytest

from cellsim.cell.partitioning import accumulation_ratio_polyprotic

ION_TYPES = ("acid", "base")


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", [[4.0], [4.0, 8.0], [3.1, 6.4, 10.3]])
@pytest.mark.parametrize("pH", [5.0, 7.4, 9.0])
def test_identical_ph_gives_unity(pKas, pH, ion_type):
    # total_in and total_out are evaluated at the same pH, so the two totals are
    # the same number and total_in/total_out = x/x = 1
    assert accumulation_ratio_polyprotic(pKas, pH, pH, ion_type) == pytest.approx(
        1.0, rel=1e-12
    )


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize(
    "pH_in, pH_out", [(5.0, 7.4), (7.4, 5.0), (7.0, 7.0), (6.8, 8.2), (8.2, 6.8)]
)
def test_result_is_a_positive_finite_float(pH_in, pH_out, ion_type):
    r = accumulation_ratio_polyprotic([4.5, 9.0], pH_in, pH_out, ion_type)
    assert isinstance(r, float)
    assert math.isfinite(r)
    # a ratio of two strictly positive totals is strictly positive
    assert r > 0.0


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", [[4.0], [4.0, 8.0], [3.1, 6.4, 10.3]])
def test_swapping_compartments_gives_reciprocal(pKas, ion_type):
    forward = accumulation_ratio_polyprotic(pKas, 5.0, 7.4, ion_type)
    reverse = accumulation_ratio_polyprotic(pKas, 7.4, 5.0, ion_type)
    # total_in/total_out with the compartments exchanged is total_out/total_in,
    # so forward * reverse = (a/b) * (b/a) = 1
    assert forward * reverse == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", [[4.0], [4.0, 8.0], [3.1, 6.4, 10.3]])
def test_chaining_through_an_intermediate_ph(pKas, ion_type):
    a_to_c = accumulation_ratio_polyprotic(pKas, 5.0, 8.0, ion_type)
    a_to_b = accumulation_ratio_polyprotic(pKas, 5.0, 6.5, ion_type)
    b_to_c = accumulation_ratio_polyprotic(pKas, 6.5, 8.0, ion_type)
    # f(5)/f(8) = [f(5)/f(6.5)] * [f(6.5)/f(8)]: the intermediate total cancels
    assert a_to_c == pytest.approx(a_to_b * b_to_c, rel=1e-9)


@pytest.mark.parametrize("pKas", [[8.0], [8.0, 9.5], [7.5, 9.0, 10.5]])
def test_base_accumulates_in_the_more_acidic_compartment(pKas):
    # A base is protonated (and trapped) where protons are plentiful, so the
    # acidic side holds the larger total: ratio > 1 when pH_in < pH_out and
    # ratio < 1 when pH_in > pH_out
    assert accumulation_ratio_polyprotic(pKas, 5.0, 7.4, "base") > 1.0
    assert accumulation_ratio_polyprotic(pKas, 7.4, 5.0, "base") < 1.0


@pytest.mark.parametrize("pKas", [[4.0], [3.0, 4.5], [2.5, 4.0, 5.5]])
def test_acid_accumulates_in_the_more_basic_compartment(pKas):
    # An acid is deprotonated (and trapped) on the basic side, so the larger
    # total is there: ratio > 1 when pH_in > pH_out
    assert accumulation_ratio_polyprotic(pKas, 7.4, 5.0, "acid") > 1.0
    assert accumulation_ratio_polyprotic(pKas, 5.0, 7.4, "acid") < 1.0


def test_base_ratio_decreases_as_internal_ph_rises():
    pKas = [8.0, 9.5]
    ratios = [
        accumulation_ratio_polyprotic(pKas, pH_in, 7.4, "base")
        for pH_in in (4.0, 5.0, 6.0, 7.0, 7.4, 8.0, 9.0)
    ]
    # raising pH_in releases trapped base, so the inside total falls relative to
    # the fixed outside total: the sequence must be strictly decreasing and must
    # cross 1 exactly at pH_in == pH_out == 7.4
    assert all(a > b for a, b in zip(ratios, ratios[1:]))
    assert ratios[4] == pytest.approx(1.0, rel=1e-12)


def test_acid_ratio_increases_as_internal_ph_rises():
    pKas = [3.0, 4.5]
    ratios = [
        accumulation_ratio_polyprotic(pKas, pH_in, 7.4, "acid")
        for pH_in in (4.0, 5.0, 6.0, 7.0, 7.4, 8.0, 9.0)
    ]
    # raising pH_in ionizes (and traps) more acid inside, so the ratio rises
    # monotonically and equals 1 at pH_in == pH_out == 7.4
    assert all(a < b for a, b in zip(ratios, ratios[1:]))
    assert ratios[4] == pytest.approx(1.0, rel=1e-12)


def test_base_with_pkas_far_below_both_phs_is_unpartitioned():
    # with pKas 20 orders of magnitude below the pHs the base is essentially
    # wholly neutral in both compartments; a neutral species distributes evenly,
    # so total_in/total_out = 1 to within ~1e-20
    r = accumulation_ratio_polyprotic([-13.0, -15.0], 6.0, 8.0, "base")
    assert r == pytest.approx(1.0, abs=1e-9)


def test_acid_with_pkas_far_above_both_phs_is_unpartitioned():
    # likewise an acid whose pKas sit far above both pHs stays neutral on both
    # sides, giving total_in/total_out = 1
    r = accumulation_ratio_polyprotic([21.0, 23.0], 6.0, 8.0, "acid")
    assert r == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_an_irrelevant_extra_pka_barely_changes_the_ratio(ion_type):
    # the extra group is 14 pH units on the un-ionized side of both compartments
    # (pKa -7 for the base, pKa 21 for the acid), so it contributes a negligible
    # population and the ratio is unchanged to ~1e-14
    extra = -7.0 if ion_type == "base" else 21.0
    base_case = accumulation_ratio_polyprotic([7.0], 5.5, 7.4, ion_type)
    with_extra = accumulation_ratio_polyprotic([7.0, extra], 5.5, 7.4, ion_type)
    assert with_extra == pytest.approx(base_case, rel=1e-6)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_list_tuple_and_array_pkas_agree(ion_type):
    pKas = [4.0, 8.0]
    from_list = accumulation_ratio_polyprotic(pKas, 5.0, 7.4, ion_type)
    from_tuple = accumulation_ratio_polyprotic(tuple(pKas), 5.0, 7.4, ion_type)
    from_array = accumulation_ratio_polyprotic(np.array(pKas), 5.0, 7.4, ion_type)
    # the same pKa values in a different container describe the same drug
    assert from_tuple == pytest.approx(from_list, rel=1e-12)
    assert from_array == pytest.approx(from_list, rel=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_repeated_calls_are_deterministic(ion_type):
    args = ([3.1, 6.4, 10.3], 5.0, 7.4, ion_type)
    first = accumulation_ratio_polyprotic(*args)
    # a steady-state ratio is a pure function of its arguments
    assert accumulation_ratio_polyprotic(*args) == first
    assert accumulation_ratio_polyprotic(*args) == first


# NOT SETTLED: no formula is given for total_in/total_out, so the meaning of the
# pKas list is undetermined — are they stepwise macro-constants to be applied in
# the order supplied (pKa1 the first proton lost/gained), sorted internally, or
# independent site constants? The author should state the formula and the
# ordering convention.
# NOT SETTLED: the accepted ion_type strings and their semantics are unstated —
# which literals are valid ("acid"/"base", "A"/"B", "zwitterion"?), and for a
# polyprotic drug does one ion_type apply to every pKa in the list or can the
# list mix acidic and basic groups?
