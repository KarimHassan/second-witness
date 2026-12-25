"""Property tests for cellsim.cell.partitioning.accumulation_ratio_polyprotic.

The docstring names the returned quantity ("steady-state total_in/total_out
for a polyprotic drug") but gives no formula for it, so the tests below check
only what every sensible ion-trapping formula for that ratio has in common:
it is a positive finite number, it equals 1 when the two compartments have the
same pH, it moves in the direction that trapping of a base/acid requires, and
it is the reciprocal of itself when the compartments are swapped.
"""

import numpy as np
import pytest

from cellsim.cell.partitioning import accumulation_ratio_polyprotic

BASE_PKAS = [8.0]
BASE_PKAS_DI = [8.0, 6.0]
ACID_PKAS = [4.5]
ACID_PKAS_DI = [4.5, 6.5]


def test_equal_ph_gives_unity_for_base():
    # The quantity is total_in/total_out, and the total of all protonation
    # states depends on nothing but that compartment's pH and the pKas, so
    # with pH_in == pH_out numerator and denominator are the same number:
    # ratio = f(7.4)/f(7.4) = 1.0 for any formula of this form.
    r = accumulation_ratio_polyprotic(BASE_PKAS, 7.4, 7.4, "base")
    assert r == pytest.approx(1.0, rel=1e-9)  # f(7.4)/f(7.4) = 1


def test_equal_ph_gives_unity_for_acid():
    # Same argument as above, for the acid branch.
    r = accumulation_ratio_polyprotic(ACID_PKAS, 7.4, 7.4, "acid")
    assert r == pytest.approx(1.0, rel=1e-9)  # f(7.4)/f(7.4) = 1


def test_equal_ph_gives_unity_for_polyprotic_base():
    # Independent of how many pKas there are: numerator == denominator.
    r = accumulation_ratio_polyprotic(BASE_PKAS_DI, 6.8, 6.8, "base")
    assert r == pytest.approx(1.0, rel=1e-9)  # f(6.8)/f(6.8) = 1


def test_base_accumulates_in_the_more_acidic_compartment():
    # Ion trapping: a base is protonated (membrane-impermeant) at low pH, so
    # when the inside is the more acidic compartment the total inside must
    # exceed the total outside. Sign is fixed by the meaning of the quantity,
    # not by any particular formula: ratio > 1.
    r = accumulation_ratio_polyprotic(BASE_PKAS, 5.0, 7.4, "base")
    assert np.isfinite(r)
    assert r > 1.0


def test_base_is_depleted_from_the_more_basic_compartment():
    # Mirror of the previous test: inside less acidic than outside means the
    # base is trapped outside, so total_in/total_out must be below 1.
    r = accumulation_ratio_polyprotic(BASE_PKAS, 7.4, 5.0, "base")
    assert np.isfinite(r)
    assert 0.0 < r < 1.0


def test_acid_accumulates_in_the_more_basic_compartment():
    # An acid is deprotonated (impermeant) at high pH, so it is trapped in
    # whichever compartment is more basic; with pH_in above pH_out the ratio
    # must exceed 1 under any sign convention for "acid".
    r = accumulation_ratio_polyprotic(ACID_PKAS, 7.4, 5.0, "acid")
    assert np.isfinite(r)
    assert r > 1.0


def test_acid_is_depleted_from_the_more_acidic_compartment():
    # Mirror of the previous test.
    r = accumulation_ratio_polyprotic(ACID_PKAS, 5.0, 7.4, "acid")
    assert np.isfinite(r)
    assert 0.0 < r < 1.0


def test_base_ratio_grows_as_the_outside_becomes_more_basic():
    # Raising pH_out raises the fraction of base that is neutral and free to
    # leave the outside compartment, so less drug stays outside and the
    # inside/outside ratio must increase. Monotone for any formula in which
    # the base's trapped fraction falls with rising pH.
    ratios = [
        accumulation_ratio_polyprotic(BASE_PKAS, 5.0, ph_out, "base")
        for ph_out in (6.0, 6.5, 7.0, 7.5, 8.0)
    ]
    assert all(np.isfinite(r) for r in ratios)
    assert all(b > a for a, b in zip(ratios, ratios[1:]))


def test_base_ratio_falls_as_the_inside_becomes_more_basic():
    # Same mechanism applied to the numerator: the more basic the inside, the
    # less base is trapped there, so the ratio must decrease.
    ratios = [
        accumulation_ratio_polyprotic(BASE_PKAS, ph_in, 7.4, "base")
        for ph_in in (5.0, 5.5, 6.0, 6.5, 7.0)
    ]
    assert all(np.isfinite(r) for r in ratios)
    assert all(b < a for a, b in zip(ratios, ratios[1:]))


def test_acid_ratio_grows_as_the_inside_becomes_more_basic():
    # An acid is trapped where pH is high, so raising pH_in must raise the
    # amount held inside relative to outside.
    ratios = [
        accumulation_ratio_polyprotic(ACID_PKAS, ph_in, 7.4, "acid")
        for ph_in in (6.0, 6.5, 7.0, 7.5, 8.0)
    ]
    assert all(np.isfinite(r) for r in ratios)
    assert all(b > a for a, b in zip(ratios, ratios[1:]))


def test_acid_ratio_falls_as_the_outside_becomes_more_basic():
    # Mirror of the previous test, acting on the denominator.
    ratios = [
        accumulation_ratio_polyprotic(ACID_PKAS, 7.4, ph_out, "acid")
        for ph_out in (6.0, 6.5, 7.0, 7.5, 8.0)
    ]
    assert all(np.isfinite(r) for r in ratios)
    assert all(b < a for a, b in zip(ratios, ratios[1:]))


def test_ratio_is_strictly_positive_and_finite_over_a_physiological_grid():
    # A ratio of two totals of non-negative species concentrations, each of
    # which contains a neutral (permeant) form, cannot be zero, negative or
    # infinite for finite pH values.
    for ion_type, pkas in (("base", BASE_PKAS_DI), ("acid", ACID_PKAS_DI)):
        for ph_in in (4.5, 5.5, 6.5, 7.4, 8.0):
            for ph_out in (4.5, 5.5, 6.5, 7.4, 8.0):
                r = accumulation_ratio_polyprotic(pkas, ph_in, ph_out, ion_type)
                assert np.isfinite(r)
                assert r > 0.0


def test_swapping_the_two_compartments_inverts_the_ratio():
    # total_in/total_out is f(pH_in)/f(pH_out) for a compartment-independent
    # f, so exchanging the two pH values returns the reciprocal, whatever f is.
    forward = accumulation_ratio_polyprotic(BASE_PKAS_DI, 5.0, 7.4, "base")
    reverse = accumulation_ratio_polyprotic(BASE_PKAS_DI, 7.4, 5.0, "base")
    assert forward * reverse == pytest.approx(1.0, rel=1e-6)  # (a/b)*(b/a) = 1


def test_swapping_the_two_compartments_inverts_the_ratio_for_acid():
    # Same reciprocity argument on the acid branch.
    forward = accumulation_ratio_polyprotic(ACID_PKAS_DI, 7.4, 5.0, "acid")
    reverse = accumulation_ratio_polyprotic(ACID_PKAS_DI, 5.0, 7.4, "acid")
    assert forward * reverse == pytest.approx(1.0, rel=1e-6)  # (a/b)*(b/a) = 1


def test_clearly_different_ph_gradients_give_different_ratios():
    # A 2.4-unit gradient and a 0.4-unit gradient cannot produce the same
    # steady-state distribution for an ionizable drug.
    strong = accumulation_ratio_polyprotic(BASE_PKAS, 5.0, 7.4, "base")
    weak = accumulation_ratio_polyprotic(BASE_PKAS, 7.0, 7.4, "base")
    assert np.isfinite(strong) and np.isfinite(weak)
    assert strong != pytest.approx(weak, rel=1e-6)
    assert strong > weak  # the larger gradient traps more drug inside


def test_different_pkas_give_different_ratios():
    # A base whose pKa sits far above both compartment pH values is ionized
    # everywhere and barely trapped, whereas one with pKa near the pH range is
    # trapped strongly; the two cannot give the same ratio.
    near = accumulation_ratio_polyprotic([7.0], 5.0, 7.4, "base")
    far = accumulation_ratio_polyprotic([13.0], 5.0, 7.4, "base")
    assert np.isfinite(near) and np.isfinite(far)
    assert near != pytest.approx(far, rel=1e-6)


def test_adding_an_ionizable_group_changes_the_ratio():
    # A diprotic base is not distributed like a monoprotic one with the same
    # first pKa across the same gradient.
    mono = accumulation_ratio_polyprotic([8.0], 5.0, 7.4, "base")
    di = accumulation_ratio_polyprotic([8.0, 6.0], 5.0, 7.4, "base")
    assert np.isfinite(mono) and np.isfinite(di)
    assert mono != pytest.approx(di, rel=1e-6)


def test_result_is_a_plain_finite_float():
    # The signature declares a float return.
    r = accumulation_ratio_polyprotic(BASE_PKAS, 5.0, 7.4, "base")
    assert isinstance(r, float) or isinstance(r, np.floating)
    assert np.isfinite(r)


def test_sequence_container_for_pkas_does_not_change_the_result():
    # list, tuple and ndarray carry the same pKa values, so they must give the
    # same ratio.
    as_list = accumulation_ratio_polyprotic([8.0, 6.0], 5.0, 7.4, "base")
    as_tuple = accumulation_ratio_polyprotic((8.0, 6.0), 5.0, 7.4, "base")
    as_array = accumulation_ratio_polyprotic(np.array([8.0, 6.0]), 5.0, 7.4, "base")
    assert as_tuple == pytest.approx(as_list, rel=1e-9)
    assert as_array == pytest.approx(as_list, rel=1e-9)


def test_pka_order_does_not_change_the_result():
    # The set of ionizable groups is the same either way; only the listing
    # order differs, and a total over protonation states is order-independent.
    ascending = accumulation_ratio_polyprotic([6.0, 8.0], 5.0, 7.4, "base")
    descending = accumulation_ratio_polyprotic([8.0, 6.0], 5.0, 7.4, "base")
    assert descending == pytest.approx(ascending, rel=1e-6)


def test_base_and_acid_respond_oppositely_to_the_same_gradient():
    # With the inside more acidic, a base is trapped inside and an acid is
    # trapped outside; the two branches must land on opposite sides of 1.
    base_r = accumulation_ratio_polyprotic([8.0], 5.0, 7.4, "base")
    acid_r = accumulation_ratio_polyprotic([4.5], 5.0, 7.4, "acid")
    assert base_r > 1.0 > acid_r > 0.0


# NOT SETTLED: the accepted spellings of ion_type are not given — is it
# "base"/"acid", "weak_base"/"weak_acid", "B"/"A", or something else, and is a
# neutral/zwitterionic option supported?
# NOT SETTLED: whether pKas must be supplied as macroscopic acid-dissociation
# constants in a required order (ascending, descending, or order of
# deprotonation), since a polyprotic total depends on which group each pKa
# belongs to.
