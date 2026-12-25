"""Tests for cellsim.cell.partitioning.accumulation_ratio_polyprotic.

The docstring names a quantity ("steady-state total_in/total_out for a
polyprotic drug") without giving the formula used to compute it: no
speciation expression, no statement of which pKa convention is used, and
no statement of what is assumed to equilibrate across the membrane.  The
tests below therefore do not check the value against any particular
ion-trapping equation; they check only the properties that every sensible
formula for a steady-state inside/outside concentration ratio must share.
"""

import math

import numpy as np
import pytest

from cellsim.cell.partitioning import accumulation_ratio_polyprotic


# ---------------------------------------------------------------------------
# ion_type is documented only by name, so the accepted spelling is discovered
# at import time rather than guessed.  Nothing below depends on which spelling
# is accepted, only on which of the two chemistries it selects.
# ---------------------------------------------------------------------------

_ACID_CANDIDATES = ("acid", "acidic", "weak_acid", "weak acid", "ACID", "a", "A")
_BASE_CANDIDATES = ("base", "basic", "weak_base", "weak base", "BASE", "b", "B")


def _first_accepted(candidates):
    for label in candidates:
        try:
            value = accumulation_ratio_polyprotic([7.0], 7.0, 7.4, label)
        except Exception:
            continue
        if value is None:
            continue
        try:
            if np.isfinite(float(value)):
                return label
        except (TypeError, ValueError):
            continue
    return None


_ACID = _first_accepted(_ACID_CANDIDATES)
_BASE = _first_accepted(_BASE_CANDIDATES)


def acid():
    if _ACID is None:
        pytest.skip("no accepted ion_type label for an acid was found")
    return _ACID


def base():
    if _BASE is None:
        pytest.skip("no accepted ion_type label for a base was found")
    return _BASE


def R(pKas, pH_in, pH_out, ion_type):
    return float(accumulation_ratio_polyprotic(pKas, pH_in, pH_out, ion_type))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_returns_finite_real_scalar():
    # A concentration ratio is a single real number for ordinary inputs.
    for ion_type, pKas in ((acid(), [4.5]), (base(), [8.5]), (acid(), [3.0, 6.0]),
                           (base(), [6.0, 9.0]), (acid(), [2.0, 5.0, 9.0])):
        value = accumulation_ratio_polyprotic(pKas, 6.8, 7.4, ion_type)
        as_float = float(value)
        assert math.isfinite(as_float)
        assert not isinstance(value, (list, tuple, np.ndarray)) or np.ndim(value) == 0


def test_ratio_is_strictly_positive():
    # total_in and total_out are both amounts of drug; their ratio cannot be
    # zero or negative under any formula, sign convention or unit choice.
    for ion_type, pKas in ((acid(), [4.5]), (base(), [8.5]), (acid(), [3.0, 6.0]),
                           (base(), [6.0, 9.0]), (acid(), [2.0, 5.0, 9.0]),
                           (base(), [4.0, 7.0, 10.0])):
        for pH_in in (5.0, 6.0, 7.0, 7.4, 8.0):
            for pH_out in (6.5, 7.4, 8.0):
                assert R(pKas, pH_in, pH_out, ion_type) > 0.0


def test_equal_pH_gives_unity():
    # If the two compartments have the same pH they have the same speciation,
    # so at steady state total_in equals total_out: the ratio is 1 whatever
    # the speciation formula, and whatever the pKa convention.
    for ion_type, pKas in ((acid(), [4.5]), (base(), [8.5]), (acid(), [3.0, 6.0]),
                           (base(), [6.0, 9.0]), (acid(), [2.0, 5.0, 9.0])):
        for pH in (5.5, 7.0, 7.4, 8.2):
            assert R(pKas, pH, pH, ion_type) == pytest.approx(1.0, rel=1e-9, abs=1e-9)


def test_base_accumulates_in_the_more_acidic_compartment():
    # A base is protonated (charged, membrane-impermeant) at low pH, so a
    # compartment that is more acidic than its surroundings must hold at
    # least as much total base: ratio >= 1 when pH_in < pH_out.  This is the
    # direction of ion trapping itself, not a property of one formula for it.
    for pKas in ([8.5], [6.0, 9.0], [4.0, 7.0, 10.0]):
        assert R(pKas, 5.0, 7.4, base()) > 1.0
        assert R(pKas, 6.5, 7.4, base()) > 1.0
        assert R(pKas, 8.0, 7.4, base()) < 1.0  # inside more basic -> depleted


def test_acid_accumulates_in_the_more_basic_compartment():
    # Mirror image of the previous test: an acid is deprotonated (charged) at
    # high pH, so it is trapped in the more basic compartment.
    for pKas in ([4.5], [3.0, 6.0], [2.0, 5.0, 9.0]):
        assert R(pKas, 8.0, 7.4, acid()) > 1.0
        assert R(pKas, 5.0, 7.4, acid()) < 1.0
        assert R(pKas, 6.5, 7.4, acid()) < 1.0


def test_base_ratio_decreases_as_inside_pH_rises():
    # Raising pH_in de-protonates the base inside, so less of it is trapped
    # there: the ratio must fall.  Required of any trapping model regardless
    # of how the polyprotic speciation is summed.
    for pKas in ([8.5], [6.0, 9.0], [4.0, 7.0, 10.0]):
        values = [R(pKas, pH_in, 7.4, base()) for pH_in in (4.5, 5.5, 6.5, 7.5, 8.5)]
        assert all(a > b for a, b in zip(values, values[1:])), values


def test_acid_ratio_increases_as_inside_pH_rises():
    # Raising pH_in ionizes the acid inside, trapping more of it: ratio rises.
    for pKas in ([4.5], [3.0, 6.0], [2.0, 5.0, 9.0]):
        values = [R(pKas, pH_in, 7.4, acid()) for pH_in in (4.5, 5.5, 6.5, 7.5, 8.5)]
        assert all(a < b for a, b in zip(values, values[1:])), values


def test_outside_pH_moves_the_ratio_the_other_way():
    # pH_out plays the same role for the outside compartment that pH_in plays
    # for the inside, and it sits in the denominator of total_in/total_out, so
    # each dependence must be opposite in direction to the pH_in dependence.
    base_vals = [R([8.5], 6.5, pH_out, base()) for pH_out in (6.0, 7.0, 8.0, 9.0)]
    assert all(a < b for a, b in zip(base_vals, base_vals[1:])), base_vals

    acid_vals = [R([4.5], 7.5, pH_out, acid()) for pH_out in (6.0, 7.0, 8.0, 9.0)]
    assert all(a > b for a, b in zip(acid_vals, acid_vals[1:])), acid_vals


def test_swapping_the_two_pH_values_inverts_the_ratio():
    # total_in/total_out is the same speciation function evaluated at pH_in
    # divided by that function at pH_out, so exchanging the compartments can
    # only give the reciprocal.  Holds for every speciation formula.
    for ion_type, pKas in ((acid(), [4.5]), (base(), [8.5]), (acid(), [3.0, 6.0]),
                           (base(), [6.0, 9.0]), (base(), [4.0, 7.0, 10.0])):
        for pH_a, pH_b in ((5.0, 7.4), (6.8, 8.1), (7.4, 9.0)):
            forward = R(pKas, pH_a, pH_b, ion_type)
            backward = R(pKas, pH_b, pH_a, ion_type)
            assert forward * backward == pytest.approx(1.0, rel=1e-8)


def test_non_ionizing_pKa_gives_ratio_near_one():
    # A base whose pKa lies far below both pH values is essentially never
    # protonated, and an acid whose pKa lies far above both is essentially
    # never deprotonated.  With no charged species there is nothing to trap,
    # so the ratio must sit at 1 for any formula.
    assert R([0.0], 7.0, 7.4, base()) == pytest.approx(1.0, abs=1e-4)
    assert R([14.0], 7.0, 7.4, acid()) == pytest.approx(1.0, abs=1e-4)
    assert R([-1.0, 0.0], 6.5, 7.4, base()) == pytest.approx(1.0, abs=1e-4)
    assert R([14.0, 15.0], 6.5, 7.4, acid()) == pytest.approx(1.0, abs=1e-4)


def test_distinct_inputs_give_distinct_results():
    # The result must actually depend on the pH gradient, on the pKas and on
    # ion_type; a constant or pKa-blind return value would be wrong.
    assert R([8.5], 5.0, 7.4, base()) != R([8.5], 6.5, 7.4, base())
    assert R([0.0], 6.0, 7.4, base()) != R([9.0], 6.0, 7.4, base())
    assert R([4.5], 8.0, 7.0, acid()) != R([4.5], 6.0, 7.0, acid())
    assert R([7.0], 6.0, 7.4, acid()) != R([7.0], 6.0, 7.4, base())


def test_ratio_crosses_one_only_with_the_pH_gradient():
    # Sign of the effect is fixed by meaning: for a given ion_type the ratio
    # is above 1 on one side of pH_in == pH_out and below 1 on the other,
    # and never on the wrong side.  Independent of the formula's details.
    for pKas in ([8.5], [6.0, 9.0]):
        for pH_in in (4.0, 5.0, 6.0, 7.0):
            assert R(pKas, pH_in, 7.4, base()) > 1.0
        for pH_in in (7.8, 8.5, 9.5):
            assert R(pKas, pH_in, 7.4, base()) < 1.0
    for pKas in ([4.5], [3.0, 6.0]):
        for pH_in in (4.0, 5.0, 6.0, 7.0):
            assert R(pKas, pH_in, 7.4, acid()) < 1.0
        for pH_in in (7.8, 8.5, 9.5):
            assert R(pKas, pH_in, 7.4, acid()) > 1.0


def test_result_does_not_depend_on_pKa_container_type():
    # pKas is documented only as a sequence of pKa values, so a list, a tuple
    # and a numpy array of the same numbers describe the same molecule.
    expected = R([6.0, 9.0], 6.2, 7.4, base())
    assert R((6.0, 9.0), 6.2, 7.4, base()) == pytest.approx(expected, rel=1e-12)
    assert R(np.array([6.0, 9.0]), 6.2, 7.4, base()) == pytest.approx(expected, rel=1e-12)


def test_integer_pH_arguments_behave_like_their_float_equals():
    # pH_in and pH_out are annotated float; passing 7 instead of 7.0 must not
    # change a numerical ratio.
    assert R([8.5], 6, 7, base()) == pytest.approx(R([8.5], 6.0, 7.0, base()), rel=1e-12)
    assert R([4.5], 6, 7, acid()) == pytest.approx(R([4.5], 6.0, 7.0, acid()), rel=1e-12)


def test_repeated_calls_are_deterministic():
    # Steady state is a deterministic function of its arguments.
    first = R([4.0, 7.0, 10.0], 5.3, 7.4, base())
    for _ in range(5):
        assert R([4.0, 7.0, 10.0], 5.3, 7.4, base()) == pytest.approx(first, rel=1e-12)


# NOT SETTLED: ion_type is named but its accepted values are never listed, and
# nothing says how a neutral or zwitterionic drug is to be described — which
# strings does the author intend, and what does each select?
# NOT SETTLED: the pKa convention for pKas is unstated — whether the values are
# stepwise macroscopic constants in a required order, and whether a base's pKa
# refers to its conjugate acid; the author should state both.
