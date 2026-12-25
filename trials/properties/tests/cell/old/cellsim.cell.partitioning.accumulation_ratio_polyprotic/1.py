import math

import numpy as np
import pytest

from cellsim.cell.partitioning import accumulation_ratio_polyprotic

# The documentation states only that the function returns the steady-state
# ratio total_in / total_out for a polyprotic drug. No formula is given, so
# the tests below check only properties that follow from that definition
# itself (a ratio of total drug inside to total drug outside, driven by the
# pH difference), not any particular Henderson-Hasselbalch expression.

MONOPROTIC_BASE = [8.0]
MONOPROTIC_ACID = [4.0]
DIPROTIC = [7.0, 9.5]
TRIPROTIC = [3.5, 6.0, 9.0]


def test_returns_float():
    r = accumulation_ratio_polyprotic(MONOPROTIC_BASE, 5.0, 7.4, "base")
    assert isinstance(r, float)
    assert math.isfinite(r)


def test_equal_ph_gives_unity_monoprotic_base():
    # inside and outside are the same environment, so total_in == total_out
    # => total_in / total_out = 1
    r = accumulation_ratio_polyprotic(MONOPROTIC_BASE, 7.4, 7.4, "base")
    assert r == pytest.approx(1.0, rel=1e-12)


def test_equal_ph_gives_unity_monoprotic_acid():
    # same environment on both sides => ratio = 1
    r = accumulation_ratio_polyprotic(MONOPROTIC_ACID, 6.5, 6.5, "acid")
    assert r == pytest.approx(1.0, rel=1e-12)


def test_equal_ph_gives_unity_polyprotic():
    # ratio of identical totals = 1, independent of how many pKas there are
    for pkas in (DIPROTIC, TRIPROTIC):
        for ion_type in ("acid", "base"):
            r = accumulation_ratio_polyprotic(pkas, 7.0, 7.0, ion_type)
            assert r == pytest.approx(1.0, rel=1e-12)


def test_equal_ph_unity_over_ph_sweep():
    # for every pH, in == out => 1
    for pH in np.linspace(3.0, 11.0, 17):
        r = accumulation_ratio_polyprotic(DIPROTIC, float(pH), float(pH), "base")
        assert r == pytest.approx(1.0, rel=1e-12)


def test_ratio_is_strictly_positive():
    # a ratio of two non-negative total concentrations with drug present
    for pH_in in (4.0, 6.0, 7.4, 9.0):
        for pH_out in (4.0, 7.4, 10.0):
            for pkas, ion_type in ((MONOPROTIC_ACID, "acid"),
                                   (MONOPROTIC_BASE, "base"),
                                   (TRIPROTIC, "base")):
                r = accumulation_ratio_polyprotic(pkas, pH_in, pH_out, ion_type)
                assert r > 0.0
                assert math.isfinite(r)


def test_swapping_compartments_gives_reciprocal():
    # total_in/total_out with the two compartments exchanged is
    # total_out/total_in, i.e. the reciprocal of the original ratio
    for pkas, ion_type in ((MONOPROTIC_BASE, "base"),
                           (MONOPROTIC_ACID, "acid"),
                           (DIPROTIC, "base"),
                           (TRIPROTIC, "acid")):
        fwd = accumulation_ratio_polyprotic(pkas, 5.0, 7.4, ion_type)
        rev = accumulation_ratio_polyprotic(pkas, 7.4, 5.0, ion_type)
        assert fwd * rev == pytest.approx(1.0, rel=1e-9)  # fwd == 1/rev


def test_chained_compartments_multiply():
    # (total(a)/total(b)) * (total(b)/total(c)) == total(a)/total(c)
    a, b, c = 5.0, 7.4, 9.0
    for pkas, ion_type in ((DIPROTIC, "base"), (TRIPROTIC, "acid")):
        ab = accumulation_ratio_polyprotic(pkas, a, b, ion_type)
        bc = accumulation_ratio_polyprotic(pkas, b, c, ion_type)
        ac = accumulation_ratio_polyprotic(pkas, a, c, ion_type)
        assert ab * bc == pytest.approx(ac, rel=1e-9)


def test_unionizable_limit_base_gives_unity():
    # a base whose pKa is far below both pHs is essentially never protonated,
    # so almost all drug is neutral on both sides and total_in/total_out -> 1
    r = accumulation_ratio_polyprotic([-2.0], 5.0, 7.4, "base")
    assert r == pytest.approx(1.0, abs=1e-4)


def test_unionizable_limit_acid_gives_unity():
    # an acid whose pKa is far above both pHs stays neutral on both sides,
    # so total_in/total_out -> 1
    r = accumulation_ratio_polyprotic([16.0], 5.0, 7.4, "acid")
    assert r == pytest.approx(1.0, abs=1e-4)


def test_acid_and_base_trap_in_opposite_directions():
    # with the same pH gradient, a weak base concentrates where an ionizable
    # weak acid is depleted and vice versa: the two ratios fall on opposite
    # sides of 1 (both ionizable in the 5.0-7.4 window)
    base_r = accumulation_ratio_polyprotic([6.5], 5.0, 7.4, "base")
    acid_r = accumulation_ratio_polyprotic([6.5], 5.0, 7.4, "acid")
    assert (base_r - 1.0) * (acid_r - 1.0) < 0.0


def test_ratio_is_monotonic_in_internal_ph():
    # the ratio depends on pH_in through the internal ionized fraction only,
    # which is monotonic in pH, so the ratio must be monotonic in pH_in
    for pkas, ion_type in ((MONOPROTIC_BASE, "base"),
                           (MONOPROTIC_ACID, "acid"),
                           (DIPROTIC, "base")):
        vals = [accumulation_ratio_polyprotic(pkas, float(p), 7.4, ion_type)
                for p in np.linspace(3.0, 11.0, 25)]
        diffs = np.diff(vals)
        assert np.all(diffs <= 1e-12) or np.all(diffs >= -1e-12)


def test_ratio_is_deterministic():
    # pure function of its arguments
    args = (TRIPROTIC, 5.2, 7.4, "base")
    first = accumulation_ratio_polyprotic(*args)
    for _ in range(5):
        assert accumulation_ratio_polyprotic(*args) == first


def test_internal_state_not_mutated():
    # the pKa list passed in must come back unchanged
    pkas = list(TRIPROTIC)
    accumulation_ratio_polyprotic(pkas, 5.0, 7.4, "base")
    assert pkas == TRIPROTIC


def test_accepts_numpy_array_of_pkas():
    # a sequence of pKas; array and list of the same values agree
    as_list = accumulation_ratio_polyprotic(list(DIPROTIC), 5.0, 7.4, "base")
    as_array = accumulation_ratio_polyprotic(np.array(DIPROTIC), 5.0, 7.4, "base")
    assert as_array == pytest.approx(as_list, rel=1e-12)


def test_single_pka_list_matches_itself_as_polyprotic_case():
    # a one-element pKa list is the monoprotic special case and must still be
    # a consistent ratio: equal pH -> 1, swapped pH -> reciprocal
    assert accumulation_ratio_polyprotic([7.0], 6.0, 6.0, "base") == pytest.approx(1.0, rel=1e-12)
    f = accumulation_ratio_polyprotic([7.0], 6.0, 8.0, "base")
    b = accumulation_ratio_polyprotic([7.0], 8.0, 6.0, "base")
    assert f * b == pytest.approx(1.0, rel=1e-9)


# NOT SETTLED: the accepted values of ion_type are never listed ("acid"/"base" vs
# "weak_acid"/"weak_base" vs "neutral"/"zwitterion"), so a caller cannot tell what
# string selects which ionization behaviour — which exact strings does it accept?
# NOT SETTLED: the pKas argument has no stated convention — are they macroscopic
# acid dissociation constants in a required order (ascending, or in deprotonation
# order), and for a polyprotic base are they the pKas of the conjugate acid?
