import math

import numpy as np
import pytest

from cellsim.dock.off_target import OffTargetResult


class _Entry:
    """Minimal stand-in for a panel entry.

    The outline does not name the attribute that carries the binding free
    energy, so the same value is exposed under every plausible name.
    """

    def __init__(self, target, dg):
        self.target = target
        self.target_name = target
        self.name = target
        self.affinity_kcalmol = dg
        self.affinity = dg
        self.delta_g = dg
        self.delta_g_kcalmol = dg
        self.dg = dg
        self.dg_kcalmol = dg
        self.score = dg
        self.energy = dg

    def __float__(self):
        return float(self.affinity_kcalmol)

    def __repr__(self):
        return "_Entry(%r, %r)" % (self.target, self.affinity_kcalmol)


def _result(pairs, smiles="CCO"):
    return OffTargetResult(
        ligand_smiles=smiles,
        entries=[_Entry(name, dg) for name, dg in pairs],
    )


def test_selectivity_two_entries_magnitude():
    res = _result([("kinase_A", -9.5), ("kinase_B", -7.2)])
    # strongest = -9.5, next = -7.2; gap magnitude = |-9.5 - -7.2| = 2.3
    assert res.selectivity_kcalmol() is not None
    assert abs(res.selectivity_kcalmol()) == pytest.approx(2.3, abs=1e-9)


def test_selectivity_uses_only_two_strongest_of_many():
    res = _result(
        [
            ("A", -11.0),
            ("B", -10.25),
            ("C", -4.0),
            ("D", -0.5),
        ]
    )
    # two strongest are -11.0 and -10.25; gap magnitude = |-11.0 - -10.25| = 0.75
    # the weaker entries (-4.0, -0.5) must not change it
    assert abs(res.selectivity_kcalmol()) == pytest.approx(0.75, abs=1e-9)


def test_selectivity_independent_of_input_order():
    pairs = [("A", -11.0), ("B", -10.25), ("C", -4.0), ("D", -0.5)]
    forward = _result(pairs).selectivity_kcalmol()
    backward = _result(list(reversed(pairs))).selectivity_kcalmol()
    shuffled = _result([pairs[2], pairs[0], pairs[3], pairs[1]]).selectivity_kcalmol()
    # same multiset of ΔG values -> same two strongest -> same gap
    assert backward == pytest.approx(forward, abs=1e-9)
    assert shuffled == pytest.approx(forward, abs=1e-9)


def test_selectivity_is_zero_for_tied_strongest_pair():
    res = _result([("A", -8.4), ("B", -8.4), ("C", -2.0)])
    # strongest two are both -8.4; gap = -8.4 - -8.4 = 0.0
    assert res.selectivity_kcalmol() == pytest.approx(0.0, abs=1e-9)


def test_selectivity_sign_is_consistent_across_panels():
    """Whatever sign convention the implementation uses, it must not flip
    between two panels that differ only in how large the gap is."""
    small = _result([("A", -9.0), ("B", -8.5), ("C", -3.0)])  # gap magnitude 0.5
    large = _result([("A", -9.0), ("B", -1.0), ("C", -0.2)])  # gap magnitude 8.0
    s_small = small.selectivity_kcalmol()
    s_large = large.selectivity_kcalmol()
    assert math.copysign(1.0, s_large) == math.copysign(1.0, s_small)
    assert abs(s_small) == pytest.approx(0.5, abs=1e-9)
    assert abs(s_large) == pytest.approx(8.0, abs=1e-9)


def test_selectivity_returns_plain_float():
    res = _result([("A", -9.5), ("B", -7.2)])
    value = res.selectivity_kcalmol()
    assert isinstance(value, float)
    assert not isinstance(value, bool)
    assert math.isfinite(value)


def test_selectivity_accepts_numpy_valued_entries():
    arr = np.array([-12.75, -9.25, -1.5], dtype=np.float64)
    res = _result([("A", arr[0]), ("B", arr[1]), ("C", arr[2])])
    # two strongest: -12.75 and -9.25; gap magnitude = |-12.75 - -9.25| = 3.5
    assert abs(float(res.selectivity_kcalmol())) == pytest.approx(3.5, abs=1e-9)


def test_selectivity_all_positive_affinities():
    res = _result([("A", 1.25), ("B", 3.75), ("C", 6.0)])
    # strongest (lowest ΔG) = 1.25, next = 3.75; gap magnitude = |1.25 - 3.75| = 2.5
    assert abs(res.selectivity_kcalmol()) == pytest.approx(2.5, abs=1e-9)


def test_selectivity_mixed_sign_affinities():
    res = _result([("A", -2.5), ("B", 0.0), ("C", 4.0)])
    # strongest = -2.5, next = 0.0; gap magnitude = |-2.5 - 0.0| = 2.5
    assert abs(res.selectivity_kcalmol()) == pytest.approx(2.5, abs=1e-9)


def test_selectivity_none_with_fewer_than_two_entries():
    # no second-best exists, so the difference is undefined -> Optional -> None
    assert OffTargetResult(ligand_smiles="CCO", entries=[]).selectivity_kcalmol() is None
    assert _result([("A", -9.5)]).selectivity_kcalmol() is None


def test_selectivity_does_not_mutate_entry_list():
    pairs = [("C", -4.0), ("A", -11.0), ("B", -10.25)]
    res = _result(pairs)
    before = list(res.entries)
    res.selectivity_kcalmol()
    assert res.entries == before
    assert [e.target for e in res.entries] == ["C", "A", "B"]


def test_selectivity_repeatable_on_same_object():
    res = _result([("A", -9.5), ("B", -7.2), ("C", -1.0)])
    first = res.selectivity_kcalmol()
    second = res.selectivity_kcalmol()
    assert second == pytest.approx(first, abs=1e-12)


def test_selectivity_agrees_with_sorted_by_affinity_ordering():
    res = _result([("C", -4.0), ("A", -11.0), ("B", -10.25), ("D", -0.5)])
    ordered = res.sorted_by_affinity()
    # sorted_by_affinity is ΔG ascending, so the first two are the pair used
    assert len(ordered) == 4
    best, second = float(ordered[0]), float(ordered[1])
    assert best == pytest.approx(-11.0, abs=1e-9)  # strongest binder first
    assert second == pytest.approx(-10.25, abs=1e-9)
    # |gap| from the documented ordering = |-11.0 - -10.25| = 0.75
    assert abs(res.selectivity_kcalmol()) == pytest.approx(
        abs(best - second), abs=1e-9
    )


# LOOKS WRONG: "ΔG(best) − ΔG(second-best)" with "Positive = the best target is preferentially bound" contradicts sorted_by_affinity's "ΔG ascending (strongest binder first)" — if best is the most negative ΔG, that difference is always ≤ 0, so preferential binding would read as negative; the formula should be ΔG(second-best) − ΔG(best).

# NOT SETTLED: which attribute of an entry holds the ΔG used here (e.g. affinity_kcalmol vs delta_g vs score), and whether entries with the same target are collapsed before picking the second-best — the outline types entries only as a bare list.
