"""Tests for OffTargetResult.selectivity_kcalmol()."""

import math

import pytest

from cellsim.dock.off_target import OffTargetResult


class _Entry:
    """Minimal stand-in for a panel entry.

    The entry type is not part of the outline, so every plausible name for the
    binding free energy is exposed and set to the same number; whichever field
    the implementation reads, it sees the same ΔG in kcal/mol.
    """

    def __init__(self, dg, target="target"):
        self.target = target
        self.target_name = target
        self.name = target
        self.delta_g = dg
        self.delta_g_kcalmol = dg
        self.dg = dg
        self.dg_kcalmol = dg
        self.affinity = dg
        self.affinity_kcalmol = dg
        self.binding_energy = dg
        self.score = dg

    def __getitem__(self, key):
        return getattr(self, key)

    def keys(self):
        return [
            "target",
            "delta_g",
            "delta_g_kcalmol",
            "dg",
            "dg_kcalmol",
            "affinity",
            "affinity_kcalmol",
            "binding_energy",
            "score",
        ]

    def as_dict(self):
        return {k: getattr(self, k) for k in self.keys()}


def _result(dgs):
    return OffTargetResult(
        ligand_smiles="CCO",
        entries=[_Entry(dg, "T%d" % i) for i, dg in enumerate(dgs)],
    )


def test_two_entries_gap_magnitude():
    res = _result([-9.5, -7.2])
    # |ΔG(best) − ΔG(second)| = |-9.5 − (-7.2)| = |-2.3| = 2.3
    assert abs(res.selectivity_kcalmol()) == pytest.approx(2.3, abs=1e-9)


def test_independent_of_entry_insertion_order():
    weak_first = _result([-7.2, -9.5])
    strong_first = _result([-9.5, -7.2])
    # same two ΔG values, so same gap either way: |-9.5 − (-7.2)| = 2.3
    assert abs(weak_first.selectivity_kcalmol()) == pytest.approx(2.3, abs=1e-9)
    assert weak_first.selectivity_kcalmol() == pytest.approx(
        strong_first.selectivity_kcalmol(), abs=1e-9
    )


def test_uses_two_strongest_of_three_not_the_weakest():
    res = _result([-11.0, -4.0, -10.25])
    # best = -11.0, second-best = -10.25 (not -4.0)
    # |-11.0 − (-10.25)| = 0.75
    assert abs(res.selectivity_kcalmol()) == pytest.approx(0.75, abs=1e-9)


def test_uses_two_strongest_of_five():
    res = _result([-3.1, -8.9, -6.0, -12.4, -8.95])
    # sorted ascending: -12.4, -8.95, -8.9, -6.0, -3.1
    # |-12.4 − (-8.95)| = 3.45
    assert abs(res.selectivity_kcalmol()) == pytest.approx(3.45, abs=1e-9)


def test_tied_two_strongest_gives_zero():
    res = _result([-8.0, -8.0, -5.0])
    # |-8.0 − (-8.0)| = 0.0  (no selectivity between the top two)
    assert res.selectivity_kcalmol() == pytest.approx(0.0, abs=1e-9)


def test_positive_delta_g_values():
    res = _result([1.5, 4.0, 9.0])
    # best (lowest ΔG) = 1.5, second-best = 4.0; |1.5 − 4.0| = 2.5
    assert abs(res.selectivity_kcalmol()) == pytest.approx(2.5, abs=1e-9)


def test_values_straddling_zero():
    res = _result([-2.25, 0.75, 6.0])
    # best = -2.25, second-best = 0.75; |-2.25 − 0.75| = 3.0
    assert abs(res.selectivity_kcalmol()) == pytest.approx(3.0, abs=1e-9)


def test_agrees_with_sorted_by_affinity():
    res = _result([-5.5, -13.0, -7.75, -2.0])
    order = res.sorted_by_affinity()
    best = order[0].delta_g
    second = order[1].delta_g
    # sorted_by_affinity is ΔG ascending, so these are the two the doc names:
    # best = -13.0, second = -7.75 -> gap 5.25
    assert best == pytest.approx(-13.0, abs=1e-9)
    assert second == pytest.approx(-7.75, abs=1e-9)
    assert abs(res.selectivity_kcalmol()) == pytest.approx(
        abs(best - second), abs=1e-9
    )


def test_result_is_a_real_number():
    value = _result([-9.5, -7.2]).selectivity_kcalmol()
    assert isinstance(value, float)
    assert math.isfinite(value)


def test_single_entry_has_no_second_best():
    # Only one entry: there is no second-best, and the return type is Optional.
    assert _result([-9.5]).selectivity_kcalmol() is None


def test_no_entries_has_no_selectivity():
    assert _result([]).selectivity_kcalmol() is None
    assert OffTargetResult(ligand_smiles="CCO").selectivity_kcalmol() is None


def test_is_a_read_only_query():
    res = _result([-9.5, -7.2, -3.0])
    before = [e.delta_g for e in res.entries]
    first = res.selectivity_kcalmol()
    second = res.selectivity_kcalmol()
    assert [e.delta_g for e in res.entries] == before
    assert len(res.entries) == 3
    assert first == pytest.approx(second, abs=1e-9)


def test_scale_of_gap_tracks_the_two_strongest():
    near = _result([-10.0, -9.9, -1.0])
    far = _result([-10.0, -2.0, -1.0])
    # near: |-10.0 − (-9.9)| = 0.1 ; far: |-10.0 − (-2.0)| = 8.0
    assert abs(near.selectivity_kcalmol()) == pytest.approx(0.1, abs=1e-9)
    assert abs(far.selectivity_kcalmol()) == pytest.approx(8.0, abs=1e-9)
    assert abs(far.selectivity_kcalmol()) > abs(near.selectivity_kcalmol())


# LOOKS WRONG: the docstring gives ΔG(best) − ΔG(second-best) and says a positive
# result means the best target is preferentially bound, but sorted_by_affinity
# states ΔG ascending = strongest binder first, so the best ΔG is the lower
# (more negative) one and that subtraction is always ≤ 0; either the subtraction
# order or the stated sign convention is reversed.

# NOT SETTLED: when several entries belong to the same target (e.g. repeated
# poses or replicas), is "second-best" the second entry overall or the best entry
# of the next distinct target? The author should say whether entries are
# deduplicated per target before the gap is taken.
