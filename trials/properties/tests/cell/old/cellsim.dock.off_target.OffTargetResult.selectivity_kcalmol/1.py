import math
import pytest
from types import SimpleNamespace

from cellsim.dock.off_target import OffTargetResult

# The entry type is not part of the shown interface, so entries are built as
# duck-typed objects carrying the same ΔG under every plausible attribute name.
_DG_ALIASES = (
    "delta_g",
    "delta_g_kcalmol",
    "dg",
    "dg_kcalmol",
    "affinity",
    "affinity_kcalmol",
    "score",
    "binding_energy",
    "energy",
)


def _entry(dg, target="target"):
    kwargs = {name: dg for name in _DG_ALIASES}
    kwargs["target"] = target
    kwargs["name"] = target
    kwargs["target_name"] = target
    return SimpleNamespace(**kwargs)


def _result(dgs):
    return OffTargetResult(
        ligand_smiles="CCO",
        entries=[_entry(dg, "t%d" % i) for i, dg in enumerate(dgs)],
    )


def test_two_entries_magnitude_is_gap_between_best_and_second_best():
    res = _result([-9.5, -8.3])
    # best = -9.5, second-best = -8.3; |(-9.5) - (-8.3)| = 1.2
    assert abs(res.selectivity_kcalmol()) == pytest.approx(1.2, abs=1e-9)


def test_magnitude_does_not_depend_on_input_order():
    forward = _result([-9.5, -8.3]).selectivity_kcalmol()
    reverse = _result([-8.3, -9.5]).selectivity_kcalmol()
    # same two ΔG values, so the same gap of 1.2 either way
    assert abs(forward) == pytest.approx(1.2, abs=1e-9)
    assert abs(reverse) == pytest.approx(1.2, abs=1e-9)
    assert forward == pytest.approx(reverse, abs=1e-9)


def test_only_two_strongest_entries_are_used():
    res = _result([-11.0, -4.0, -10.25, -1.5, 3.0])
    # strongest = -11.0, next strongest = -10.25; |(-11.0) - (-10.25)| = 0.75
    assert abs(res.selectivity_kcalmol()) == pytest.approx(0.75, abs=1e-9)


def test_weaker_entries_do_not_change_the_value():
    two = _result([-9.0, -7.5]).selectivity_kcalmol()
    many = _result([-9.0, -7.5, -2.0, 0.5, 6.25]).selectivity_kcalmol()
    # appended entries are all weaker than -7.5, so the top-two gap is still 1.5
    assert abs(two) == pytest.approx(1.5, abs=1e-9)
    assert many == pytest.approx(two, abs=1e-9)


def test_unsorted_mixed_values_pick_the_two_lowest():
    res = _result([0.0, -3.25, 12.5, -6.75, -1.0])
    # two lowest ΔG are -6.75 and -3.25; |(-6.75) - (-3.25)| = 3.5
    assert abs(res.selectivity_kcalmol()) == pytest.approx(3.5, abs=1e-9)


def test_all_positive_delta_g_values():
    res = _result([2.5, 4.0, 9.0])
    # two lowest are 2.5 and 4.0; |2.5 - 4.0| = 1.5
    assert abs(res.selectivity_kcalmol()) == pytest.approx(1.5, abs=1e-9)


def test_tied_best_and_second_best_gives_zero():
    res = _result([-8.4, -8.4, -2.0])
    # best and second-best are both -8.4; |(-8.4) - (-8.4)| = 0.0
    assert res.selectivity_kcalmol() == pytest.approx(0.0, abs=1e-9)


def test_single_entry_has_no_second_best():
    res = _result([-9.5])
    # no second-best exists, so no difference is defined -> Optional -> None
    assert res.selectivity_kcalmol() is None


def test_no_entries_has_no_second_best():
    res = OffTargetResult(ligand_smiles="CCO")
    # default entries == [] -> no best and no second-best -> None
    assert res.selectivity_kcalmol() is None


def test_returns_a_finite_real_number():
    value = _result([-10.0, -7.0]).selectivity_kcalmol()
    # |(-10.0) - (-7.0)| = 3.0, a finite real scalar
    assert isinstance(value, float) or isinstance(value, int)
    assert math.isfinite(float(value))
    assert abs(float(value)) == pytest.approx(3.0, abs=1e-9)


def test_repeated_calls_are_stable_and_do_not_mutate_entries():
    res = _result([-5.5, -9.25, -1.0])
    before = list(res.entries)
    first = res.selectivity_kcalmol()
    second = res.selectivity_kcalmol()
    # two lowest are -9.25 and -5.5; |(-9.25) - (-5.5)| = 3.75
    assert abs(first) == pytest.approx(3.75, abs=1e-9)
    assert second == pytest.approx(first, abs=1e-9)
    assert res.entries == before


def test_small_gap_is_preserved_not_rounded_away():
    res = _result([-8.001, -8.0])
    # |(-8.001) - (-8.0)| = 0.001
    assert abs(res.selectivity_kcalmol()) == pytest.approx(0.001, abs=1e-9)


def test_large_gap_between_two_entries():
    res = _result([-15.75, 4.25])
    # |(-15.75) - 4.25| = 20.0
    assert abs(res.selectivity_kcalmol()) == pytest.approx(20.0, abs=1e-9)

# LOOKS WRONG: selectivity is defined as ΔG(best) − ΔG(second-best) while sorted_by_affinity states ΔG ascending means strongest binder first, so a genuinely selective best binder gives a negative number, contradicting "Positive = the best target is preferentially bound"; one of the two statements must be reversed (either second-best − best, or descending ΔG).

# NOT SETTLED: the sign convention of the returned value — should selectivity_kcalmol return the signed difference as literally written, or the positive magnitude of the top-two ΔG gap that the "Positive = preferentially bound" sentence implies?
