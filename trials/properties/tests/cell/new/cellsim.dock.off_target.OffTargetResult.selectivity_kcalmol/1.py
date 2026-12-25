import dataclasses
import inspect
import math

import numpy as np
import pytest

import cellsim.dock.off_target as off_target_mod
from cellsim.dock.off_target import OffTargetResult

# ---------------------------------------------------------------------------
# Entry construction helpers.
#
# The outline shows that `entries` is a plain list whose elements carry a ΔG
# value, but it does not name the element type or its ΔG attribute.  We try to
# use a real entry class from the module if one is present, and otherwise fall
# back to a duck-typed stub exposing every plausible ΔG attribute name.
# ---------------------------------------------------------------------------

_DG_NAMES = (
    "delta_g_kcalmol",
    "delta_g_kcal_mol",
    "delta_g",
    "dg_kcalmol",
    "dg",
    "affinity_kcalmol",
    "affinity_kcal_mol",
    "affinity",
    "binding_energy_kcalmol",
    "energy_kcalmol",
    "score",
)

_NAME_NAMES = (
    "target",
    "target_name",
    "name",
    "receptor",
    "protein",
    "pdb_id",
    "uniprot",
    "label",
)


class _StubEntry:
    """Minimal stand-in for a panel entry: one ΔG under many aliases."""

    def __init__(self, dg, target):
        for attr in _DG_NAMES:
            setattr(self, attr, float(dg))
        for attr in _NAME_NAMES:
            setattr(self, attr, target)


def _find_entry_class():
    for obj in vars(off_target_mod).values():
        if (
            inspect.isclass(obj)
            and dataclasses.is_dataclass(obj)
            and obj is not OffTargetResult
        ):
            names = {f.name for f in dataclasses.fields(obj)}
            if names & set(_DG_NAMES):
                return obj
    return None


def make_entry(dg, target="TGT"):
    cls = _find_entry_class()
    if cls is None:
        return _StubEntry(dg, target)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in _DG_NAMES:
            kwargs[f.name] = float(dg)
        elif f.name in _NAME_NAMES:
            kwargs[f.name] = target
        elif (
            f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ):
            kwargs[f.name] = None
    try:
        return cls(**kwargs)
    except Exception:
        return _StubEntry(dg, target)


def make_result(dgs, smiles="CCO"):
    entries = [make_entry(dg, "T%d" % i) for i, dg in enumerate(dgs)]
    return OffTargetResult(ligand_smiles=smiles, entries=entries)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_magnitude_equals_gap_between_two_strongest():
    # ΔG ascending: best = -9.5, second-best = -8.0; the documented
    # difference ΔG(best) − ΔG(second-best) has magnitude
    # |-9.5 - (-8.0)| = 1.5 kcal/mol.  Magnitude is tested rather than the
    # signed value because the docstring's sign convention is self-
    # contradictory (see LOOKS WRONG below): with ΔG ascending ordering the
    # literal difference can never be positive.
    res = make_result([-9.5, -8.0, -6.0])
    got = res.selectivity_kcalmol()
    assert got is not None
    assert abs(got) == pytest.approx(1.5, abs=1e-9)  # 9.5 - 8.0 = 1.5


def test_equal_two_best_gives_zero():
    # Both of the two strongest entries at -7.25 kcal/mol, so the difference
    # is -7.25 - (-7.25) = 0.0 under either sign convention.
    res = make_result([-7.25, -7.25, -5.0])
    got = res.selectivity_kcalmol()
    assert got is not None
    assert got == pytest.approx(0.0, abs=1e-9)


def test_only_two_entries():
    # Exactly two entries: |-11.0 - (-10.25)| = 0.75 kcal/mol.
    res = make_result([-10.25, -11.0])
    got = res.selectivity_kcalmol()
    assert got is not None
    assert abs(got) == pytest.approx(0.75, abs=1e-9)  # 11.0 - 10.25 = 0.75


def test_independent_of_entry_insertion_order():
    # The quantity is defined through the ΔG ranking, not through list
    # position, so any permutation of the same ΔG multiset must agree.
    dgs = [-9.5, -8.0, -6.0, -11.2, -7.1]
    reference = make_result(dgs).selectivity_kcalmol()
    for perm in ([-6.0, -11.2, -9.5, -7.1, -8.0], sorted(dgs, reverse=True), sorted(dgs)):
        assert make_result(perm).selectivity_kcalmol() == pytest.approx(
            reference, abs=1e-9
        )
    # best = -11.2, second-best = -9.5 -> gap 1.7
    assert abs(reference) == pytest.approx(1.7, abs=1e-9)  # 11.2 - 9.5 = 1.7


def test_finite_for_ordinary_input():
    # Whatever the sign convention, a difference of two finite ΔG values in
    # kcal/mol is a finite float.
    res = make_result([-9.0, -8.3, -7.0])
    got = res.selectivity_kcalmol()
    assert isinstance(got, float)
    assert math.isfinite(got)
    assert np.isfinite(got)


def test_differs_for_clearly_different_panels():
    # A 3.0 kcal/mol gap and a 0.1 kcal/mol gap are clearly different panels;
    # any difference-of-two-ΔG formula must distinguish them.
    tight = make_result([-9.1, -9.0, -8.0]).selectivity_kcalmol()   # gap 0.1
    wide = make_result([-12.0, -9.0, -8.0]).selectivity_kcalmol()   # gap 3.0
    assert tight is not None and wide is not None
    assert tight != pytest.approx(wide, abs=1e-6)


def test_magnitude_grows_as_best_binder_strengthens():
    # Holding the runner-up fixed at -8.0 and making the best binder
    # progressively stronger (more negative ΔG) widens the gap
    # (0.5, 1.0, 2.0, 4.0 kcal/mol), so the magnitude of the difference must
    # increase monotonically under any formula of the documented form.
    seconds = -8.0
    mags = [
        abs(make_result([best, seconds, -6.0]).selectivity_kcalmol())
        for best in (-8.5, -9.0, -10.0, -12.0)
    ]
    assert mags == sorted(mags)
    assert mags[0] < mags[-1]
    assert mags[0] == pytest.approx(0.5, abs=1e-9)   # 8.5 - 8.0
    assert mags[-1] == pytest.approx(4.0, abs=1e-9)  # 12.0 - 8.0


def test_magnitude_shrinks_as_runner_up_strengthens():
    # Holding the best binder at -11.0 and strengthening the second-best
    # (-7.0 -> -10.5) closes the gap (4.0 -> 0.5 kcal/mol): selectivity must
    # fall in magnitude as a competing off-target becomes a better binder.
    mags = [
        abs(make_result([-11.0, second, -5.0]).selectivity_kcalmol())
        for second in (-7.0, -8.0, -9.0, -10.5)
    ]
    assert mags == sorted(mags, reverse=True)
    assert mags[0] == pytest.approx(4.0, abs=1e-9)   # 11.0 - 7.0
    assert mags[-1] == pytest.approx(0.5, abs=1e-9)  # 11.0 - 10.5


def test_weaker_entries_do_not_change_result():
    # The quantity is defined from the best and second-best entries only, so
    # appending strictly weaker off-targets cannot alter it.
    base = make_result([-10.0, -9.0]).selectivity_kcalmol()
    padded = make_result([-10.0, -9.0, -4.0, -3.5, -1.0]).selectivity_kcalmol()
    assert base is not None
    assert padded == pytest.approx(base, abs=1e-9)
    assert abs(base) == pytest.approx(1.0, abs=1e-9)  # 10.0 - 9.0 = 1.0


def test_sign_convention_is_consistent_across_panels():
    # Whichever of the two conventions the implementation uses, it must use
    # the same one for every non-degenerate panel: all results share one sign.
    signs = {
        np.sign(make_result(dgs).selectivity_kcalmol())
        for dgs in (
            [-9.5, -8.0],
            [-12.0, -7.0, -6.0],
            [-6.4, -6.1, -2.0],
            [-15.0, -14.9, -14.0, -3.0],
        )
    }
    assert signs in ({1.0}, {-1.0})


def test_shifting_all_affinities_leaves_result_unchanged():
    # A difference of two ΔG values is invariant under a common additive
    # offset: adding -2.0 kcal/mol to every entry keeps best and second-best
    # in place and keeps the gap at 1.5 kcal/mol.
    base = make_result([-9.5, -8.0, -6.0]).selectivity_kcalmol()
    shifted = make_result([-11.5, -10.0, -8.0]).selectivity_kcalmol()
    assert base is not None
    assert shifted == pytest.approx(base, abs=1e-9)


def test_none_when_there_is_no_second_best():
    # The declared return type is Optional[float]; with fewer than two entries
    # there is no second-best ΔG to subtract, so no number can be formed.
    assert OffTargetResult(ligand_smiles="CCO", entries=[]).selectivity_kcalmol() is None
    assert make_result([-9.0]).selectivity_kcalmol() is None


def test_result_is_not_mutated_by_the_call():
    # Reporting a derived scalar must not consume or reorder the panel.
    res = make_result([-6.0, -9.5, -8.0])
    before = list(res.entries)
    first = res.selectivity_kcalmol()
    second = res.selectivity_kcalmol()
    assert res.entries == before
    assert second == pytest.approx(first, abs=1e-9)


def test_positive_delta_g_entries_are_handled():
    # Non-binders with positive ΔG are ordinary panel output; best = -1.0,
    # second-best = +0.5, gap |-1.0 - 0.5| = 1.5 kcal/mol.
    res = make_result([2.0, 0.5, -1.0])
    got = res.selectivity_kcalmol()
    assert got is not None
    assert abs(got) == pytest.approx(1.5, abs=1e-9)  # 1.0 + 0.5 = 1.5


def test_agrees_with_sorted_by_affinity_ordering():
    # sorted_by_affinity() is documented as ΔG ascending, strongest first, so
    # the magnitude of the selectivity must equal the gap between the first
    # two of that ordering, however each is computed internally.
    dgs = [-7.4, -10.9, -8.2, -3.3]
    res = make_result(dgs)
    ordered = res.sorted_by_affinity()
    assert len(ordered) == len(dgs)
    gap = abs(sorted(dgs)[0] - sorted(dgs)[1])  # |-10.9 - (-8.2)| = 2.7
    assert gap == pytest.approx(2.7, abs=1e-9)
    assert abs(res.selectivity_kcalmol()) == pytest.approx(gap, abs=1e-9)


# LOOKS WRONG: the docstring gives ΔG(best) − ΔG(second-best) and says "Positive = the best target is preferentially bound", but with ΔG ascending ordering (strongest binder = lowest ΔG, per sorted_by_affinity) that difference is always ≤ 0, so a positive value is impossible; preferential binding corresponds to ΔG(second-best) − ΔG(best), or to the absolute gap.

# NOT SETTLED: "best target" is taken as the strongest binder in the whole panel, but an off-target panel normally has a designated on-target; should selectivity be measured from the intended target versus the strongest off-target instead, and what does it mean when an off-target outranks the intended one?
