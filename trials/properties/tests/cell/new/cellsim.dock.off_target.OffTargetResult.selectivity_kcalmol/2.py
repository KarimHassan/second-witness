import math

import numpy as np
import pytest

from cellsim.dock.off_target import OffTargetResult


class _Entry:
    """Minimal stand-in for a panel entry: exposes the binding free energy under
    every common attribute/key spelling so the method can find it."""

    def __init__(self, target, delta_g):
        self.target = target
        self.target_name = target
        self.name = target
        self.delta_g = float(delta_g)
        self.dg = float(delta_g)
        self.delta_g_kcalmol = float(delta_g)
        self.affinity = float(delta_g)
        self.affinity_kcalmol = float(delta_g)
        self.score = float(delta_g)
        self._d = {
            "target": target,
            "target_name": target,
            "name": target,
            "delta_g": float(delta_g),
            "dg": float(delta_g),
            "delta_g_kcalmol": float(delta_g),
            "affinity": float(delta_g),
            "affinity_kcalmol": float(delta_g),
            "score": float(delta_g),
        }

    def __getitem__(self, key):
        return self._d[key]

    def get(self, key, default=None):
        return self._d.get(key, default)

    def keys(self):
        return self._d.keys()

    def __repr__(self):
        return "_Entry(%r, %r)" % (self.target, self.delta_g)


def _result(*dgs):
    entries = [_Entry("T%d" % i, dg) for i, dg in enumerate(dgs)]
    return OffTargetResult(ligand_smiles="CCO", entries=entries)


def test_two_entries_returns_finite_number():
    sel = _result(-10.5, -8.0).selectivity_kcalmol()
    assert sel is not None
    assert isinstance(sel, float) or isinstance(sel, (int, np.floating))
    assert math.isfinite(float(sel))


def test_magnitude_equals_gap_between_two_best():
    # ΔG(best) = -10.5, ΔG(second-best) = -8.0; gap = |-10.5 - (-8.0)| = 2.5
    # Any sign convention for ΔG(best) − ΔG(second-best) agrees on the magnitude.
    sel = _result(-10.5, -8.0).selectivity_kcalmol()
    assert abs(float(sel)) == pytest.approx(2.5, abs=1e-9)


def test_magnitude_equals_gap_with_positive_delta_g_values():
    # ΔG values 2.0 and 5.0 (both unfavourable): gap = |2.0 - 5.0| = 3.0
    sel = _result(5.0, 2.0).selectivity_kcalmol()
    assert abs(float(sel)) == pytest.approx(3.0, abs=1e-9)


def test_tied_best_and_second_best_gives_zero():
    # ΔG(best) = ΔG(second-best) = -9.0; -9.0 - (-9.0) = 0.0 under either sign convention
    sel = _result(-9.0, -9.0).selectivity_kcalmol()
    assert float(sel) == pytest.approx(0.0, abs=1e-9)


def test_magnitude_grows_as_second_best_weakens():
    # best fixed at -10.0; second-best moved from -9.0 (gap 1.0) to -6.0 (gap 4.0).
    # Whatever the sign convention, a wider ΔG gap must mean more selectivity,
    # so the magnitude of the reported difference must increase.
    near = abs(float(_result(-10.0, -9.0).selectivity_kcalmol()))   # gap = 1.0
    far = abs(float(_result(-10.0, -6.0).selectivity_kcalmol()))    # gap = 4.0
    assert far > near
    assert near == pytest.approx(1.0, abs=1e-9)
    assert far == pytest.approx(4.0, abs=1e-9)


def test_magnitude_grows_as_best_strengthens():
    # second-best fixed at -7.0; best moved from -8.0 (gap 1.0) to -12.0 (gap 5.0).
    # Strengthening the top binder while holding the runner-up fixed can only
    # widen the separation, for any formula built from these two ΔG values.
    weak = abs(float(_result(-8.0, -7.0).selectivity_kcalmol()))    # gap = 1.0
    strong = abs(float(_result(-12.0, -7.0).selectivity_kcalmol())) # gap = 5.0
    assert strong > weak


def test_differs_for_clearly_different_inputs():
    a = float(_result(-11.0, -10.8).selectivity_kcalmol())  # gap = 0.2
    b = float(_result(-11.0, -3.0).selectivity_kcalmol())   # gap = 8.0
    assert a != b
    assert math.isfinite(a) and math.isfinite(b)


def test_only_the_two_strongest_entries_matter():
    # best -10.0, second-best -8.0 -> gap 2.0; extra weaker entries (-4.0, -1.0)
    # are neither best nor second-best and must not change the result.
    two = float(_result(-10.0, -8.0).selectivity_kcalmol())
    many = float(_result(-10.0, -8.0, -4.0, -1.0).selectivity_kcalmol())
    assert many == pytest.approx(two, abs=1e-9)
    assert abs(two) == pytest.approx(2.0, abs=1e-9)


def test_independent_of_input_entry_order():
    # Same multiset of ΔG values in three different orders: best = -10.0,
    # second-best = -8.5, gap = 1.5 regardless of how entries were appended.
    values = [-8.5, -10.0, -2.0, -5.0]
    expected = float(_result(*values).selectivity_kcalmol())
    assert abs(expected) == pytest.approx(1.5, abs=1e-9)
    for order in ([-10.0, -8.5, -5.0, -2.0], [-2.0, -5.0, -8.5, -10.0]):
        assert float(_result(*order).selectivity_kcalmol()) == pytest.approx(expected, abs=1e-9)


def test_identical_to_gap_between_first_two_of_sorted_by_affinity():
    res = _result(-6.0, -13.25, -9.5, -2.0)
    ordered = res.sorted_by_affinity()
    sel = float(res.selectivity_kcalmol())
    # sorted_by_affinity puts the strongest binder first: -13.25 then -9.5;
    # gap = |-13.25 - (-9.5)| = 3.75
    assert len(ordered) == 4
    assert abs(sel) == pytest.approx(3.75, abs=1e-9)


def test_no_second_best_entry_gives_none():
    # With a single entry there is no second-best target, so no difference exists.
    assert _result(-9.0).selectivity_kcalmol() is None


def test_empty_panel_gives_none():
    assert OffTargetResult(ligand_smiles="CCO").selectivity_kcalmol() is None


def test_scale_invariance_of_shift():
    # Adding a constant offset to every ΔG leaves every pairwise difference
    # unchanged: (-10.0 + 3) - (-8.0 + 3) = -10.0 - (-8.0). gap stays 2.0
    base = float(_result(-10.0, -8.0, -5.0).selectivity_kcalmol())
    shifted = float(_result(-7.0, -5.0, -2.0).selectivity_kcalmol())
    assert shifted == pytest.approx(base, abs=1e-9)


def test_magnitude_bounded_by_total_spread():
    # The best/second-best gap can never exceed the full range of ΔG values:
    # range = |-14.0 - (-1.0)| = 13.0, while the reported gap is 4.0
    sel = abs(float(_result(-14.0, -10.0, -5.0, -1.0).selectivity_kcalmol()))
    assert sel == pytest.approx(4.0, abs=1e-9)  # |-14.0 - (-10.0)| = 4.0
    assert sel <= 13.0 + 1e-9


def test_never_reports_a_nan_for_ordinary_panels():
    for dgs in ([-12.0, -11.9], [-3.0, -3.0, -3.0], [0.0, -7.5], [1.5, 4.5, 9.0]):
        sel = _result(*dgs).selectivity_kcalmol()
        assert sel is not None
        assert not math.isnan(float(sel))
        assert math.isfinite(float(sel))

# LOOKS WRONG: the docstring defines the value as ΔG(best) − ΔG(second-best) but also says "Positive = the best target is preferentially bound"; since sorted_by_affinity treats the strongest binder as the lowest (most negative) ΔG, that subtraction is always ≤ 0, so either the subtraction order or the sign gloss is inverted.
# NOT SETTLED: "second-best" is undefined when entries mixes the intended on-target with off-targets — is it the second strongest entry overall, or the strongest entry other than the designated primary target (which may be entries[0] rather than the strongest)?
