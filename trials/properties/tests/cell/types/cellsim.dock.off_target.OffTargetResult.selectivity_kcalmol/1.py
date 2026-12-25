import math

import pytest

from cellsim.dock.off_target import OffTargetResult


class _Entry:
    """Duck-typed stand-in for a panel entry carrying a single ΔG value.

    The attribute name used internally is not given in the documentation, so
    every plausible spelling is set to the same number; whichever one the
    implementation reads, it reads the intended ΔG.
    """

    _FIELDS = (
        "delta_g",
        "delta_g_kcalmol",
        "delta_g_kcal_mol",
        "dg",
        "dg_kcalmol",
        "affinity",
        "affinity_kcalmol",
        "binding_affinity",
        "energy",
        "score",
    )

    def __init__(self, target, delta_g):
        self.target = target
        self.target_name = target
        self.name = target
        for field in self._FIELDS:
            setattr(self, field, float(delta_g))

    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def keys(self):
        return ("target",) + self._FIELDS

    def __repr__(self):
        return "_Entry({!r}, {!r})".format(self.target, self.delta_g)


def _result(*pairs):
    return OffTargetResult(
        ligand_smiles="CCO",
        entries=[_Entry(name, dg) for name, dg in pairs],
    )


def test_selectivity_none_for_empty_panel():
    # No entries at all: there is no best and no second-best, so the
    # Optional[float] return has nothing to report.
    assert _result().selectivity_kcalmol() is None


def test_selectivity_none_for_single_entry():
    # One entry: a best exists but no second-best, so the difference
    # ΔG(best) − ΔG(second-best) is undefined.
    assert _result(("KINASE_A", -9.4)).selectivity_kcalmol() is None


def test_selectivity_is_a_float_for_two_entries():
    value = _result(("KINASE_A", -9.5), ("KINASE_B", -7.0)).selectivity_kcalmol()
    assert isinstance(value, float)


def test_selectivity_magnitude_for_two_entries():
    # ΔG values: -9.5 (best, strongest) and -7.0 (second-best).
    # |ΔG(best) − ΔG(second-best)| = |-9.5 - (-7.0)| = 2.5
    value = _result(("KINASE_A", -9.5), ("KINASE_B", -7.0)).selectivity_kcalmol()
    assert value == pytest.approx(2.5, abs=1e-9)


def test_selectivity_magnitude_for_three_entries_uses_two_strongest():
    # ΔG values: -10.2, -8.1, -6.0. Strongest = -10.2, second = -8.1.
    # |-10.2 - (-8.1)| = 2.1   (the weakest, -6.0, must not enter the result)
    value = _result(
        ("KINASE_A", -10.2), ("KINASE_B", -8.1), ("KINASE_C", -6.0)
    ).selectivity_kcalmol()
    assert value == pytest.approx(2.1, abs=1e-9)


def test_selectivity_ignores_entry_insertion_order():
    # Same three ΔG values as above in a different order; the panel order
    # must not change |ΔG(best) − ΔG(second-best)| = |-10.2 - (-8.1)| = 2.1
    value = _result(
        ("KINASE_C", -6.0), ("KINASE_A", -10.2), ("KINASE_B", -8.1)
    ).selectivity_kcalmol()
    assert value == pytest.approx(2.1, abs=1e-9)


def test_selectivity_is_order_invariant_across_all_permutations():
    import itertools

    pairs = [("A", -11.3), ("B", -9.8), ("C", -7.25), ("D", -4.0)]
    values = [
        _result(*perm).selectivity_kcalmol() for perm in itertools.permutations(pairs)
    ]
    # Every permutation must agree, and all must equal the first.
    assert all(v == pytest.approx(values[0], abs=1e-9) for v in values)
    # Two strongest are -11.3 and -9.8: |-11.3 - (-9.8)| = 1.5
    assert abs(values[0]) == pytest.approx(1.5, abs=1e-9)


def test_selectivity_zero_when_two_strongest_are_tied():
    # ΔG values: -8.0, -8.0, -5.5. Best and second-best are both -8.0.
    # |-8.0 - (-8.0)| = 0.0  -> no selectivity between the top two targets.
    value = _result(
        ("KINASE_A", -8.0), ("KINASE_B", -8.0), ("KINASE_C", -5.5)
    ).selectivity_kcalmol()
    assert value == pytest.approx(0.0, abs=1e-9)
    assert math.copysign(1.0, value) in (1.0, -1.0)  # ±0.0 both acceptable


def test_selectivity_magnitude_with_positive_delta_g_values():
    # Non-binders can have positive ΔG. Values: 0.5, 2.0, 3.75.
    # Strongest = 0.5, second = 2.0 -> |0.5 - 2.0| = 1.5
    value = _result(
        ("KINASE_A", 2.0), ("KINASE_B", 0.5), ("KINASE_C", 3.75)
    ).selectivity_kcalmol()
    assert value == pytest.approx(1.5, abs=1e-9)


def test_selectivity_magnitude_spanning_zero():
    # Values: -1.25 (strongest) and 0.75 (second).
    # |-1.25 - 0.75| = 2.0
    value = _result(("KINASE_A", -1.25), ("KINASE_B", 0.75)).selectivity_kcalmol()
    assert value == pytest.approx(2.0, abs=1e-9)


def test_selectivity_sign_is_consistent_between_panels():
    # Whatever sign convention the implementation uses, it must be the same
    # for every selective panel, otherwise "Positive = preferentially bound"
    # could not be read off the number.
    a = _result(("A", -9.0), ("B", -6.0)).selectivity_kcalmol()  # gap 3.0
    b = _result(("C", -12.5), ("D", -4.5)).selectivity_kcalmol()  # gap 8.0
    assert math.copysign(1.0, a) == math.copysign(1.0, b)
    assert abs(a) == pytest.approx(3.0, abs=1e-9)   # |-9.0 - (-6.0)| = 3.0
    assert abs(b) == pytest.approx(8.0, abs=1e-9)   # |-12.5 - (-4.5)| = 8.0


def test_selectivity_agrees_with_first_two_of_sorted_by_affinity():
    result = _result(("A", -6.0), ("B", -10.2), ("C", -8.1))
    ordered = result.sorted_by_affinity()
    # sorted_by_affinity is documented as ΔG ascending, strongest first.
    assert [e.target for e in ordered] == ["B", "C", "A"]
    best, second = ordered[0].delta_g, ordered[1].delta_g  # -10.2, -8.1
    assert abs(result.selectivity_kcalmol()) == pytest.approx(
        abs(best - second), abs=1e-9
    )  # |-10.2 - (-8.1)| = 2.1


def test_selectivity_does_not_mutate_entries():
    result = _result(("A", -6.0), ("B", -10.2), ("C", -8.1))
    before = [e.target for e in result.entries]
    result.selectivity_kcalmol()
    assert [e.target for e in result.entries] == before


def test_selectivity_is_repeatable():
    result = _result(("A", -10.2), ("B", -8.1), ("C", -6.0))
    first = result.selectivity_kcalmol()
    assert result.selectivity_kcalmol() == pytest.approx(first, abs=1e-9)
    assert result.selectivity_kcalmol() == pytest.approx(first, abs=1e-9)


# LOOKS WRONG: selectivity is defined as ΔG(best) − ΔG(second-best) while sorted_by_affinity defines the best binder as the lowest (most negative) ΔG, so a selective ligand yields a negative number, contradicting "Positive = the best target is preferentially bound"; one of the two statements must flip sign (the difference should be ΔG(second-best) − ΔG(best)).
# LOOKS WRONG: the name selectivity_kcalmol and the phrase "preferentially bound" describe a binding-preference ratio, but a difference of two ΔG values in kcal/mol is a free-energy gap, not a selectivity ratio; the ratio would be exp(ΔΔG/RT) and is unitless.

# NOT SETTLED: whether "best" means the strongest binder anywhere in the panel or a designated on-target entry — the formula implies the former, but "the best target vs the next best off-target" implies the latter, and the two differ whenever an off-target out-binds the intended target.
# NOT SETTLED: which field of an entry holds the ΔG that this method reads, and in what unit it is stored — the docstring says kcal/mol in the method name but never states the entry attribute or that entries are required to be in kcal/mol.
