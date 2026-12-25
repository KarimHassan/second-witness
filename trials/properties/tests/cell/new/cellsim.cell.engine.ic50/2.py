"""Behavioural tests for cellsim.cell.engine.ic50.

Only the function's published contract is used:
  * it returns an IC50 in µM for one (line, drug) pair,
  * the default is the MEDIAN of n_seeds consecutive runs from `seed`,
  * n_seeds=1 is a single run,
  * `exposure_h` is a pulse washed out at that time, read at t_end_h,
    and is +inf when no concentration reaches half kill,
  * the search is a 17-point, 3.2-fold grid spanning eight decades
    around guess_uM, refined by 13 points at 1.1-fold steps.
"""

import importlib
import math
from statistics import median

import pytest

from cellsim.cell.engine import ic50


# ---------------------------------------------------------------- plumbing

def _modules():
    mods = []
    for name in ("cellsim.cell.engine", "cellsim.cell", "cellsim",
                 "cellsim.api", "cellsim.library", "cellsim.data"):
        try:
            mods.append(importlib.import_module(name))
        except Exception:
            pass
    return mods


_MODS = _modules()


def _klass(name):
    for mod in _MODS:
        obj = getattr(mod, name, None)
        if isinstance(obj, type):
            return obj
    return None


CellLine = _klass("CellLine")
Drug = _klass("Drug")
Params = _klass("Params")

if CellLine is None or Drug is None:
    pytest.skip("cellsim CellLine/Drug types not importable",
                allow_module_level=True)


def _instances(cls):
    """Every distinct `cls` instance the package exposes at module level."""
    found, seen = [], set()
    for mod in _MODS:
        for name in sorted(dir(mod)):
            if name.startswith("_"):
                continue
            try:
                obj = getattr(mod, name)
            except Exception:
                continue
            if isinstance(obj, cls):
                cands = [obj]
            elif isinstance(obj, dict):
                cands = [v for v in obj.values() if isinstance(v, cls)]
            elif isinstance(obj, (list, tuple, set, frozenset)):
                cands = [v for v in obj if isinstance(v, cls)]
            else:
                cands = []
            for c in cands:
                key = repr(c)
                if key not in seen:
                    seen.add(key)
                    found.append(c)
    if not found:
        try:
            found = [cls()]
        except Exception:
            found = []
    return found


LINES = _instances(CellLine)
DRUGS = _instances(Drug)

if not LINES or not DRUGS:
    pytest.skip("no concrete CellLine/Drug instances available",
                allow_module_level=True)

LINE = LINES[0]
DRUG = DRUGS[0]

# Small but non-trivial population / horizon, so the whole file stays cheap.
FAST = dict(n_cells_per_conc=12, t_end_h=48.0)


def _call(**kw):
    kw = dict(FAST, **kw)
    return ic50(LINE, DRUG, **kw)


# ---------------------------------------------------------------- contract

def test_returns_a_positive_finite_float_for_an_ordinary_line_and_drug():
    v = _call(guess_uM=1.0, seed=1, n_seeds=1)
    assert isinstance(v, float)
    # A half-kill concentration: strictly positive, and finite under
    # continuous exposure whenever the grid brackets a crossing.
    assert v > 0.0
    assert math.isfinite(v)


def test_is_deterministic_for_identical_arguments():
    a = _call(guess_uM=1.0, seed=7, n_seeds=1)
    b = _call(guess_uM=1.0, seed=7, n_seeds=1)
    assert a == b


def test_default_three_seed_result_is_the_median_of_the_three_single_runs():
    runs = [_call(guess_uM=1.0, seed=s, n_seeds=1) for s in (4, 5, 6)]
    # median of three values is the middle one exactly (no averaging),
    # and the documented default window is seed, seed+1, seed+2 = 4,5,6.
    assert _call(guess_uM=1.0, seed=4, n_seeds=3) == median(runs)


def test_single_seed_results_are_not_all_the_same_across_seeds():
    runs = [_call(guess_uM=1.0, seed=s, n_seeds=1) for s in (11, 12, 13, 14)]
    # Documented 10-20 % run-to-run spread, far wider than the 1.1-fold
    # (9.1 %) refinement step, so at least two of four must differ.
    assert len(set(runs)) > 1


def test_result_lies_inside_the_documented_search_grid():
    guess = 1.0
    v = _call(guess_uM=guess, seed=3, n_seeds=1)
    lo = guess * 3.2 ** -8   # 3.2**-8 = 8.880e-05 µM, low end of 17-point grid
    hi = guess * 3.2 ** 8    # 3.2**8  = 1.1259e+04 µM, high end of that grid
    assert lo <= v <= hi


def test_two_different_guesses_locate_the_same_ic50():
    # The grid spans eight decades, so a guess 100-fold either way still
    # brackets the same crossing; refinement is 1.1-fold, so the two
    # answers must agree far inside a factor of two.
    a = _call(guess_uM=0.1, seed=21, n_seeds=1)
    b = _call(guess_uM=10.0, seed=21, n_seeds=1)
    assert 0.5 <= a / b <= 2.0


# ----------------------------------------------- exposure_h (pulse) contract

def test_pulse_washed_out_at_t_end_matches_continuous_exposure():
    # A pulse washed out exactly at the read-out time is, by meaning,
    # continuous exposure for the whole experiment.
    cont = _call(guess_uM=1.0, seed=31, n_seeds=1)
    pulse = _call(guess_uM=1.0, seed=31, n_seeds=1, exposure_h=FAST["t_end_h"])
    assert math.isfinite(pulse)
    assert 0.8 <= pulse / cont <= 1.25


def test_shorter_exposure_needs_at_least_as_much_drug():
    # Holds for any half-kill definition: removing drug earlier cannot
    # make a given concentration kill more, so the concentration needed
    # can only rise (possibly to +inf) as exposure_h shrinks.
    cont = _call(guess_uM=1.0, seed=41, n_seeds=1)
    long_pulse = _call(guess_uM=1.0, seed=41, n_seeds=1, exposure_h=24.0)
    short_pulse = _call(guess_uM=1.0, seed=41, n_seeds=1, exposure_h=2.0)
    assert long_pulse >= cont * 0.95
    assert short_pulse >= long_pulse * 0.95
    # +inf is the documented value when no concentration reaches half kill,
    # so each pulse value is either a positive float or +inf.
    for v in (long_pulse, short_pulse):
        assert v > 0.0
        assert math.isfinite(v) or v == math.inf


# -------------------------------------------------------- input sensitivity

def test_different_drugs_give_different_ic50_values():
    if len(DRUGS) < 2:
        pytest.skip("only one Drug instance exposed by the package")
    a = ic50(LINE, DRUGS[0], guess_uM=1.0, seed=51, n_seeds=1, **FAST)
    b = ic50(LINE, DRUGS[1], guess_uM=1.0, seed=51, n_seeds=1, **FAST)
    # Potency is a property of the drug: two different fitted drugs must
    # not collapse onto one number.
    assert a != b


def test_different_lines_give_different_ic50_values():
    if len(LINES) < 2:
        pytest.skip("only one CellLine instance exposed by the package")
    a = ic50(LINES[0], DRUG, guess_uM=1.0, seed=61, n_seeds=1, **FAST)
    b = ic50(LINES[1], DRUG, guess_uM=1.0, seed=61, n_seeds=1, **FAST)
    assert a != b


def test_heterogeneity_off_tightens_the_run_to_run_spread():
    if Params is None:
        pytest.skip("Params not importable")
    try:
        base = Params()
    except Exception:
        pytest.skip("Params() needs arguments")
    if not hasattr(base, "het_sigma"):
        pytest.skip("Params has no het_sigma field")
    try:
        import dataclasses
        flat = dataclasses.replace(base, het_sigma=0.0)
    except Exception:
        try:
            flat = Params(het_sigma=0.0)
        except Exception:
            pytest.skip("cannot build Params with het_sigma=0")
    seeds = (71, 72, 73, 74)
    wide = [_call(guess_uM=1.0, seed=s, n_seeds=1, p=base) for s in seeds]
    tight = [_call(guess_uM=1.0, seed=s, n_seeds=1, p=flat) for s in seeds]
    # Documented cause of the spread is WHICH resistant lineages were drawn;
    # with het_sigma=0 there are none to draw, so the seed-to-seed range
    # must be no wider than with heterogeneity on.
    assert (max(tight) - min(tight)) <= (max(wide) - min(wide))
    for v in tight:
        assert v > 0.0 and math.isfinite(v)


def test_median_window_does_not_depend_on_cell_count_being_large():
    # The median over seed..seed+2 is defined for any n_cells_per_conc;
    # a smaller population must still yield a positive finite IC50.
    v = ic50(LINE, DRUG, guess_uM=1.0, seed=81, n_seeds=3,
             n_cells_per_conc=6, t_end_h=48.0)
    assert isinstance(v, float) and v > 0.0 and math.isfinite(v)

# LOOKS WRONG: the refinement is "13 points across that bracket (1.1-fold steps)", but 1.1**12 = 3.138 < 3.2, so 13 points at 1.1-fold cannot span a 3.2-fold bracket; 14 points (1.1**13 = 3.45) or a 1.102-fold step would be needed.
# LOOKS WRONG: "a 17-point grid over eight decades ... (3.2-fold steps)" spans 3.2**16 = 10**8.08, i.e. 8.08 decades; either the step is 10**0.5 = 3.162 (exactly eight decades) or the span is not exactly eight.
# NOT SETTLED: "half kill" has no reference point — 50 % of the untreated control's cell count at t_end_h, or 50 % of the seeded population, or 50 % of the control's net growth; these give different IC50s for a growing population and the choice should be stated.
# NOT SETTLED: the 10-20 % / "below 1 %" spread is quoted with no definition — is it a coefficient of variation, a relative range (max-min)/median, or an interquartile range over seeds?
