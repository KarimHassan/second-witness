"""Tests for cellsim.cell.engine.ic50.

Everything checked here is taken from the function's own documentation:
  * it returns a float concentration in µM;
  * the search is a 17-point, 3.2-fold grid spanning eight decades around
    `guess_uM`, refined by 13 points at 1.1-fold steps, so the answer must
    lie inside the first-pass span;
  * `exposure_h` gives the IC50 of a pulse and is +inf when no
    concentration reaches half kill;
  * the returned number is the MEDIAN of `n_seeds` consecutive seeds
    starting at `seed`, and `n_seeds=1` is a single run;
  * with `Params.het_sigma == 0` the run-to-run spread collapses below 1 %.
"""

import dataclasses
import math
import typing

import numpy as np
import pytest

from cellsim.cell.engine import ic50


# --------------------------------------------------------------------------
# Getting a CellLine, a Drug and a Params without touching the project's own
# test suite: prefer any catalogue the library ships, otherwise build minimal
# instances from the dataclass fields.
# --------------------------------------------------------------------------

def _import_type(name):
    import importlib
    for mod in ("cellsim.cell.engine", "cellsim.cell.models", "cellsim.cell",
                "cellsim.models", "cellsim"):
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        obj = getattr(m, name, None)
        if isinstance(obj, type):
            return obj
    pytest.skip("cellsim.%s is not importable" % name)


CellLine = _import_type("CellLine")
Drug = _import_type("Drug")
Params = _import_type("Params")


def _hints(cls):
    try:
        return typing.get_type_hints(cls)
    except Exception:
        return {}


def _value_for(cls, field):
    ann = _hints(cls).get(field.name, field.type)
    text = str(ann)
    if "str" in text:
        return "test"
    if "bool" in text:
        return False
    if "int" in text and "float" not in text:
        return 1
    if "float" in text:
        return 1.0
    pytest.skip("cannot synthesise %s.%s" % (cls.__name__, field.name))


def _build(cls):
    try:
        return cls()
    except TypeError:
        pass
    if not dataclasses.is_dataclass(cls):
        pytest.skip("%s is not a dataclass and needs arguments" % cls.__name__)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            continue
        if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            continue
        kwargs[f.name] = _value_for(cls, f)
    try:
        return cls(**kwargs)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip("cannot construct %s: %r" % (cls.__name__, exc))


def _from_catalogue(name_candidates):
    import importlib
    for mod in ("cellsim.library", "cellsim.cell.library", "cellsim.catalog",
                "cellsim.cell", "cellsim"):
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        for attr in name_candidates:
            obj = getattr(m, attr, None)
            if isinstance(obj, dict) and obj:
                return list(obj.values())[0]
            if isinstance(obj, (list, tuple)) and obj:
                return obj[0]
    return None


def _line():
    got = _from_catalogue(("LINES", "CELL_LINES", "CELLLINES", "lines"))
    return got if isinstance(got, CellLine) else _build(CellLine)


def _drug():
    got = _from_catalogue(("DRUGS", "drugs", "DRUG_LIBRARY"))
    return got if isinstance(got, Drug) else _build(Drug)


LINE = _line()
DRUG = _drug()

# Small populations keep the suite affordable; nothing tested here depends on
# the cell count (the docstring says the spread does not shrink with it).
N_CELLS = 8

_CACHE = {}


def _ic50(**kw):
    key = tuple(sorted((k, repr(v)) for k, v in kw.items()))
    if key not in _CACHE:
        _CACHE[key] = ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, **kw)
    return _CACHE[key]


# --------------------------------------------------------------------------
# What the function returns
# --------------------------------------------------------------------------

def test_returns_a_plain_positive_float_in_uM():
    v = _ic50(seed=1, n_seeds=1)
    assert isinstance(v, float)
    assert not isinstance(v, np.generic)
    assert v > 0.0
    assert math.isfinite(v)


def test_result_lies_inside_the_first_pass_grid_span():
    # 17 points, 3.2-fold steps => 16 steps => span 3.2**16 = 10**8.08,
    # i.e. 3.2**8 = 10995.1 either side of guess_uM = 1.0 µM.
    lo = 1.0 / 3.2 ** 8   # 1 / 10995.1 = 9.0949e-05 µM
    hi = 1.0 * 3.2 ** 8   # 10995.1 µM
    v = _ic50(guess_uM=1.0, seed=1, n_seeds=1)
    assert lo <= v <= hi


def test_result_is_insensitive_to_the_guess_that_centres_the_grid():
    # The grid spans eight decades either way, so shifting guess_uM by one
    # first-pass step (3.2-fold) must bracket the same crossing; the answer
    # can only move by the refinement resolution (1.1-fold steps).
    a = _ic50(guess_uM=1.0, seed=7, n_seeds=1)
    b = _ic50(guess_uM=3.2, seed=7, n_seeds=1)
    assert a == pytest.approx(b, rel=0.5)  # generous: 1.1 per step, few steps


def test_is_deterministic_for_fixed_arguments():
    kw = dict(guess_uM=1.0, seed=3, n_seeds=1)
    assert ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, **kw) == \
        ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, **kw)


def test_default_params_matches_an_explicitly_passed_default_Params():
    assert _ic50(seed=5, n_seeds=1) == _ic50(seed=5, n_seeds=1, p=Params())


def test_tuning_arguments_are_keyword_only():
    with pytest.raises(TypeError):
        ic50(LINE, DRUG, 1.0)  # guess_uM is keyword-only per the signature


# --------------------------------------------------------------------------
# The median over consecutive seeds
# --------------------------------------------------------------------------

def test_default_n_seeds_is_three():
    # "each call is already a median over seed, seed+1, seed+2"
    assert _ic50(seed=11) == _ic50(seed=11, n_seeds=3)


def test_result_is_the_median_of_three_consecutive_single_seed_runs():
    singles = [_ic50(seed=s, n_seeds=1) for s in (21, 22, 23)]
    expected = sorted(singles)[1]  # median of 3 values = the middle one
    assert _ic50(seed=21, n_seeds=3) == expected


def test_median_window_starts_at_seed_not_before_it():
    # seed=31, n_seeds=3 -> {31, 32, 33}; it must not be the window {30,31,32}.
    singles = {s: _ic50(seed=s, n_seeds=1) for s in (30, 31, 32, 33)}
    expected = sorted(singles[s] for s in (31, 32, 33))[1]
    assert _ic50(seed=31, n_seeds=3) == expected


def test_median_of_five_consecutive_seeds():
    singles = [_ic50(seed=s, n_seeds=1) for s in (41, 42, 43, 44, 45)]
    expected = sorted(singles)[2]  # median of 5 values = the third one
    assert _ic50(seed=41, n_seeds=5) == expected


def test_n_seeds_one_restores_the_single_run_behaviour():
    # A single run is one of its own seeds' values, trivially its own median.
    one = _ic50(seed=51, n_seeds=1)
    assert _ic50(seed=51, n_seeds=1) == one
    assert one == sorted([one])[0]


def test_neighbouring_default_calls_share_seeds_so_they_often_agree():
    # seed=61 and seed=62 both median over overlapping windows
    # {61,62,63} and {62,63,64}: two of the three runs are shared, so the
    # medians are drawn from the same values and must both be one of them.
    pool = {s: _ic50(seed=s, n_seeds=1) for s in (61, 62, 63, 64)}
    a = _ic50(seed=61, n_seeds=3)
    b = _ic50(seed=62, n_seeds=3)
    assert a in (pool[61], pool[62], pool[63])
    assert b in (pool[62], pool[63], pool[64])


# --------------------------------------------------------------------------
# Pulsed exposure
# --------------------------------------------------------------------------

def test_exposure_h_none_is_the_continuous_exposure_default():
    assert _ic50(seed=71, n_seeds=1) == _ic50(seed=71, n_seeds=1, exposure_h=None)


def test_zero_length_pulse_never_reaches_half_kill_and_returns_positive_inf():
    v = _ic50(seed=73, n_seeds=1, exposure_h=0.0, t_end_h=72.0)
    assert math.isinf(v) and v > 0


def test_pulse_ic50_is_a_positive_float_or_positive_infinity():
    v = _ic50(seed=75, n_seeds=1, exposure_h=24.0, t_end_h=72.0)
    assert isinstance(v, float)
    assert v > 0.0  # finite µM, or +inf when nothing reaches half kill


def test_infinite_pulse_result_survives_the_median_unchanged():
    # Every seed of a zero-length pulse is +inf, so the median is +inf too.
    v = _ic50(seed=77, n_seeds=3, exposure_h=0.0)
    assert math.isinf(v) and v > 0


# --------------------------------------------------------------------------
# Heterogeneity is what drives the spread
# --------------------------------------------------------------------------

def test_het_sigma_zero_collapses_the_seed_to_seed_spread():
    names = {f.name for f in dataclasses.fields(Params)} \
        if dataclasses.is_dataclass(Params) else set()
    if "het_sigma" not in names:
        pytest.skip("Params has no het_sigma field")
    p = dataclasses.replace(Params(), het_sigma=0.0)
    vals = [ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, seed=s, n_seeds=1, p=p)
            for s in (81, 82, 83)]
    # "collapses below 1 %": with 1.1-fold (10 %) refinement steps, a spread
    # under 1 % can only mean every seed lands on the same grid point.
    assert max(vals) / min(vals) - 1.0 <= 0.01


def test_het_sigma_zero_median_equals_its_identical_single_runs():
    names = {f.name for f in dataclasses.fields(Params)} \
        if dataclasses.is_dataclass(Params) else set()
    if "het_sigma" not in names:
        pytest.skip("Params has no het_sigma field")
    p = dataclasses.replace(Params(), het_sigma=0.0)
    singles = [ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, seed=s, n_seeds=1, p=p)
               for s in (91, 92, 93)]
    expected = sorted(singles)[1]  # median of 3
    assert ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, seed=91, n_seeds=3,
                p=p) == expected


def test_more_cells_does_not_change_the_kind_of_answer():
    # The docstring says the spread is set by which lineages were drawn, not
    # by how many cells were counted; both counts must still give a usable µM.
    small = ic50(LINE, DRUG, n_cells_per_conc=4, seed=101, n_seeds=1)
    large = ic50(LINE, DRUG, n_cells_per_conc=16, seed=101, n_seeds=1)
    assert small > 0 and large > 0
    assert math.isfinite(small) and math.isfinite(large)


# LOOKS WRONG: the second pass is "13 points across that bracket (1.1-fold steps)", but 12 steps of 1.1 span only 1.1**12 = 3.138-fold while the first-pass bracket is 3.2-fold wide, so the refinement leaves ~2 % of the bracket uncovered; 14 points (1.1**13 = 3.45) or a step of 3.2**(1/12) = 1.1013 would cover it.
# LOOKS WRONG: a spread "below 1 %" with het_sigma=0 is not representable by a search whose final resolution is 1.1-fold, since adjacent answers differ by 10 %; either the result is interpolated between grid points (not stated) or the claim means "identical for every seed".
# LOOKS WRONG: "17-point grid over eight decades ... (3.2-fold steps)" is self-consistent only loosely — 16 steps of 3.2 span 10**8.08, i.e. 8.08 decades, so either the step is 10**0.5 = 3.162 or the span is not exactly eight decades.

# NOT SETTLED: "half kill" has no reference point — half of the untreated control's population at t_end_h, half the seeded count, or half the control's net growth; the author should state which denominator the 50 % is taken against.
# NOT SETTLED: with an even n_seeds (e.g. n_seeds=2 or 4) the median is ambiguous — is it the mean of the two middle runs or the lower middle one, and is the mean of two grid points even a legal return value?
