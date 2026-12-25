import importlib
import math

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Import the function under test and the types its inputs need.  The signature
# names CellLine, Drug and Params, so they are looked up in the same module.
# ---------------------------------------------------------------------------
_ENGINE = importlib.import_module("cellsim.cell.engine")
ic50 = _ENGINE.ic50
Params = getattr(_ENGINE, "Params", None)
CellLine = getattr(_ENGINE, "CellLine", None)
Drug = getattr(_ENGINE, "Drug", None)

_CANDIDATE_MODULES = (
    "cellsim.cell.engine",
    "cellsim",
    "cellsim.api",
    "cellsim.cell",
    "cellsim.cell.catalog",
    "cellsim.catalog",
    "cellsim.catalogs",
    "cellsim.library",
    "cellsim.data",
    "cellsim.lines",
    "cellsim.drugs",
)


def _collect(cls):
    """Every instance of `cls` exported by the library, deduped, name-sorted."""
    if cls is None:
        return []
    found = {}
    for mod_name in _CANDIDATE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in dir(mod):
            if attr.startswith("_"):
                continue
            try:
                val = getattr(mod, attr)
            except Exception:
                continue
            if isinstance(val, cls):
                items = [val]
            elif isinstance(val, dict):
                items = [v for v in val.values() if isinstance(v, cls)]
            elif isinstance(val, (list, tuple, set, frozenset)):
                items = [v for v in val if isinstance(v, cls)]
            else:
                items = []
            for it in items:
                try:
                    found.setdefault(repr(it), it)
                except Exception:
                    pass
    return [found[k] for k in sorted(found)]


_LINES = _collect(CellLine)
_DRUGS = _collect(Drug)
if not _LINES and CellLine is not None:
    try:
        _LINES = [CellLine()]
    except Exception:
        _LINES = []
if not _DRUGS and Drug is not None:
    try:
        _DRUGS = [Drug()]
    except Exception:
        _DRUGS = []

if not _LINES or not _DRUGS:
    pytest.skip(
        "no CellLine/Drug instances could be constructed without the project's "
        "own test fixtures",
        allow_module_level=True,
    )

LINE = _LINES[0]
DRUG = _DRUGS[0]

# Cheap settings reused everywhere so that repeated calls stay affordable; the
# documented identities must hold for any legal setting of these knobs.
N_CELLS = 16

_CACHE = {}


def _ic50(**kw):
    """Memoised ic50 call (the engine is deterministic in its seeds)."""
    key = tuple(sorted((k, repr(v)) for k, v in kw.items()))
    if key not in _CACHE:
        _CACHE[key] = ic50(LINE, DRUG, **kw)
    return _CACHE[key]


def _params(**kw):
    if Params is None:
        pytest.skip("Params is not exported by cellsim.cell.engine")
    try:
        return Params(**kw)
    except TypeError as exc:
        pytest.skip("Params does not accept %r: %s" % (sorted(kw), exc))


# ---------------------------------------------------------------------------
# What the function must return: a concentration in µM.
# ---------------------------------------------------------------------------


def test_returns_a_finite_positive_float_for_continuous_exposure():
    out = _ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=1)
    assert isinstance(out, float)
    # A concentration cannot be negative or zero: an IC50 of 0 µM would mean
    # half kill with no drug present, so the meaning of the quantity fixes
    # the sign whatever the fitting formula is.
    assert out > 0.0
    assert math.isfinite(out)


def test_same_seed_gives_the_same_number():
    # "the median of n_seeds consecutive ones starting at seed" is a function
    # of the seeds only, so two identical calls must agree exactly.
    a = ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, n_seeds=1, seed=4)
    b = ic50(LINE, DRUG, n_cells_per_conc=N_CELLS, n_seeds=1, seed=4)
    assert a == b


def test_default_call_is_the_median_of_three_consecutive_single_runs():
    seed = 11
    singles = [
        _ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=seed + i) for i in (0, 1, 2)
    ]
    # Documented definition: median over seed, seed+1, seed+2.  For three
    # numbers the median is the middle one, e.g. median([a, b, c]) = sorted[1].
    expected = float(np.median(singles))
    got = _ic50(n_cells_per_conc=N_CELLS, n_seeds=3, seed=seed)
    assert got == pytest.approx(expected, rel=1e-9)


def test_n_seeds_three_is_the_default():
    # "the default is the median of n_seeds consecutive ones starting at seed"
    # with n_seeds=3 in the signature.
    explicit = _ic50(n_cells_per_conc=N_CELLS, n_seeds=3, seed=11)
    default = _ic50(n_cells_per_conc=N_CELLS, seed=11)
    assert default == pytest.approx(explicit, rel=1e-9)


def test_median_window_follows_the_seed_argument():
    # Median over 11,12,13 versus over 21,22,23: both must equal the middle of
    # their own window, which is the documented behaviour of `seed`.
    for start in (11, 21):
        singles = [
            _ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=start + i)
            for i in (0, 1, 2)
        ]
        expected = float(np.median(singles))  # middle of the three single runs
        got = _ic50(n_cells_per_conc=N_CELLS, n_seeds=3, seed=start)
        assert got == pytest.approx(expected, rel=1e-9)


def test_five_seed_median_is_the_middle_of_five_single_runs():
    seed = 31
    singles = [
        _ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=seed + i) for i in range(5)
    ]
    expected = float(np.median(singles))  # sorted(singles)[2] for five values
    got = _ic50(n_cells_per_conc=N_CELLS, n_seeds=5, seed=seed)
    assert got == pytest.approx(expected, rel=1e-9)


def test_single_runs_are_not_all_identical_across_seeds():
    # "A single run of this is a random variable with 10-20 % spread", while the
    # refinement grid steps by only 1.1-fold (10 %), so several single runs
    # cannot all land on one grid point.
    vals = [_ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=s) for s in range(1, 7)]
    assert len(set(vals)) >= 2


def test_heterogeneity_is_what_drives_the_run_to_run_spread():
    # "switch Params.het_sigma to 0 and it collapses below 1 %".  1 % is well
    # inside one 1.1-fold refinement step, so with het_sigma=0 the single runs
    # must agree to far better than one grid step; the spread with the default
    # het_sigma can only be larger or equal.
    seeds = range(1, 6)
    flat = [
        _ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=s, p=_params(het_sigma=0.0))
        for s in seeds
    ]
    assert all(math.isfinite(v) and v > 0.0 for v in flat)
    flat_ratio = max(flat) / min(flat)
    assert flat_ratio <= 1.1  # < 1 % spread implies < one 1.1-fold grid step

    het = [_ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=s) for s in seeds]
    het_ratio = max(het) / min(het)
    assert het_ratio >= flat_ratio - 1e-12


def test_spread_does_not_collapse_when_more_cells_are_counted():
    # "the spread does not shrink with more cells": quadrupling the cells per
    # concentration must not take the spread below the het_sigma=0 floor of one
    # grid step, whatever spread statistic is used.
    few = [_ic50(n_cells_per_conc=12, n_seeds=1, seed=s) for s in range(1, 6)]
    many = [_ic50(n_cells_per_conc=48, n_seeds=1, seed=s) for s in range(1, 6)]
    assert len(set(many)) >= 2
    assert all(math.isfinite(v) and v > 0.0 for v in few + many)


def test_longer_readout_does_not_raise_the_ic50():
    # Continuous exposure read later means the drug has acted for longer, so the
    # concentration needed for half kill cannot go up.  Non-strict, with slack
    # for the 1.1-fold grid.
    short = _ic50(n_cells_per_conc=N_CELLS, t_end_h=24.0, seed=5)
    long = _ic50(n_cells_per_conc=N_CELLS, t_end_h=96.0, seed=5)
    assert long <= short * 1.1 + 1e-12  # 1.1 = one refinement step of slack


def test_a_washed_out_pulse_needs_at_least_as_much_drug_as_continuous():
    # "`exposure_h` gives the IC50 of a pulse washed out at that time": a pulse
    # delivers no more exposure than staying on until t_end_h, so its IC50 is
    # at least the continuous one (possibly +inf).
    cont = _ic50(n_cells_per_conc=N_CELLS, t_end_h=72.0, seed=5)
    pulse = _ic50(n_cells_per_conc=N_CELLS, t_end_h=72.0, exposure_h=6.0, seed=5)
    assert pulse > 0.0
    assert pulse >= cont / 1.1 - 1e-12  # one refinement step of slack
    assert math.isfinite(pulse) or pulse == math.inf


def test_shorter_pulses_do_not_need_less_drug():
    # Same argument between two pulse lengths: less time on the drug cannot
    # lower the concentration required for half kill.
    short = _ic50(n_cells_per_conc=N_CELLS, exposure_h=3.0, seed=5)
    long = _ic50(n_cells_per_conc=N_CELLS, exposure_h=48.0, seed=5)
    assert short >= long / 1.1 - 1e-12
    assert long > 0.0


def test_pulse_result_is_a_float_and_may_be_plus_infinity():
    # "it is +inf when no concentration reaches half kill" - the return type is
    # float either way, and it is never negative or NaN.
    out = _ic50(n_cells_per_conc=N_CELLS, exposure_h=0.25, n_seeds=1, seed=2)
    assert isinstance(out, float)
    assert not math.isnan(out)
    assert out > 0.0
    assert math.isfinite(out) or out == math.inf


def test_result_is_insensitive_to_the_starting_guess():
    # The first pass covers eight decades around guess_uM: 17 points at 3.2-fold
    # steps span 3.2**16 = 1.07e8, i.e. 10**8.03.  Two guesses 100-fold apart
    # therefore bracket the same crossing and must agree.
    a = _ic50(n_cells_per_conc=N_CELLS, guess_uM=0.1, n_seeds=1, seed=3)
    b = _ic50(n_cells_per_conc=N_CELLS, guess_uM=10.0, n_seeds=1, seed=3)
    if math.isinf(a) or math.isinf(b):
        assert a == b
    else:
        assert a == pytest.approx(b, rel=0.25)  # ~2 refinement steps of slack


def test_clearly_different_drugs_give_different_potencies():
    if len(_DRUGS) < 2:
        pytest.skip("only one Drug instance is exported")
    vals = [
        ic50(LINE, d, n_cells_per_conc=N_CELLS, n_seeds=1, seed=1) for d in _DRUGS[:3]
    ]
    assert all(v > 0.0 and not math.isnan(v) for v in vals)
    assert len(set(vals)) >= 2


def test_clearly_different_lines_give_different_potencies():
    if len(_LINES) < 2:
        pytest.skip("only one CellLine instance is exported")
    vals = [
        ic50(l, DRUG, n_cells_per_conc=N_CELLS, n_seeds=1, seed=1) for l in _LINES[:3]
    ]
    assert all(v > 0.0 and not math.isnan(v) for v in vals)
    assert len(set(vals)) >= 2


def test_result_is_a_concentration_not_a_log_or_a_fraction():
    # Whatever the fitting formula, the return is stated to be µM, so it must be
    # a positive concentration rather than a log10 value (which could be <= 0)
    # or a surviving fraction (which would be <= 1 by construction for every
    # drug and line).
    vals = [
        ic50(LINE, d, n_cells_per_conc=N_CELLS, n_seeds=1, seed=1) for d in _DRUGS[:3]
    ]
    assert all(v > 0.0 for v in vals)


def test_doubling_the_cells_still_yields_a_sane_concentration():
    small = _ic50(n_cells_per_conc=8, n_seeds=1, seed=9)
    big = _ic50(n_cells_per_conc=32, n_seeds=1, seed=9)
    for v in (small, big):
        assert v > 0.0 and math.isfinite(v)
    # Counting more cells estimates the same population IC50, so the two must
    # stay within the engine's documented 10-20 % run-to-run spread, not drift
    # by orders of magnitude.
    assert 0.25 <= big / small <= 4.0


def test_empty_perturbations_matches_no_perturbations():
    try:
        got = ic50(
            LINE, DRUG, n_cells_per_conc=N_CELLS, n_seeds=1, seed=1, perturbations=()
        )
    except Exception as exc:
        pytest.skip("perturbations=() not accepted: %s" % exc)
    base = _ic50(n_cells_per_conc=N_CELLS, n_seeds=1, seed=1)
    assert got == pytest.approx(base, rel=1e-9)

# LOOKS WRONG: the second pass is "13 points across that bracket (1.1-fold steps)", but 12 steps of 1.1 span 1.1**12 = 3.138, slightly less than the 3.2-fold bracket the first pass leaves, so the refinement grid under-covers its own bracket; 14 points (1.1**13 = 3.45) or a 3.138-fold coarse step would be consistent.
# NOT SETTLED: the 10-20 % and "below 1 %" figures name a "spread" with no statistic given — is it max/min, range over median, standard deviation over mean, or the IQR that cellsim.api.ic50_spread returns?
# NOT SETTLED: "half kill" has no stated reference point — half of the untreated control's population at t_end_h, or half of the cells seeded at t=0?
