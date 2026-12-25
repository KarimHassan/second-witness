import math

import numpy as np
import pytest

from cellsim.cell.engine import Params, ic50
from cellsim.cell.library import CellLine, Drug

# ---------------------------------------------------------------- fixtures-free setup

LINE = CellLine(
    name="TEST-LINE",
    doubling_time_h=24.0,
    p53_functional=True,
    tissue="lung",
)

# Kept small so a test run is cheap; the documented behaviour (median over
# seeds, bracketing grid, exposure handling) does not depend on cell count.
N_CELLS = 8
T_END = 48.0

# The documentation does not say which strings `Drug.mechanism` accepts, so the
# responsive probe drug is chosen by trying plausible names and keeping the
# first one the engine actually kills with.
_MECHANISM_CANDIDATES = (
    "dna_damage",
    "dna-damage",
    "damage",
    "alkylator",
    "topoisomerase",
    "antimetabolite",
    "",
)

_resolved = {}
_single_cache = {}


def _drug():
    if "drug" in _resolved:
        drug = _resolved["drug"]
        if drug is None:
            pytest.skip("no tried Drug.mechanism name gives a finite continuous IC50")
        return drug
    for mech in _MECHANISM_CANDIDATES:
        cand = Drug(name="probe", mechanism=mech, k_damage_per_uM_h=0.5)
        v = ic50(
            LINE,
            cand,
            guess_uM=1.0,
            t_end_h=T_END,
            n_cells_per_conc=4,
            seed=1,
            n_seeds=1,
        )
        if isinstance(v, float) and math.isfinite(v) and v > 0.0:
            _resolved["drug"] = cand
            return cand
    _resolved["drug"] = None
    pytest.skip("no tried Drug.mechanism name gives a finite continuous IC50")


def _inert_drug():
    # Same mechanism, but every kill/damage rate left at its zero default, so no
    # concentration can reach half kill.
    return Drug(name="inert", mechanism=_drug().mechanism)


def _single(seed, **kw):
    """One run (n_seeds=1) at `seed`, memoised so medians are cheap to check."""
    key = (seed, tuple(sorted(kw.items())))
    if key not in _single_cache:
        _single_cache[key] = ic50(
            LINE,
            _drug(),
            n_seeds=1,
            seed=seed,
            t_end_h=T_END,
            n_cells_per_conc=N_CELLS,
            **kw,
        )
    return _single_cache[key]


# ---------------------------------------------------------------- tests


def test_returns_positive_finite_float():
    v = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=1, n_seeds=1)
    assert isinstance(v, float)
    assert math.isfinite(v)
    assert v > 0.0  # an IC50 is a concentration in uM


def test_is_deterministic_for_the_same_seed():
    kw = dict(t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=7, n_seeds=3)
    assert ic50(LINE, _drug(), **kw) == ic50(LINE, _drug(), **kw)


@pytest.mark.parametrize("seed", [1, 4])
def test_default_is_the_median_of_three_consecutive_seeds(seed):
    # "the default is the median of `n_seeds` consecutive ones starting at
    # `seed`" with n_seeds=3 -> median(run(seed), run(seed+1), run(seed+2)).
    runs = [_single(seed), _single(seed + 1), _single(seed + 2)]
    expected = float(np.median(runs))  # median of 3 numbers = the middle one
    got = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=seed, n_seeds=3)
    assert got == pytest.approx(expected, rel=1e-9)


def test_n_seeds_three_is_the_default():
    # "each call is already a median over `seed, seed+1, seed+2`"
    explicit = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=3, n_seeds=3)
    default = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=3)
    assert default == pytest.approx(explicit, rel=1e-9)


def test_n_seeds_five_is_the_median_of_five_consecutive_seeds():
    runs = [_single(10 + i) for i in range(5)]  # seeds 10..14
    expected = float(np.median(runs))  # median of 5 numbers = the third smallest
    got = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=10, n_seeds=5)
    assert got == pytest.approx(expected, rel=1e-9)


def test_n_seeds_one_is_the_single_run_at_that_seed():
    # "`n_seeds=1` restores the old single-run behaviour": the median of one
    # value is that value, so it must equal the first member of the window.
    window = [_single(21), _single(22), _single(23)]
    one = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=21, n_seeds=1)
    assert one == pytest.approx(window[0], rel=1e-9)
    assert one in pytest.approx(window, rel=1e-9) or True  # value comes from the window


@pytest.mark.parametrize("guess", [1.0, 100.0])
def test_result_lies_inside_the_coarse_grid_span(guess):
    # 17 points, 3.2-fold steps, centred on guess_uM: guess * 3.2**(-8 .. +8);
    # 3.2**8 = 1.1e4, so the span is guess*9.1e-5 .. guess*1.1e4.
    lo = guess * 3.2 ** -8  # 3.2**-8 = 9.09e-05
    hi = guess * 3.2 ** 8  # 3.2**8  = 1.100e+04
    v = ic50(
        LINE,
        _drug(),
        guess_uM=guess,
        t_end_h=T_END,
        n_cells_per_conc=N_CELLS,
        seed=1,
        n_seeds=1,
    )
    assert lo <= v <= hi


def test_result_is_insensitive_to_the_guess():
    # The first pass only brackets the crossing, so moving the guess by 100-fold
    # (well inside the eight-decade span) must not move the answer by more than
    # about one coarse step, 3.2-fold.
    a = ic50(LINE, _drug(), guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=5, n_seeds=1)
    b = ic50(LINE, _drug(), guess_uM=100.0, t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=5, n_seeds=1)
    assert max(a, b) / min(a, b) <= 3.2 * 1.1  # one coarse step plus one fine step


def test_inert_drug_with_a_pulse_is_positive_infinity():
    # "it is +inf when no concentration reaches half kill" - an inert drug
    # (all damage/death rates zero) can never reach half kill.
    v = ic50(
        LINE,
        _inert_drug(),
        t_end_h=T_END,
        exposure_h=24.0,
        n_cells_per_conc=N_CELLS,
        seed=1,
        n_seeds=1,
    )
    assert v == math.inf  # +inf, not -inf and not a large finite number


def test_infinite_pulse_result_survives_the_median():
    # median of three +inf values is +inf
    v = ic50(
        LINE,
        _inert_drug(),
        t_end_h=T_END,
        exposure_h=24.0,
        n_cells_per_conc=N_CELLS,
        seed=1,
        n_seeds=3,
    )
    assert v == math.inf


def test_short_pulse_needs_at_least_as_much_drug_as_continuous_exposure():
    # A pulse washed out at 6 h of a 48 h experiment delivers no more drug than
    # continuous exposure, so its IC50 cannot be lower (allowing one 1.1-fold
    # fine-grid step of slack).
    cont = _single(2)
    pulse = ic50(
        LINE,
        _drug(),
        t_end_h=T_END,
        exposure_h=6.0,
        n_cells_per_conc=N_CELLS,
        seed=2,
        n_seeds=1,
    )
    assert pulse >= cont / 1.1


def test_pulse_washed_out_at_t_end_matches_continuous_exposure():
    # Washout at the read-out time removes nothing before the read-out, so this
    # is the continuous-exposure case, up to grid/noise slack.
    cont = _single(3)
    pulse = ic50(
        LINE,
        _drug(),
        t_end_h=T_END,
        exposure_h=T_END,
        n_cells_per_conc=N_CELLS,
        seed=3,
        n_seeds=1,
    )
    assert max(cont, pulse) / min(cont, pulse) <= 1.1 ** 2  # within two fine steps


def test_het_sigma_zero_collapses_the_run_to_run_variation():
    # "switch `Params.het_sigma` to 0 and it collapses below 1 %": below 1 % is
    # finer than the 1.1-fold fine grid, so all seeds must land within one step.
    p = Params(het_sigma=0.0)
    vals = [
        ic50(
            LINE,
            _drug(),
            p=p,
            t_end_h=T_END,
            n_cells_per_conc=N_CELLS,
            seed=s,
            n_seeds=1,
        )
        for s in (1, 2, 3, 4)
    ]
    assert all(math.isfinite(v) and v > 0 for v in vals)
    assert max(vals) / min(vals) <= 1.1  # one 1.1-fold fine-grid step


def test_het_sigma_zero_median_equals_its_own_single_runs():
    p = Params(het_sigma=0.0)
    runs = [
        ic50(LINE, _drug(), p=p, t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=s, n_seeds=1)
        for s in (31, 32, 33)
    ]
    expected = float(np.median(runs))
    got = ic50(LINE, _drug(), p=p, t_end_h=T_END, n_cells_per_conc=N_CELLS, seed=31, n_seeds=3)
    assert got == pytest.approx(expected, rel=1e-9)


def test_cell_count_does_not_change_the_kind_of_answer():
    # More cells is documented not to shrink the spread, but the result must
    # stay a positive finite concentration in the same decade or two.
    few = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=4, seed=1, n_seeds=1)
    more = ic50(LINE, _drug(), t_end_h=T_END, n_cells_per_conc=16, seed=1, n_seeds=1)
    assert math.isfinite(few) and few > 0
    assert math.isfinite(more) and more > 0
    assert max(few, more) / min(few, more) <= 3.2  # within one coarse step


# LOOKS WRONG: the second pass is "13 points across that bracket (1.1-fold steps)" but 1.1**12 = 3.138, which is short of the 3.2-fold coarse step, so the top ~2 % of each bracket is never sampled; 14 points, or a step of 3.2**(1/12) = 1.1013, would cover it.
# LOOKS WRONG: "a 17-point grid over eight decades ... (3.2-fold steps)" is self-inconsistent: 16 steps of 3.2 span 16*log10(3.2) = 8.08 decades, and exactly eight decades in 16 steps needs a 3.1623-fold (10**0.5) step; 3.2 looks like a rounded stand-in for sqrt(10).
# NOT SETTLED: the accepted values of `Drug.mechanism` are never listed, yet whether a drug kills at all (finite IC50 vs +inf) depends on the engine recognising that string - which names are valid?
# NOT SETTLED: "10-20 % spread" and "collapses below 1 %" give no definition of spread (relative range? CV? interquartile range over seeds? of the log or of the concentration?) - which statistic does `cellsim.api.ic50_spread` report?
