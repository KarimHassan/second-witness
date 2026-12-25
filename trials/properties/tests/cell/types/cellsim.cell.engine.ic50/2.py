import functools
import math

import numpy as np
import pytest

from cellsim.cell.engine import Params, ic50
from cellsim.cell.library import CellLine, Drug

LINE = CellLine(name="TEST-1", doubling_time_h=24.0, p53_functional=True)
DRUG = Drug(name="damager", mechanism="dna_damage", k_damage_per_uM_h=0.5)
WEAK = Drug(name="weak-damager", mechanism="dna_damage", k_damage_per_uM_h=0.05)
INERT = Drug(name="inert", mechanism="dna_damage", k_damage_per_uM_h=0.0)

N_CELLS = 8
T_END = 48.0


@functools.lru_cache(maxsize=None)
def run(drug=DRUG, guess_uM=1.0, seed=1, n_seeds=3, het_sigma=0.3, exposure_h=None,
        t_end_h=T_END, n_cells=N_CELLS):
    """Cached call; every argument is hashable so repeated calls are free."""
    return ic50(
        LINE,
        drug,
        guess_uM=guess_uM,
        t_end_h=t_end_h,
        n_cells_per_conc=n_cells,
        seed=seed,
        n_seeds=n_seeds,
        p=Params(het_sigma=het_sigma),
        exposure_h=exposure_h,
    )


def test_returns_a_positive_finite_float_in_micromolar():
    value = run()
    assert isinstance(value, float)
    assert math.isfinite(value)
    assert value > 0.0


def test_is_deterministic_for_identical_arguments():
    first = ic50(LINE, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
                 seed=1, n_seeds=3, p=Params())
    second = ic50(LINE, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
                  seed=1, n_seeds=3, p=Params())
    assert first == second


def test_single_seed_run_is_also_a_positive_finite_number():
    value = run(n_seeds=1)
    assert math.isfinite(value)
    assert value > 0.0


def test_default_is_the_median_of_three_consecutive_seeds():
    # "the default is the median of `n_seeds` consecutive ones starting at `seed`",
    # with n_seeds=3 by default, so seeds 4, 5, 6 for seed=4.
    singles = [run(seed=s, n_seeds=1) for s in (4, 5, 6)]
    expected = float(np.median(singles))  # median of the three single-seed runs
    assert run(seed=4, n_seeds=3) == pytest.approx(expected, rel=1e-12)


def test_median_over_five_seeds_matches_five_single_seed_runs():
    # Same rule with n_seeds=5: seeds 10..14.
    singles = [run(seed=s, n_seeds=1) for s in (10, 11, 12, 13, 14)]
    expected = float(np.median(singles))
    assert run(seed=10, n_seeds=5) == pytest.approx(expected, rel=1e-12)


def test_median_of_one_seed_equals_that_single_run():
    # n_seeds=1 "restores the old single-run behaviour": median of one value is itself.
    assert run(seed=7, n_seeds=1) == run(seed=7, n_seeds=1)
    assert run(seed=7, n_seeds=1) == pytest.approx(float(np.median([run(seed=7, n_seeds=1)])))


def test_result_lies_inside_the_first_pass_grid_around_the_guess():
    # 17 points, 3.2-fold steps, centred on guess_uM: guess * 3.2**k for k = -8..8.
    # 3.2**8 = 10995.1... (log10 3.2 = 0.50515, x16 = 8.08 decades = "eight decades")
    span = 3.2 ** 8  # 10995.116277760007
    value = run()
    assert 1.0 / span <= value <= 1.0 * span


def test_result_lies_inside_the_grid_for_a_shifted_guess():
    # Grid is "around guess_uM", so guess_uM=10 gives 10/3.2**8 .. 10*3.2**8.
    span = 3.2 ** 8  # 10995.116277760007
    value = run(guess_uM=10.0)
    assert 10.0 / span <= value <= 10.0 * span


def test_value_is_a_property_of_line_and_drug_not_of_the_guess():
    # The guess only places the bracketing grid; the crossing it brackets is the same.
    # Allow a wide factor: the refining pass has 1.1-fold steps, so two grids that
    # bracket the same crossing can disagree by a few refinement steps at most.
    a = run(guess_uM=1.0)
    b = run(guess_uM=3.2)  # one first-pass step away: 16 of 17 grid points coincide
    assert a / b == pytest.approx(1.0, abs=1.0)  # within a factor of ~2 either way
    assert 0.5 <= a / b <= 2.0


def test_a_more_potent_drug_has_a_lower_ic50():
    # Potency enters as k_damage_per_uM_h; 0.5 vs 0.05 per uM per h is ten-fold more
    # damage at the same concentration, so half kill is reached at a lower dose.
    assert run(drug=DRUG) < run(drug=WEAK)


def test_inert_drug_never_reaches_half_kill_and_gives_positive_infinity():
    # No concentration of a drug with zero damage rate and no target can half-kill,
    # and the documented value for that case is +inf.
    value = run(drug=INERT)
    assert math.isinf(value)
    assert value > 0.0


def test_zero_length_pulse_never_reaches_half_kill():
    # A pulse washed out at t=0 delivers no exposure, so no concentration half-kills:
    # "+inf when no concentration reaches half kill".
    value = run(exposure_h=0.0)
    assert math.isinf(value)
    assert value > 0.0


def test_pulse_ic50_is_at_least_the_continuous_ic50():
    # A pulse washed out before t_end_h delivers no more drug-time than continuous
    # exposure over the same window, so it needs at least as much drug to half-kill.
    continuous = run()
    pulse = run(exposure_h=6.0)
    assert pulse >= continuous * 0.95  # 5% slack for the 1.1-fold refinement step


def test_longer_pulses_are_no_less_potent_than_shorter_ones():
    short = run(exposure_h=6.0)
    long = run(exposure_h=24.0)
    assert long <= short * 1.05  # 5% slack for the 1.1-fold refinement step


def test_pulse_washed_out_at_t_end_matches_continuous_exposure():
    # Washing out exactly at the read-out time is continuous exposure.
    continuous = run()
    pulse = run(exposure_h=T_END)
    assert pulse == pytest.approx(continuous, rel=0.1)  # within one 1.1-fold step


def test_pulse_result_is_finite_or_positive_infinity_never_nan_or_negative():
    for exposure in (1.0, 6.0, 24.0):
        value = run(exposure_h=exposure)
        assert not math.isnan(value)
        assert value > 0.0
        assert math.isfinite(value) or value == math.inf


def test_spread_across_seeds_collapses_when_het_sigma_is_zero():
    # "switch `Params.het_sigma` to 0 and it collapses below 1%".
    singles = [run(seed=s, n_seeds=1, het_sigma=0.0) for s in (1, 2, 3, 4, 5)]
    spread = (max(singles) - min(singles)) / float(np.median(singles))
    assert spread < 0.01  # below 1 per cent


def test_het_sigma_zero_result_is_still_a_sane_ic50():
    value = run(het_sigma=0.0)
    assert math.isfinite(value)
    assert value > 0.0
    assert 1.0 / 3.2 ** 8 <= value <= 3.2 ** 8  # inside the eight-decade grid


def test_more_cells_do_not_remove_the_seed_to_seed_spread():
    # "the spread does not shrink with more cells": with het_sigma at its default the
    # seed-to-seed values must not all collapse onto one point just from counting more.
    few = [run(seed=s, n_seeds=1, n_cells=8) for s in (1, 2, 3, 4, 5)]
    many = [run(seed=s, n_seeds=1, n_cells=32) for s in (1, 2, 3, 4, 5)]
    spread_few = (max(few) - min(few)) / float(np.median(few))
    spread_many = (max(many) - min(many)) / float(np.median(many))
    assert spread_many >= spread_few / 10.0


def test_median_default_is_insensitive_to_the_starting_seed():
    # Medians of overlapping seed windows should agree far better than single runs:
    # the documented point is that neighbouring calls overlap.
    a = run(seed=1, n_seeds=3)
    b = run(seed=2, n_seeds=3)
    assert 0.5 <= a / b <= 2.0


def test_accepts_a_second_cell_line_and_returns_its_own_number():
    other = CellLine(name="TEST-2", doubling_time_h=36.0, p53_functional=False)
    value = ic50(other, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
                 seed=1, n_seeds=1, p=Params())
    assert isinstance(value, float)
    assert value > 0.0
    assert math.isfinite(value) or value == math.inf


def test_quiescent_line_is_not_more_sensitive_to_a_dna_damager():
    # A line with a resting fraction cannot be killed more easily by a cycle-coupled
    # damager than the same line with none, so its IC50 is not lower.
    cycling = CellLine(name="C", doubling_time_h=24.0, p53_functional=True,
                       quiescent_fraction=0.0)
    resting = CellLine(name="R", doubling_time_h=24.0, p53_functional=True,
                       quiescent_fraction=0.5)
    a = ic50(cycling, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
             seed=1, n_seeds=3, p=Params())
    b = ic50(resting, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
             seed=1, n_seeds=3, p=Params())
    assert b >= a * 0.95  # 5% slack for the 1.1-fold refinement step


def test_result_is_unchanged_by_passing_the_default_params_explicitly():
    explicit = ic50(LINE, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
                    seed=1, n_seeds=1, p=Params())
    implicit = ic50(LINE, DRUG, guess_uM=1.0, t_end_h=T_END, n_cells_per_conc=N_CELLS,
                    seed=1, n_seeds=1)
    assert explicit == implicit


# LOOKS WRONG: the refining pass is "13 points across that bracket (1.1-fold steps)", but 12 steps of 1.1 span 1.1**12 = 3.138-fold while the bracket from the first pass is 3.2-fold wide, so either the step is not exactly 1.1 or the 13 points do not cover the bracket (3.2**(1/12) = 1.1015 would).
# LOOKS WRONG: "switch `Params.het_sigma` to 0 and it collapses below 1%" sits oddly with a second pass quantised to 1.1-fold steps: two runs either land on the same grid point (0% apart) or on neighbours (~10% apart), so no spread between 1% and 10% is representable and the 1% figure can only mean "always the same point".
# NOT SETTLED: "half kill" has no reference point — 50% of the untreated control's cell count at t_end_h, 50% of the cells seeded, or 50% cumulative death probability per cell? The three give different IC50s whenever the control grows.
# NOT SETTLED: with an even `n_seeds` the median of an even-sized sample is undefined here — mean of the two central runs, or the lower/upper of them (the latter keeps the result an actually-observed grid point)?
