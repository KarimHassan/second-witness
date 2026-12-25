import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams

LN2 = np.log(2.0)


@pytest.mark.parametrize(
    "doubling_time_s",
    [
        1200.0,    # 20 min: k = ln2/1200, so T = ln2/k = 1200 s
        86400.0,   # 24 h = 24*3600 = 86400 s
        259200.0,  # 72 h = 72*3600 = 259200 s
    ],
)
def test_doubling_time_recovers_time_used_to_build_rate(doubling_time_s):
    # exponential growth: exp(k*T) = 2, so T = ln2/k
    params = CellFateParams(k_prolif_per_s=LN2 / doubling_time_s,
                            k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(doubling_time_s, rel=1e-9)


def test_doubling_time_for_explicit_rate():
    # T = ln2 / 1e-5 = 0.69314718056 / 1e-5 = 69314.718056 s
    params = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


def test_doubling_the_rate_halves_the_doubling_time():
    # T is inversely proportional to k when there is no death
    slow = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    fast = CellFateParams(k_prolif_per_s=2e-5, k_death_basal_per_s=0.0)
    # 69314.718056 / 2 = 34657.359028 s
    assert fast.doubling_time_s == pytest.approx(34657.359028, rel=1e-9)
    assert fast.doubling_time_s == pytest.approx(slow.doubling_time_s / 2.0, rel=1e-9)


def test_default_doubling_time_matches_default_proliferation_rate():
    params = CellFateParams()
    # default k_death_basal is 0, so T = ln2 / k_prolif
    expected = LN2 / params.k_prolif_per_s
    assert np.isfinite(params.doubling_time_s)
    assert params.doubling_time_s > 0.0
    assert params.doubling_time_s == pytest.approx(expected, rel=1e-9)


def test_default_doubling_time_matches_default_maxkill_rate():
    params = CellFateParams()
    # default k_maxkill = 2*ln2/T_default, so T_default = 2*ln2/k_maxkill
    expected = 2.0 * LN2 / params.k_maxkill_per_s
    assert params.doubling_time_s == pytest.approx(expected, rel=1e-9)


def test_non_growing_cells_return_none():
    # no proliferation means the population never doubles
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=0.0)
    assert params.doubling_time_s is None


def test_non_proliferating_dying_cells_return_none():
    # no proliferation and some death: the population only shrinks
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=1e-6)
    assert params.doubling_time_s is None


def test_drug_parameters_do_not_change_untreated_doubling_time():
    # "untreated": drug-response settings cannot enter the result
    params = CellFateParams(k_prolif_per_s=1e-5,
                            k_death_basal_per_s=0.0,
                            k_maxkill_per_s=5e-4,
                            cytostatic_fraction=0.25,
                            transduction_tau=10.0)
    # ln2 / 1e-5 = 69314.718056 s
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


def test_small_basal_death_never_shortens_doubling_time():
    # death either is ignored (T unchanged) or slows net growth (T longer);
    # under neither definition can it make the population double sooner
    without = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    with_death = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=1e-6)
    assert np.isfinite(with_death.doubling_time_s)
    assert with_death.doubling_time_s >= without.doubling_time_s * (1.0 - 1e-12)


def test_faster_proliferation_shortens_doubling_time_with_basal_death():
    # gross (ln2/k) and net (ln2/(k-d)) doubling times both fall as k grows
    slow = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=1e-6)
    fast = CellFateParams(k_prolif_per_s=3e-5, k_death_basal_per_s=1e-6)
    assert 0.0 < fast.doubling_time_s < slow.doubling_time_s


# NOT SETTLED: whether "untreated doubling time" includes basal death, so should it be ln2/k_prolif or ln2/(k_prolif - k_death_basal), with None when death is at least proliferation?
