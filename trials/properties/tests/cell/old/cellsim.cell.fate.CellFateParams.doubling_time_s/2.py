import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams

LN2 = float(np.log(2.0))


@pytest.mark.parametrize(
    "doubling_time_s",
    [
        1200.0,          # 20 min = 20 * 60
        86400.0,         # 24 h = 24 * 3600
        129600.0,        # 36 h = 36 * 3600
        2592000.0,       # 30 d = 30 * 86400
    ],
)
def test_doubling_time_recovers_value_used_to_build_rate(doubling_time_s):
    # k = ln2 / T, so the doubling time is ln2 / k = T
    params = CellFateParams(
        k_prolif_per_s=LN2 / doubling_time_s, k_death_basal_per_s=0.0
    )
    assert params.doubling_time_s == pytest.approx(doubling_time_s, rel=1e-12)


def test_doubling_time_from_explicit_rate():
    # ln2 / 1e-5 s^-1 = 0.69314718056 / 1e-5 = 69314.718056 s
    params = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


def test_population_doubles_after_one_doubling_time():
    k = 8e-6
    params = CellFateParams(k_prolif_per_s=k, k_death_basal_per_s=0.0)
    # N(T) / N(0) = exp(k * T) = 2
    assert np.exp(k * params.doubling_time_s) == pytest.approx(2.0, rel=1e-12)


def test_doubling_rate_halves_doubling_time():
    slow = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    fast = CellFateParams(k_prolif_per_s=2e-5, k_death_basal_per_s=0.0)
    # T is proportional to 1/k, so T(k) / T(2k) = 2
    assert slow.doubling_time_s / fast.doubling_time_s == pytest.approx(2.0)


def test_default_cells_doubling_time_matches_default_rate():
    params = CellFateParams()
    # default death is 0, so T = ln2 / default k_prolif
    expected = LN2 / params.k_prolif_per_s
    assert params.doubling_time_s == pytest.approx(expected, rel=1e-12)


def test_non_proliferating_cells_return_none():
    # k = 0: the population never doubles
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=0.0)
    assert params.doubling_time_s is None


@pytest.mark.parametrize(
    "drug_kwargs",
    [
        {"k_maxkill_per_s": 0.0},
        {"k_maxkill_per_s": 1e-3},
        {"cytostatic_fraction": 0.0},
        {"cytostatic_fraction": 0.5},
        {"cytostatic_fraction": 1.0},
    ],
)
def test_untreated_doubling_time_ignores_drug_parameters(drug_kwargs):
    params = CellFateParams(
        k_prolif_per_s=1e-5, k_death_basal_per_s=0.0, **drug_kwargs
    )
    # untreated: ln2 / 1e-5 = 69314.718056 s, whatever the drug would do
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


# NOT SETTLED: whether basal death enters the doubling time, so should it be ln2/k_prolif or ln2/(k_prolif - k_death_basal), with None when net growth is not positive?
