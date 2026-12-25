import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams


@pytest.mark.parametrize(
    "k_prolif, expected_s",
    [
        # ln2 / 86400 s gives 86400 s (24 h)
        (np.log(2.0) / 86400.0, 86400.0),
        # ln2 / 3600 s gives 3600 s (1 h)
        (np.log(2.0) / 3600.0, 3600.0),
        # ln2 / 1e-5 s^-1 = 0.69314718056 / 1e-5 = 69314.718056 s
        (1e-5, 69314.718056),
        # ln2 / 1e-9 s^-1 = 0.69314718056 / 1e-9 = 693147180.56 s
        (1e-9, 693147180.56),
    ],
)
def test_doubling_time_without_basal_death(k_prolif, expected_s):
    params = CellFateParams(k_prolif_per_s=k_prolif, k_death_basal_per_s=0.0)

    assert params.doubling_time_s == pytest.approx(expected_s, rel=1e-9)


def test_doubling_time_of_default_cell_matches_its_proliferation_rate():
    params = CellFateParams()

    # default basal death is 0, so T = ln2 / k_prolif
    expected_s = np.log(2.0) / params.k_prolif_per_s

    assert params.doubling_time_s == pytest.approx(expected_s, rel=1e-12)


def test_doubling_the_proliferation_rate_halves_the_doubling_time():
    slow = CellFateParams(k_prolif_per_s=1e-5)
    fast = CellFateParams(k_prolif_per_s=2e-5)

    # T(2k) / T(k) = 1 / 2 = 0.5
    assert fast.doubling_time_s / slow.doubling_time_s == pytest.approx(0.5, rel=1e-12)


def test_non_proliferating_cells_have_no_doubling_time():
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=0.0)

    assert params.doubling_time_s is None


def test_non_proliferating_dying_cells_have_no_doubling_time():
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=1e-6)

    assert params.doubling_time_s is None


@pytest.mark.parametrize(
    "drug_settings",
    [
        {"k_maxkill_per_s": 0.0},
        {"k_maxkill_per_s": 1e-3},
        {"cytostatic_fraction": 0.0},
        {"cytostatic_fraction": 0.5},
        {"transduction_tau": 100.0},
    ],
)
def test_drug_response_settings_do_not_change_untreated_doubling_time(drug_settings):
    params = CellFateParams(k_prolif_per_s=1e-5, **drug_settings)

    # untreated: ln2 / 1e-5 = 69314.718056 s
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


# NOT SETTLED: whether "untreated doubling time" uses gross proliferation or net growth when basal death is nonzero, so should it be ln2/k_prolif or ln2/(k_prolif - k_death_basal), with None when death is at least proliferation?
