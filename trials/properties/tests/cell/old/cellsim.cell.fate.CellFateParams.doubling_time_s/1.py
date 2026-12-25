import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams


@pytest.mark.parametrize(
    "doubling_s",
    [
        3600.0,    # 1 h
        86400.0,   # 24 h = 24 * 3600
        172800.0,  # 48 h = 48 * 3600
    ],
)
def test_doubling_time_recovers_value_used_to_build_rate(doubling_s):
    # k = ln2 / T, so the doubling time is ln2 / k = T
    params = CellFateParams(k_prolif_per_s=np.log(2.0) / doubling_s,
                            k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(doubling_s, rel=1e-9)


def test_doubling_time_from_explicit_rate():
    # ln2 / 1e-5 s^-1 = 0.69314718056 / 1e-5 = 69314.718056 s
    params = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


def test_doubling_the_rate_halves_the_doubling_time():
    # ln2 / 2e-5 = 69314.718056 / 2 = 34657.359028 s
    params = CellFateParams(k_prolif_per_s=2e-5, k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(34657.359028, rel=1e-9)


def test_default_cells_have_doubling_time_matching_their_rate():
    params = CellFateParams()
    # default basal death is 0, so T = ln2 / k_prolif
    expected = np.log(2.0) / params.k_prolif_per_s
    assert params.doubling_time_s == pytest.approx(expected, rel=1e-9)


def test_untreated_doubling_time_ignores_drug_parameters():
    # "Untreated": drug effect settings do not enter; ln2 / 1e-5 = 69314.718056 s
    params = CellFateParams(k_prolif_per_s=1e-5,
                            k_death_basal_per_s=0.0,
                            k_maxkill_per_s=5e-4,
                            cytostatic_fraction=0.25,
                            transduction_tau=100.0)
    assert params.doubling_time_s == pytest.approx(69314.718056, rel=1e-9)


def test_non_proliferating_cells_return_none():
    # no proliferation and no death: the cells don't grow
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=0.0)
    assert params.doubling_time_s is None


def test_non_proliferating_dying_cells_return_none():
    # no proliferation, only death: the population cannot grow
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=1e-6)
    assert params.doubling_time_s is None


# NOT SETTLED: whether "untreated doubling time" includes basal death, so should it be ln2/k_prolif or ln2/(k_prolif - k_death_basal), with None when death is at least proliferation?
