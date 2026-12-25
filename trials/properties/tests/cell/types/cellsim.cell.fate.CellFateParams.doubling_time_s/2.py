import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams


@pytest.mark.parametrize(
    "doubling_time_s",
    [
        3600.0,    # 1 h
        86400.0,   # 24 h = 24 * 3600
        259200.0,  # 72 h = 72 * 3600
    ],
)
def test_doubling_time_inverts_proliferation_rate(doubling_time_s):
    # k = ln2 / T, so T = ln2 / k
    params = CellFateParams(
        k_prolif_per_s=np.log(2.0) / doubling_time_s,
        k_death_basal_per_s=0.0,
    )
    assert params.doubling_time_s == pytest.approx(doubling_time_s, rel=1e-12)


def test_doubling_time_from_explicit_rate():
    params = CellFateParams(k_prolif_per_s=1.0e-5, k_death_basal_per_s=0.0)
    # ln2 / 1e-5 = 0.69314718055994531 * 1e5 = 69314.718055994531 s
    assert params.doubling_time_s == pytest.approx(69314.718055994531, rel=1e-12)


def test_default_cells_doubling_time_matches_default_rate():
    params = CellFateParams()
    # default basal death is 0, so T = ln2 / default k_prolif
    expected = np.log(2.0) / params.k_prolif_per_s
    assert params.doubling_time_s == pytest.approx(expected, rel=1e-12)


def test_doubling_rate_halves_doubling_time():
    slow = CellFateParams(k_prolif_per_s=1.0e-5)
    fast = CellFateParams(k_prolif_per_s=2.0e-5)
    # T_fast / T_slow = 1e-5 / 2e-5 = 0.5
    assert fast.doubling_time_s == pytest.approx(0.5 * slow.doubling_time_s, rel=1e-12)


def test_non_proliferating_cells_return_none():
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=0.0)
    assert params.doubling_time_s is None


def test_non_proliferating_dying_cells_return_none():
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=1.0e-6)
    assert params.doubling_time_s is None


def test_drug_response_parameters_do_not_change_untreated_doubling_time():
    params = CellFateParams(
        k_prolif_per_s=1.0e-5,
        k_death_basal_per_s=0.0,
        k_maxkill_per_s=5.0e-5,
        cytostatic_fraction=0.25,
        transduction_tau=10.0,
    )
    # untreated: ln2 / 1e-5 = 69314.718055994531 s
    assert params.doubling_time_s == pytest.approx(69314.718055994531, rel=1e-12)


# NOT SETTLED: whether "untreated doubling time" includes basal death, should it be ln2 / k_prolif or ln2 / (k_prolif - k_death_basal), and in the latter case return None when basal death is at least proliferation?
