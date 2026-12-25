import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams

LN2 = np.log(2.0)
DAY_S = 86400.0


@pytest.mark.parametrize("target_s", [1200.0, 3600.0, DAY_S, 10 * DAY_S])
def test_doubling_time_recovers_known_value_without_death(target_s):
    # With no death, N(t) = N0*exp(k*t), so N doubles when t = ln2/k.
    # k = ln2/target_s, therefore expected = ln2/(ln2/target_s) = target_s
    params = CellFateParams(k_prolif_per_s=LN2 / target_s, k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(target_s, rel=1e-12)


def test_doubling_time_from_explicit_rate():
    # ln2 / 1e-5 s^-1 = 0.6931471805599453 / 1e-5 = 69314.71805599453 s
    params = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0)
    assert params.doubling_time_s == pytest.approx(69314.71805599453, rel=1e-12)


def test_default_doubling_time_matches_default_proliferation_rate():
    # Default death rate is 0, so expected = ln2 / default k_prolif
    params = CellFateParams()
    assert params.doubling_time_s == pytest.approx(LN2 / params.k_prolif_per_s, rel=1e-12)


def test_non_proliferating_cells_have_no_doubling_time():
    # No proliferation and no death: the population is constant and never doubles
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=0.0)
    assert params.doubling_time_s is None


def test_dying_non_proliferating_cells_have_no_doubling_time():
    # No proliferation with death: the population only shrinks
    params = CellFateParams(k_prolif_per_s=0.0, k_death_basal_per_s=1e-6)
    assert params.doubling_time_s is None


def test_faster_proliferation_shortens_doubling_time():
    # Any definition of doubling time falls as the proliferation rate rises
    slow = CellFateParams(k_prolif_per_s=5e-6).doubling_time_s
    fast = CellFateParams(k_prolif_per_s=2e-5).doubling_time_s
    assert np.isfinite(slow) and np.isfinite(fast)
    assert 0.0 < fast < slow


def test_basal_death_never_shortens_doubling_time():
    # Gross doubling time ignores death (equal); net doubling time lengthens (greater)
    without = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=0.0).doubling_time_s
    with_death = CellFateParams(k_prolif_per_s=1e-5, k_death_basal_per_s=2e-6).doubling_time_s
    assert np.isfinite(with_death)
    assert with_death >= without * (1.0 - 1e-12)


def test_drug_response_parameters_do_not_change_untreated_doubling_time():
    # "Untreated" means drug pharmacodynamic parameters play no part
    # expected = ln2 / 1e-5 = 69314.71805599453 s
    params = CellFateParams(
        k_prolif_per_s=1e-5,
        k_death_basal_per_s=0.0,
        k_maxkill_per_s=1e-3,
        cytostatic_fraction=0.25,
        transduction_tau=5.0,
    )
    assert params.doubling_time_s == pytest.approx(69314.71805599453, rel=1e-12)

# NOT SETTLED: whether the doubling time with nonzero basal death is ln2/k_prolif or ln2/(k_prolif - k_death_basal), which also decides whether cells with death at or above proliferation give None, so should "untreated doubling time" be net of basal death?
