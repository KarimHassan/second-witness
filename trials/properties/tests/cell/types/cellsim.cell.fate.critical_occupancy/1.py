import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams, critical_occupancy


def _params(kp, kd, kmax, c, tau):
    return CellFateParams(
        k_prolif_per_s=kp,
        k_death_basal_per_s=kd,
        k_maxkill_per_s=kmax,
        cytostatic_fraction=c,
        transduction_tau=tau,
    )


def test_default_params_give_half_occupancy():
    # k_prolif = ln2/T, k_death = 0, k_maxkill = 2*ln2/T, c = 1, tau = 1
    # E* = (ln2/T) / (ln2/T + 2*ln2/T) = 1/3
    # theta* = (1/3) / (1 * 2/3) = 0.5
    assert critical_occupancy() == pytest.approx(0.5)


def test_none_argument_matches_default_instance():
    # both describe the same defaults, so theta* = 0.5 as computed above
    assert critical_occupancy(None) == pytest.approx(0.5)
    assert critical_occupancy(CellFateParams()) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "kp, kd, kmax, c, tau, expected",
    [
        # E* = (4-1)/(4*0.5+4) = 0.5; theta* = 0.5/(2*0.5) = 0.5
        (4.0, 1.0, 4.0, 0.5, 2.0, 0.5),
        # E* = (3-0)/(3*1+2) = 0.6; theta* = 0.6/(3*0.4) = 0.5
        (3.0, 0.0, 2.0, 1.0, 3.0, 0.5),
        # E* = (2-0.5)/(2*0+6) = 0.25; theta* = 0.25/(1*0.75) = 1/3
        (2.0, 0.5, 6.0, 0.0, 1.0, 1.0 / 3.0),
        # E* = (1-0.2)/(1*1+1) = 0.4; theta* = 0.4/(4*0.6) = 1/6
        (1.0, 0.2, 1.0, 1.0, 4.0, 1.0 / 6.0),
    ],
)
def test_closed_form_values(kp, kd, kmax, c, tau, expected):
    assert critical_occupancy(_params(kp, kd, kmax, c, tau)) == pytest.approx(expected)


def test_realistic_small_rates():
    # E* = (8e-6 - 2e-6)/(8e-6*0.5 + 2e-5) = 6e-6/2.4e-5 = 0.25
    # theta* = 0.25/(0.5*0.75) = 2/3
    result = critical_occupancy(_params(8e-6, 2e-6, 2e-5, 0.5, 0.5))
    assert result == pytest.approx(2.0 / 3.0)


def test_result_is_invariant_to_time_unit_of_rates():
    # E* is a ratio of rates, so scaling all rates by 3600 leaves theta* = 0.5
    base = critical_occupancy(_params(4.0, 1.0, 4.0, 0.5, 2.0))
    scaled = critical_occupancy(_params(14400.0, 3600.0, 14400.0, 0.5, 2.0))
    assert base == pytest.approx(0.5)
    assert scaled == pytest.approx(0.5)


def test_returned_occupancy_makes_net_rate_zero():
    kp, kd, kmax, c, tau = 5.0, 1.0, 7.0, 0.6, 3.0
    # E* = 4/(5*0.6+7) = 0.4; theta* = 0.4/(3*0.6) = 2/9
    theta = critical_occupancy(_params(kp, kd, kmax, c, tau))
    assert theta == pytest.approx(2.0 / 9.0)
    effect = tau * theta / (1.0 + tau * theta)
    # net rate implied by the stated E*: kp - kd - E*(kp*c + kmax) = 0
    assert np.isclose(kp - kd - effect * (kp * c + kmax), 0.0, atol=1e-12)


def test_higher_tau_lowers_required_occupancy():
    # E* = 3/(2+4) = 0.5, so theta* = 1/tau: tau=2 -> 0.5, tau=8 -> 0.125
    low = critical_occupancy(_params(4.0, 1.0, 4.0, 0.5, 2.0))
    high = critical_occupancy(_params(4.0, 1.0, 4.0, 0.5, 8.0))
    assert low == pytest.approx(0.5)
    assert high == pytest.approx(0.125)


def test_none_when_required_effect_exceeds_one():
    # E* = (4-0)/(4*0.25+1) = 2 >= 1
    assert critical_occupancy(_params(4.0, 0.0, 1.0, 0.25, 1.0)) is None


def test_none_when_required_effect_equals_one():
    # E* = (2-0)/(2*0.5+1) = 1 >= 1
    assert critical_occupancy(_params(2.0, 0.0, 1.0, 0.5, 1.0)) is None


def test_none_when_cells_are_shrinking():
    # k_prolif - k_death = 1 - 2 = -1 < 0, so the cells are not growing
    assert critical_occupancy(_params(1.0, 2.0, 3.0, 1.0, 1.0)) is None


# LOOKS WRONG: None is returned only when E* >= 1, but I would also expect it whenever E* > tau/(1+tau), because theta* then exceeds 1 (e.g. E*=1/3, tau=0.25 gives theta*=2) and no real occupancy can reach it.
# LOOKS WRONG: E* = (k_prolif - k_death_basal)/(k_prolif*c + k_maxkill) applies the full k_maxkill even at cytostatic_fraction c=1, whereas I would expect a kill term scaled by (1 - c), since a purely cytostatic drug should not kill.
