import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams, critical_occupancy


def make(kp, kd, kmax, c, tau):
    return CellFateParams(
        k_prolif_per_s=kp,
        k_death_basal_per_s=kd,
        k_maxkill_per_s=kmax,
        cytostatic_fraction=c,
        transduction_tau=tau,
    )


def test_default_params_give_half_occupancy():
    # kp = ln2/T, kd = 0, kmax = 2*ln2/T, c = 1, tau = 1
    # E* = kp / (kp + 2*kp) = 1/3
    # theta* = (1/3) / (1 * 2/3) = 0.5
    assert critical_occupancy() == pytest.approx(0.5, rel=1e-12)


def test_explicit_none_matches_default_instance():
    # both describe the default cell, so theta* = 0.5 as above
    assert critical_occupancy(None) == pytest.approx(0.5, rel=1e-12)
    assert critical_occupancy(CellFateParams()) == pytest.approx(0.5, rel=1e-12)


def test_general_case_with_all_terms():
    # E* = (4e-5 - 1e-5) / (4e-5*0.5 + 8e-5) = 3e-5 / 1e-4 = 0.3
    # theta* = 0.3 / (2 * 0.7) = 3/14
    result = critical_occupancy(make(4e-5, 1e-5, 8e-5, 0.5, 2.0))
    assert result == pytest.approx(3.0 / 14.0, rel=1e-12)


def test_purely_cytotoxic_drug():
    # E* = (2e-5 - 0) / (2e-5*0 + 8e-5) = 0.25
    # theta* = 0.25 / (1 * 0.75) = 1/3
    result = critical_occupancy(make(2e-5, 0.0, 8e-5, 0.0, 1.0))
    assert result == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_purely_cytostatic_drug_with_basal_death():
    # E* = (5e-5 - 3e-5) / (5e-5*1 + 0) = 0.4
    # theta* = 0.4 / (4 * 0.6) = 1/6
    result = critical_occupancy(make(5e-5, 3e-5, 0.0, 1.0, 4.0))
    assert result == pytest.approx(1.0 / 6.0, rel=1e-12)


@pytest.mark.parametrize(
    "tau, expected",
    [
        # E* = 3e-5 / (3e-5 + 3e-5) = 0.5, so theta* = 0.5 / (tau*0.5) = 1/tau
        (2.0, 0.5),    # 1/2
        (10.0, 0.1),   # 1/10
        (100.0, 0.01), # 1/100
    ],
)
def test_occupancy_scales_inversely_with_tau(tau, expected):
    result = critical_occupancy(make(3e-5, 0.0, 3e-5, 1.0, tau))
    assert result == pytest.approx(expected, rel=1e-12)


def test_result_independent_of_common_rate_scaling():
    # E* is a ratio of rates, so scaling all rates by 1000 leaves it at 0.3
    # theta* = 0.3 / (2 * 0.7) = 3/14
    result = critical_occupancy(make(4e-2, 1e-2, 8e-2, 0.5, 2.0))
    assert result == pytest.approx(3.0 / 14.0, rel=1e-12)


def test_returned_occupancy_zeroes_net_growth():
    kp, kd, kmax, c, tau = 3.0e-5, 4.0e-6, 7.0e-5, 0.7, 3.0
    theta = critical_occupancy(make(kp, kd, kmax, c, tau))
    # Black-Leff: E = tau*theta / (1 + tau*theta)
    effect = tau * theta / (1.0 + tau * theta)
    # k_net = kp*(1 - c*E) - kd - kmax*E = 0 at theta*
    k_net = kp * (1.0 - c * effect) - kd - kmax * effect
    assert np.isclose(k_net, 0.0, rtol=0.0, atol=1e-17)


def test_none_when_required_effect_exceeds_one():
    # E* = 1e-5 / (0 + 5e-6) = 2 >= 1
    assert critical_occupancy(make(1e-5, 0.0, 5e-6, 0.0, 1.0)) is None


def test_none_when_required_effect_equals_one():
    # E* = 1e-5 / (1e-5*1 + 0) = 1 >= 1
    assert critical_occupancy(make(1e-5, 0.0, 0.0, 1.0, 1.0)) is None


def test_none_when_cells_are_shrinking_without_drug():
    # kp - kd = 1e-5 - 2e-5 = -1e-5 < 0, so the cells are not growing
    assert critical_occupancy(make(1e-5, 2e-5, 2e-5, 1.0, 1.0)) is None


# LOOKS WRONG: "Returns None if E* ≥ 1 (the drug can never stop these cells, at any occupancy)", I would expect the limit to be E* > τ/(1+τ), because occupancy cannot exceed 1 and so Black–Leff gives at most E = τ/(1+τ) < 1; for τ/(1+τ) < E* < 1 the closed form returns an impossible θ* > 1.
