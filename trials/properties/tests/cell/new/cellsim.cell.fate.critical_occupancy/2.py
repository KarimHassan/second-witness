import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams, critical_occupancy


# The documentation gives the symbols but not the constructor. These tests
# assume the fields are named k_prolif, k_death_basal, c, k_maxkill and tau.
def make_params(k_prolif, k_death_basal, c, k_maxkill, tau):
    return CellFateParams(
        k_prolif=k_prolif,
        k_death_basal=k_death_basal,
        c=c,
        k_maxkill=k_maxkill,
        tau=tau,
    )


def test_mixed_cytostatic_and_cytotoxic_value():
    p = make_params(0.04, 0.01, 0.5, 0.08, 3.0)
    # E* = (0.04 - 0.01) / (0.04*0.5 + 0.08) = 0.03 / 0.10 = 0.3
    # theta* = 0.3 / (3 * 0.7) = 1/7
    assert critical_occupancy(p) == pytest.approx(1.0 / 7.0, rel=1e-9)


def test_purely_cytotoxic_value():
    p = make_params(1.0, 0.2, 0.0, 1.6, 2.0)
    # E* = (1.0 - 0.2) / (0 + 1.6) = 0.5
    # theta* = 0.5 / (2 * 0.5) = 0.5
    assert critical_occupancy(p) == pytest.approx(0.5, rel=1e-9)


def test_cytostatic_and_cytotoxic_with_full_c_value():
    p = make_params(0.5, 0.1, 1.0, 0.3, 10.0)
    # E* = (0.5 - 0.1) / (0.5*1 + 0.3) = 0.4 / 0.8 = 0.5
    # theta* = 0.5 / (10 * 0.5) = 0.1
    assert critical_occupancy(p) == pytest.approx(0.1, rel=1e-9)


def test_purely_cytostatic_value():
    p = make_params(1.0, 0.5, 1.0, 0.0, 4.0)
    # E* = (1.0 - 0.5) / (1.0*1 + 0) = 0.5
    # theta* = 0.5 / (4 * 0.5) = 0.25
    assert critical_occupancy(p) == pytest.approx(0.25, rel=1e-9)


@pytest.mark.parametrize(
    "k_prolif,k_death,c,k_maxkill,tau",
    [
        (0.03, 0.005, 0.3, 0.05, 5.0),
        (0.7, 0.1, 0.8, 0.4, 2.5),
        (0.02, 0.001, 0.0, 0.1, 20.0),
    ],
)
def test_result_gives_zero_net_rate(k_prolif, k_death, c, k_maxkill, tau):
    theta = critical_occupancy(make_params(k_prolif, k_death, c, k_maxkill, tau))
    assert theta is not None
    # Black-Leff (Em = 1, n = 1): E = tau*theta / (1 + tau*theta)
    effect = tau * theta / (1.0 + tau * theta)
    # k_net consistent with the documented E*:
    # k_prolif*(1 - c*E) - k_death_basal - k_maxkill*E = 0
    k_net = k_prolif * (1.0 - c * effect) - k_death - k_maxkill * effect
    assert np.isclose(k_net, 0.0, rtol=0.0, atol=1e-12)


def test_inversely_proportional_to_tau():
    low = critical_occupancy(make_params(0.04, 0.01, 0.5, 0.08, 3.0))
    high = critical_occupancy(make_params(0.04, 0.01, 0.5, 0.08, 6.0))
    # theta* = E*/(tau*(1 - E*)), so doubling tau halves theta*
    assert high == pytest.approx(low / 2.0, rel=1e-9)


def test_invariant_to_rate_time_unit():
    per_hour = critical_occupancy(make_params(0.04, 0.01, 0.5, 0.08, 3.0))
    per_day = critical_occupancy(make_params(0.96, 0.24, 0.5, 1.92, 3.0))
    # all rates times 24 cancels in E*, so theta* stays 1/7
    assert per_day == pytest.approx(per_hour, rel=1e-9)


def test_none_when_required_effect_exceeds_one():
    p = make_params(1.0, 0.1, 0.2, 0.5, 3.0)
    # E* = 0.9 / (0.2 + 0.5) = 1.2857 >= 1
    assert critical_occupancy(p) is None


def test_none_when_required_effect_equals_one():
    p = make_params(1.0, 0.5, 0.0, 0.5, 3.0)
    # E* = (1.0 - 0.5) / (0 + 0.5) = 1 exactly
    assert critical_occupancy(p) is None


def test_none_when_population_is_shrinking():
    p = make_params(0.01, 0.02, 0.5, 0.08, 3.0)
    # k_prolif - k_death_basal = -0.01 < 0: not growing
    assert critical_occupancy(p) is None


def test_none_when_population_is_static():
    p = make_params(0.02, 0.02, 0.5, 0.08, 3.0)
    # k_prolif - k_death_basal = 0: not growing
    assert critical_occupancy(p) is None


def test_omitted_params_match_default_params():
    expected = critical_occupancy(CellFateParams())
    actual = critical_occupancy()
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: None is documented only for E* >= 1 or no growth, but when tau/(1+tau) < E* < 1 the formula gives theta* > 1; I would expect None, since occupancy cannot exceed 1 and the drug cannot stop these cells.
# NOT SETTLED: the CellFateParams field names are not given; are they k_prolif, k_death_basal, c, k_maxkill and tau, as these tests assume?
