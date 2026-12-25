import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams, critical_occupancy

# The documentation does not say which CellFateParams fields hold c and tau.
# They are therefore left at their defaults and recovered from the function's output.
#
# theta = E/(tau*(1-E)), E = (p-d)/(p*c+m), with p=k_prolif, d=k_death_basal, m=k_maxkill
# => theta = (p-d) / (tau*(p*c + m - p + d))
# => y = (p-d)/theta = tau*(m + d - p*(1-c)), which is linear in m.


def _theta(p, d, m):
    return critical_occupancy(
        CellFateParams(k_prolif=p, k_death_basal=d, k_maxkill=m)
    )


def _recover_tau_c(p=0.04, d=0.01, m1=0.1, m2=0.3):
    y1 = (p - d) / _theta(p, d, m1)
    y2 = (p - d) / _theta(p, d, m2)
    tau = (y2 - y1) / (m2 - m1)  # slope of y against m
    c = (y1 / tau - m1 - d + p) / p  # solve y1 = tau*(m1 + d - p*(1-c)) for c
    return tau, c


def _expected(p, d, m, tau, c):
    e = (p - d) / (p * c + m)  # required effect E*
    return e / (tau * (1.0 - e))  # inverted Black-Leff relation


def test_recovered_efficacy_is_positive():
    tau, _ = _recover_tau_c()
    assert np.isfinite(tau)
    assert tau > 0  # more kill capacity must lower the required occupancy


@pytest.mark.parametrize("m", [0.15, 0.5, 1.0, 5.0])
def test_values_follow_closed_form_across_maxkill(m):
    tau, c = _recover_tau_c()
    # E = (0.04-0.01)/(0.04*c+m); theta = E/(tau*(1-E))
    assert _theta(0.04, 0.01, m) == pytest.approx(
        _expected(0.04, 0.01, m, tau, c), rel=1e-8
    )


@pytest.mark.parametrize(
    "p, d, m",
    [
        (0.08, 0.01, 0.2),  # E = 0.07/(0.08*c+0.2)
        (0.03, 0.00, 0.1),  # E = 0.03/(0.03*c+0.1)
        (0.05, 0.04, 0.4),  # E = 0.01/(0.05*c+0.4)
        (1.00, 0.20, 2.0),  # E = 0.80/(1.00*c+2.0)
    ],
)
def test_values_follow_closed_form_across_growth_and_death(p, d, m):
    tau, c = _recover_tau_c()
    assert _theta(p, d, m) == pytest.approx(_expected(p, d, m, tau, c), rel=1e-8)


def test_tau_and_c_are_consistent_between_rate_settings():
    tau_a, c_a = _recover_tau_c(p=0.04, d=0.01, m1=0.1, m2=0.3)
    tau_b, c_b = _recover_tau_c(p=0.09, d=0.02, m1=0.2, m2=0.7)
    assert tau_b == pytest.approx(tau_a, rel=1e-8)
    assert c_b == pytest.approx(c_a, abs=1e-7)


def test_scaling_all_rates_leaves_occupancy_unchanged():
    # E = 10*(p-d) / (10*(p*c+m)), so the factor of 10 cancels
    assert _theta(0.4, 0.1, 2.0) == pytest.approx(_theta(0.04, 0.01, 0.2), rel=1e-10)


def test_faster_proliferation_raises_the_bar():
    # dE/dp = (m + d*c)/(p*c+m)^2 > 0 for c >= 0, and theta increases with E
    values = np.array([_theta(p, 0.01, 0.5) for p in (0.02, 0.04, 0.08)])
    _, c = _recover_tau_c()
    if c < 0:
        pytest.skip("monotonicity argument requires c >= 0")
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("p, d", [(0.01, 0.02), (0.03, 0.10)])
def test_shrinking_population_returns_none(p, d):
    # p - d < 0, so the cells are not growing
    assert _theta(p, d, 0.1) is None


def test_unstoppable_cells_return_none():
    _, c = _recover_tau_c()
    if not 0 <= c < 1 - 1e-6:
        pytest.skip("no non-negative k_maxkill gives E* > 1 for this default c")
    p = 0.04
    m = 0.5 * p * (1 - c)
    # d = 0: E = p/(p*c+m) = 1/(c + 0.5*(1-c)) = 2/(1+c) > 1
    assert _theta(p, 0.0, m) is None


def test_omitted_params_equals_default_params():
    expected = critical_occupancy(CellFateParams())
    actual = critical_occupancy()
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: None is returned only when E* >= 1, but I would expect it also when E*/(τ(1−E*)) > 1, because an occupancy above 1 cannot be reached by any drug concentration.
# LOOKS WRONG: θ* = E*/(τ(1−E*)) is described as inverting Black–Leff, but it holds only for transducer slope n = 1 and maximal effect 1; the general operational model includes n, and neither restriction is stated.
# LOOKS WRONG: None means both "the drug can never stop these cells" and "the cells are not growing", but I would expect distinct results (such as θ* = 0 for non-growing cells), because these are opposite outcomes.

# NOT SETTLED: c and τ are not defined and their CellFateParams fields are not named; which fields are they, and what range is c allowed to take?
