import numpy as np
import pytest

from cellsim.cell.fate import CellFateParams, critical_occupancy

# The documentation does not give the field names for c and tau, so they stay at
# their defaults and are recovered from the function's own outputs.
#   E* = (kp - kd) / (kp*c + kmax)
#   theta* = E* / (tau*(1 - E*))
#   => 1/theta* = tau * ((kp*c + kmax)/(kp - kd) - 1)


def _theta(k_prolif, k_death_basal, k_maxkill):
    params = CellFateParams(
        k_prolif=k_prolif,
        k_death_basal=k_death_basal,
        k_maxkill=k_maxkill,
    )
    return critical_occupancy(params)


def _recover_tau_and_c():
    # kp = 1, kd = 0.5: 1/theta = tau*(2c + 2kmax - 1)
    inv_10 = 1.0 / _theta(1.0, 0.5, 10.0)
    inv_20 = 1.0 / _theta(1.0, 0.5, 20.0)
    # inv_20 - inv_10 = tau*2*(20 - 10) = 20*tau
    tau = (inv_20 - inv_10) / 20.0
    # c = (inv_10/tau + 1)*(kp - kd)/kp - kmax/kp = (inv_10/tau + 1)*0.5 - 10
    c = (inv_10 / tau + 1.0) * 0.5 - 10.0
    return tau, c


def _expected(k_prolif, k_death_basal, k_maxkill, tau, c):
    e_star = (k_prolif - k_death_basal) / (k_prolif * c + k_maxkill)
    return e_star / (tau * (1.0 - e_star))


def test_none_argument_matches_default_params():
    # params=None stands for the default parameters
    expected = critical_occupancy(CellFateParams())
    actual = critical_occupancy()
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected, rel=1e-12)


def test_growing_cells_with_strong_drug_give_positive_occupancy():
    # E* = 0.5/(c + 10) is well below 1 for non-negative c, so theta* > 0
    theta = _theta(1.0, 0.5, 10.0)
    assert theta is not None
    assert np.isfinite(theta)
    assert theta > 0.0


def test_reciprocal_occupancy_is_linear_in_maxkill():
    # 1/theta = tau*(2c + 2kmax - 1): equal steps in kmax give equal steps
    inv = [1.0 / _theta(1.0, 0.5, k) for k in (10.0, 20.0, 30.0)]
    assert inv[2] - inv[1] == pytest.approx(inv[1] - inv[0], rel=1e-9)


@pytest.mark.parametrize(
    "k_prolif, k_death_basal, k_maxkill",
    [
        (1.0, 0.2, 5.0),   # E* = 0.8/(c + 5)
        (2.0, 0.5, 8.0),   # E* = 1.5/(2c + 8)
        (0.04, 0.01, 0.5), # E* = 0.03/(0.04c + 0.5)
        (3.0, 0.0, 12.0),  # E* = 3/(3c + 12)
    ],
)
def test_matches_closed_form_across_parameters(k_prolif, k_death_basal, k_maxkill):
    tau, c = _recover_tau_and_c()
    # theta* = E*/(tau*(1 - E*)), with E* as in the row comment
    expected = _expected(k_prolif, k_death_basal, k_maxkill, tau, c)
    actual = _theta(k_prolif, k_death_basal, k_maxkill)
    assert actual == pytest.approx(expected, rel=1e-8)


def test_scaling_all_rates_leaves_occupancy_unchanged():
    # E* = (7*1 - 7*0.2)/(7*1*c + 7*5) = 0.8/(c + 5): the factor 7 cancels
    assert _theta(7.0, 1.4, 35.0) == pytest.approx(_theta(1.0, 0.2, 5.0), rel=1e-10)


def test_shrinking_cells_return_none():
    # kp - kd = 0.2 - 0.5 = -0.3 < 0: not growing
    assert _theta(0.2, 0.5, 10.0) is None


def test_static_cells_return_none():
    # kp - kd = 0.5 - 0.5 = 0: not growing
    assert _theta(0.5, 0.5, 10.0) is None


def test_unstoppable_cells_return_none():
    _, c = _recover_tau_and_c()
    if c >= 1.0 - 1e-6:
        pytest.skip("E* > 1 is not reachable with non-negative k_maxkill at this c")
    # kp = 1, kd = 0, kmax = (1 - c)/2
    # E* = 1/(c + (1 - c)/2) = 2/(1 + c) > 1
    assert _theta(1.0, 0.0, (1.0 - c) / 2.0) is None


# LOOKS WRONG: None is returned only if E* >= 1, described as "at any occupancy"; I would expect None (or a flag) whenever theta* > 1, i.e. E* > tau/(1 + tau), because occupancy cannot exceed 1 and so such a bar can never be cleared.

# NOT SETTLED: the CellFateParams field names and allowed ranges for c and tau are not given; what are they, so the closed form can be tested with chosen values instead of values inferred from outputs?
