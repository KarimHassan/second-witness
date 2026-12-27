import numpy as np
import pytest

from filterpy.gh.gh_filter import critical_damping_parameters


# Expected values follow from the documented criterion: a least-squares
# polynomial fit in which an error of age n is weighted by theta**n.
# The steady-state gains on the newest residual (dt = 1) are
#   order 2: g = 1 - theta**2, h = (1 - theta)**2
#   order 3: g = 1 - theta**3, h = 1.5*(1 - theta)**2*(1 + theta),
#            k = 0.5*(1 - theta)**3   (Brookner's k: acceleration gain is 2k)


@pytest.mark.parametrize("theta, g, h", [
    (0.0, 1.00, 1.00),  # 1-0 = 1;      (1-0)^2 = 1
    (0.3, 0.91, 0.49),  # 1-0.09 = 0.91; 0.7^2 = 0.49
    (0.5, 0.75, 0.25),  # 1-0.25 = 0.75; 0.5^2 = 0.25
    (0.8, 0.36, 0.04),  # 1-0.64 = 0.36; 0.2^2 = 0.04
    (1.0, 0.00, 0.00),  # 1-1 = 0;       0^2 = 0
])
def test_order_2_values(theta, g, h):
    result = critical_damping_parameters(theta, order=2)
    assert len(result) == 2
    np.testing.assert_allclose(result, (g, h), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("theta, g, h, k", [
    # 1-0 = 1; 1.5*1*1 = 1.5; 0.5*1 = 0.5
    (0.0, 1.000, 1.5000, 0.5000),
    # 1-0.027 = 0.973; 1.5*0.49*1.3 = 0.9555; 0.5*0.343 = 0.1715
    (0.3, 0.973, 0.9555, 0.1715),
    # 1-0.125 = 0.875; 1.5*0.25*1.5 = 0.5625; 0.5*0.125 = 0.0625
    (0.5, 0.875, 0.5625, 0.0625),
    # 1-0.512 = 0.488; 1.5*0.04*1.8 = 0.108; 0.5*0.008 = 0.004
    (0.8, 0.488, 0.1080, 0.0040),
    # 1-1 = 0; 1.5*0*2 = 0; 0.5*0 = 0
    (1.0, 0.000, 0.0000, 0.0000),
])
def test_order_3_values(theta, g, h, k):
    result = critical_damping_parameters(theta, order=3)
    assert len(result) == 3
    np.testing.assert_allclose(result, (g, h, k), rtol=1e-12, atol=1e-12)


def test_default_order_is_2():
    # theta = 0.5: g = 1-0.25 = 0.75; h = 0.5^2 = 0.25
    result = critical_damping_parameters(0.5)
    assert len(result) == 2
    np.testing.assert_allclose(result, (0.75, 0.25))


def _discounted_least_squares_gains(theta, terms, samples=400):
    # State at the newest time: position, velocity, (acceleration).
    age = np.arange(samples, dtype=float)
    columns = [np.ones(samples), -age, 0.5 * age**2][:terms]
    design = np.column_stack(columns)
    root_weight = np.sqrt(theta**age)
    newest = np.zeros(samples)
    newest[0] = 1.0  # response to a unit residual on the newest sample
    gains, *_ = np.linalg.lstsq(design * root_weight[:, None],
                                newest * root_weight, rcond=None)
    return gains


@pytest.mark.parametrize("theta", [0.2, 0.5, 0.8])
def test_order_2_matches_discounted_least_squares(theta):
    g, h = critical_damping_parameters(theta, order=2)
    expected = _discounted_least_squares_gains(theta, 2)  # [g, h]
    np.testing.assert_allclose((g, h), expected, rtol=1e-8)


@pytest.mark.parametrize("theta", [0.2, 0.5, 0.8])
def test_order_3_matches_discounted_least_squares(theta):
    g, h, k = critical_damping_parameters(theta, order=3)
    expected = _discounted_least_squares_gains(theta, 3)  # [g, h, 2k]
    np.testing.assert_allclose((g, h, 2 * k), expected, rtol=1e-8)


# LOOKS WRONG: "the last error is scaled by theta, the next to last by theta squared", I would expect the last error scaled by 1 and the next to last by theta, because the stated weight theta^(t-i) equals theta^0 at i = t.
# LOOKS WRONG: k is described as the "optimal value for g in the g-h-k filter", I would expect "optimal value for k", because g is already listed separately.
