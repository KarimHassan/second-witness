import numpy as np
import pytest

from filterpy.gh.gh_filter import critical_damping_parameters


# Derivation from the documented method (discounted least squares):
# fit a polynomial to unit-spaced samples, weighting the squared error of the
# sample of age i by theta**i. The steady-state gain of each state is its
# response to the newest sample.
#   order 2: x(t) = a + b*t            -> g = a, h = b
#   order 3: x(t) = a + b*t + c*t^2/2  -> g = a, h = b, k = c/2
# k = c/2 follows the g-h-k form of the cited Brookner text, where the
# acceleration correction is (2k/T^2) * residual.
#
# Closed forms of these sums:
#   order 2: g = 1 - theta^2, h = (1 - theta)^2
#   order 3: g = 1 - theta^3, h = 1.5*(1 - theta)^2*(1 + theta),
#            k = 0.5*(1 - theta)^3


def discounted_least_squares_gains(theta, order, n=2000):
    age = np.arange(n, dtype=float)
    t = -age
    columns = [np.ones(n), t]
    if order == 3:
        columns.append(t**2 / 2.0)
    design = np.column_stack(columns)
    weights = theta**age
    normal = design.T @ (design * weights[:, None])
    newest = design[0] * weights[0]
    gains = np.linalg.solve(normal, newest)
    if order == 3:
        gains[2] /= 2.0
    return gains


@pytest.mark.parametrize(
    "theta, expected",
    [
        # g = 1 - 0^2 = 1;       h = (1 - 0)^2 = 1
        (0.0, (1.0, 1.0)),
        # g = 1 - 0.04 = 0.96;   h = 0.8^2 = 0.64
        (0.2, (0.96, 0.64)),
        # g = 1 - 0.09 = 0.91;   h = 0.7^2 = 0.49
        (0.3, (0.91, 0.49)),
        # g = 1 - 0.25 = 0.75;   h = 0.5^2 = 0.25
        (0.5, (0.75, 0.25)),
        # g = 1 - 0.81 = 0.19;   h = 0.1^2 = 0.01
        (0.9, (0.19, 0.01)),
        # g = 1 - 1 = 0;         h = 0^2 = 0
        (1.0, (0.0, 0.0)),
    ],
)
def test_order_2_values(theta, expected):
    result = critical_damping_parameters(theta, order=2)
    assert len(result) == 2
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "theta, expected",
    [
        # g = 1 - 0 = 1; h = 1.5*1*1 = 1.5; k = 0.5*1 = 0.5
        (0.0, (1.0, 1.5, 0.5)),
        # g = 1 - 0.008 = 0.992; h = 1.5*0.64*1.2 = 1.152; k = 0.5*0.512 = 0.256
        (0.2, (0.992, 1.152, 0.256)),
        # g = 1 - 0.125 = 0.875; h = 1.5*0.25*1.5 = 0.5625; k = 0.5*0.125 = 0.0625
        (0.5, (0.875, 0.5625, 0.0625)),
        # g = 1 - 0.729 = 0.271; h = 1.5*0.01*1.9 = 0.0285; k = 0.5*0.001 = 0.0005
        (0.9, (0.271, 0.0285, 0.0005)),
        # g = 1 - 1 = 0; h = 0; k = 0
        (1.0, (0.0, 0.0, 0.0)),
    ],
)
def test_order_3_values(theta, expected):
    result = critical_damping_parameters(theta, order=3)
    assert len(result) == 3
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_default_order_is_2():
    # g = 1 - 0.4^2 = 0.84; h = 0.6^2 = 0.36
    result = critical_damping_parameters(0.4)
    assert len(result) == 2
    np.testing.assert_allclose(result, (0.84, 0.36), rtol=1e-12)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("theta", [0.1, 0.35, 0.6, 0.8, 0.9])
def test_matches_discounted_least_squares_fit(theta, order):
    # expected values are solved numerically from the weighted normal equations
    expected = discounted_least_squares_gains(theta, order)
    result = critical_damping_parameters(theta, order=order)
    np.testing.assert_allclose(result, expected, rtol=1e-8)


# LOOKS WRONG: Returns says k is the "optimal value for g in the g-h-k filter", expected "optimal value for k", since g is already listed separately.
# LOOKS WRONG: the text says the last error is scaled by theta, but the formula theta^(t-i) gives the newest error (i = t) weight 1; the gains are unaffected because a common factor cancels.
# LOOKS WRONG: the text calls the g-h filter a fading-memory polynomial filter "of order 1" while the parameter uses order=2 for it; one is polynomial degree and the other state count, which should be stated.
