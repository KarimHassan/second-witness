import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter


def make_filter(g, h, k, dt=1.0, x=0.0, dx=0.0, ddx=0.0):
    return GHKFilter(x=x, dx=dx, ddx=ddx, dt=dt, g=g, h=h, k=k)


def impulse_vrf(g, h, k, dt=1.0, steps=10000):
    """
    VRF of the prediction from its definition, VAR(x_{n+1,n}) / sigma^2.

    For a linear filter driven by white measurement noise of variance sigma^2,
        VAR(prediction) = sigma^2 * sum_n p[n]^2
    where p[n] is the prediction's response to a unit impulse measurement.

    The class's own update() supplies the recursion, so no gain scaling
    convention is assumed here. y is documented as measurement - prior,
    so with z = 0 the prior is -y.
    """
    f = make_filter(g, h, k, dt=dt)
    f.update(1.0)  # unit impulse; the prior for this step is 0
    total = 0.0
    for _ in range(steps):
        f.update(0.0)
        prior = 0.0 - float(f.y)
        total += prior ** 2
    return total


# With k = 0 the acceleration estimate is never driven by the measurements,
# leaving a g-h filter. Its recursion for e = (position, velocity * dt) is
#     prior = a + b
#     a' = prior + g * (z - prior)
#     b' = b + h * (z - prior)
# Solving the stationary covariance equations for VAR(prior) / sigma^2 gives
#     (2g^2 + 2h + g*h) / (g * (4 - 2g - h))
@pytest.mark.parametrize(
    "g, h, expected",
    [
        # (2*0.25 + 0.2 + 0.05) / (0.5 * (4 - 1.0 - 0.1)) = 0.75 / 1.45
        (0.5, 0.1, 0.75 / 1.45),
        # (2*0.64 + 1.0 + 0.40) / (0.8 * (4 - 1.6 - 0.5)) = 2.68 / 1.52
        (0.8, 0.5, 2.68 / 1.52),
        # (2*0.04 + 0.04 + 0.004) / (0.2 * (4 - 0.4 - 0.02)) = 0.124 / 0.716
        (0.2, 0.02, 0.124 / 0.716),
    ],
)
def test_vrf_prediction_with_zero_k_equals_gh_value(g, h, expected):
    f = make_filter(g, h, 0.0)
    assert f.VRF_prediction() == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "g, h, k",
    [
        (0.5, 0.2, 0.02),
        (0.8, 0.5, 0.1),
        (0.5, 0.4, 0.1),
        (0.2, 0.02, 0.001),
    ],
)
def test_vrf_prediction_matches_impulse_response_of_filter(g, h, k):
    # expected = sum of squared impulse response of the prediction
    expected = impulse_vrf(g, h, k)
    f = make_filter(g, h, k)
    assert f.VRF_prediction() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dt", [0.1, 2.5])
def test_vrf_prediction_matches_impulse_response_for_other_time_steps(dt):
    # expected = sum of squared impulse response at this dt
    expected = impulse_vrf(0.5, 0.2, 0.02, dt=dt)
    f = make_filter(0.5, 0.2, 0.02, dt=dt)
    assert f.VRF_prediction() == pytest.approx(expected, rel=1e-6)


def test_vrf_prediction_matches_variance_of_simulated_noise():
    g, h, k = 0.8, 0.5, 0.1
    sigma = 3.0
    rng = np.random.default_rng(12345)
    f = make_filter(g, h, k)
    priors = []
    for z in rng.normal(0.0, sigma, 100000):
        f.update(z)
        priors.append(float(z - f.y))  # prior = measurement - residual
    # expected = VAR(prior) / sigma^2, discarding the start-up transient
    expected = np.var(priors[1000:]) / sigma ** 2
    assert f.VRF_prediction() == pytest.approx(expected, rel=0.05)


def test_vrf_prediction_does_not_depend_on_initial_state():
    # A variance ratio of a linear filter depends on the gains, not the state
    a = make_filter(0.5, 0.2, 0.02)
    b = make_filter(0.5, 0.2, 0.02, x=100.0, dx=-7.0, ddx=3.0)
    assert b.VRF_prediction() == pytest.approx(a.VRF_prediction())


def test_vrf_prediction_is_positive_for_stable_gains():
    # A variance divided by a positive variance cannot be negative
    f = make_filter(0.5, 0.2, 0.02)
    assert f.VRF_prediction() > 0.0


def test_vrf_prediction_leaves_filter_state_unchanged():
    f = make_filter(0.5, 0.2, 0.02, x=4.0, dx=2.0, ddx=1.0)
    first = f.VRF_prediction()
    second = f.VRF_prediction()
    assert second == pytest.approx(first)
    assert f.x == 4.0
    assert f.dx == 2.0
    assert f.ddx == 1.0


# LOOKS WRONG: the class says x[1] and x[2] hold the derivatives and refers to "order > 0", I would expect x to hold only the tracked value, because dx and ddx are separate parameters and there is no order parameter.
# LOOKS WRONG: batch_filter and update say they perform a "g-h filter", I would expect "g-h-k filter", because this class implements the g-h-k filter.

# NOT SETTLED: VRF_prediction gives no closed form and the class does not state how k enters the update (the tests take the recursion from update()); is it ddx += 2k*y/dt^2 as in Brookner, or another scaling?
