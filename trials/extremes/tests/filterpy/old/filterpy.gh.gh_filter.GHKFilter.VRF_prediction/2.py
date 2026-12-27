import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter


def _make(g, h, k, dt=1.0, x=0.0, dx=0.0, ddx=0.0):
    return GHKFilter(x=x, dx=dx, ddx=ddx, dt=dt, g=g, h=h, k=k)


def _vrf_from_definition(g, h, k, dt=1.0, steps=5000):
    """
    VRF = VAR(x_prediction) / sigma^2, from the documented definition.

    The filter is linear with constant gains. For white measurement noise of
    variance sigma^2, VAR(x_prediction) = sigma^2 * sum(w_i^2), where w_i is
    the response of x_prediction to a single unit measurement. The response is
    taken from the filter's own update(), starting at zero state. Summing over
    all steps gives the same result for either time indexing of x_prediction.
    """
    f = _make(g, h, k, dt=dt)
    response = []
    for n in range(steps):
        f.update(1.0 if n == 0 else 0.0)
        response.append(float(f.x_prediction))
    response = np.array(response)

    # the response must have died out, otherwise the sum is incomplete
    assert np.max(np.abs(response[-100:])) < 1e-10
    return float(np.sum(response ** 2))


@pytest.mark.parametrize("dt", [0.1, 1.0, 5.0])
def test_vrf_prediction_deadbeat_gh_case(dt):
    # g=1, h=1, k=0: the prediction is the line through the last two points,
    #   x_pred = 2*z_n - z_(n-1)
    # VRF = 2^2 + (-1)^2 = 5, for any dt
    f = _make(g=1.0, h=1.0, k=0.0, dt=dt)
    assert f.VRF_prediction() == pytest.approx(5.0)


@pytest.mark.parametrize("g, h", [
    (0.5, 0.2),
    (0.8, 0.5),
    (0.2, 0.02),
    (1.2, 0.6),
])
def test_vrf_prediction_matches_definition_when_k_is_zero(g, h):
    # expected = sum of squared responses of x_prediction to a unit impulse
    expected = _vrf_from_definition(g, h, 0.0)
    assert _make(g, h, 0.0).VRF_prediction() == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("g, h, k", [
    (0.5, 0.2, 0.02),
    (0.8, 0.5, 0.1),
    (0.3, 0.05, 0.004),
    (0.5, 0.4, 0.1),
    (0.9, 0.6, 0.15),
])
def test_vrf_prediction_matches_definition_for_ghk_gains(g, h, k):
    # expected = sum of squared responses of x_prediction to a unit impulse
    expected = _vrf_from_definition(g, h, k)
    assert _make(g, h, k).VRF_prediction() == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("dt", [0.1, 2.5])
def test_vrf_prediction_matches_definition_for_non_unit_dt(dt):
    # expected = impulse-response sum of squares, run with the same dt
    expected = _vrf_from_definition(0.5, 0.2, 0.02, dt=dt)
    f = _make(0.5, 0.2, 0.02, dt=dt)
    assert f.VRF_prediction() == pytest.approx(expected, rel=1e-8)


def test_vrf_prediction_does_not_depend_on_filter_state():
    # VAR / sigma^2 depends on how measurements are weighted, not on the
    # initial state, so both filters must give the same ratio
    zero_state = _make(0.5, 0.2, 0.02)
    other_state = _make(0.5, 0.2, 0.02, x=100.0, dx=-7.0, ddx=3.0)
    assert other_state.VRF_prediction() == pytest.approx(
        zero_state.VRF_prediction())


def test_vrf_prediction_with_array_state():
    # deadbeat g-h case: VRF = 2^2 + (-1)^2 = 5 for each tracked component
    f = _make(1.0, 1.0, 0.0,
              x=np.array([1.0, 2.0]),
              dx=np.array([0.0, 0.0]),
              ddx=np.array([0.0, 0.0]))
    np.testing.assert_allclose(f.VRF_prediction(), 5.0)


# LOOKS WRONG: the class text describes x[0], x[1], x[2] as value and derivatives, but dx and ddx are separate parameters and attributes; I would expect x to hold only the tracked value, since the two descriptions conflict.
# NOT SETTLED: neither a formula for VRF_prediction in g, h, k nor the update equations are given (for example, whether the acceleration gain is k/dt^2 or 2k/dt^2), so these tests check consistency with update(); which equations and formula are intended?
