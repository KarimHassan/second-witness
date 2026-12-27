import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter


def make_filter(g, h, k, dt=1.0, x=0.0, dx=0.0, ddx=0.0):
    return GHKFilter(x=x, dx=dx, ddx=ddx, dt=dt, g=g, h=h, k=k)


def test_vrf_returns_three_values():
    result = make_filter(0.5, 0.2, 0.01).VRF()

    # documented returns: vrf_x, vrf_dx, vrf_ddx
    assert len(result) == 3


def test_vrf_scalar_state_gives_scalar_floats():
    result = make_filter(0.5, 0.2, 0.01).VRF()

    # x is a float, so each documented return of type(x) is a float
    for value in result:
        assert isinstance(value, float)


@pytest.mark.parametrize("g,h,k", [
    (0.2, 0.02, 0.001),
    (0.5, 0.2, 0.01),
    (0.8, 0.5, 0.05),
])
def test_vrf_values_are_finite_and_nonnegative(g, h, k):
    result = make_filter(g, h, k).VRF()

    # VRF = VAR(estimate) / sigma^2, and a ratio of variances cannot be < 0
    for value in result:
        assert np.isfinite(value)
        assert value >= 0.0


def test_vrf_does_not_depend_on_current_state():
    at_zero = make_filter(0.5, 0.2, 0.01).VRF()
    elsewhere = make_filter(0.5, 0.2, 0.01, x=100.0, dx=-7.0, ddx=3.0).VRF()

    # variance normalized by the noise variance does not depend on the mean state
    assert elsewhere == pytest.approx(at_zero)


@pytest.mark.parametrize("g,expected_vrf_x", [
    (0.2, 1.0 / 9.0),  # 0.2 / (2 - 0.2) = 0.2 / 1.8
    (0.5, 1.0 / 3.0),  # 0.5 / (2 - 0.5) = 0.5 / 1.5
    (0.8, 2.0 / 3.0),  # 0.8 / (2 - 0.8) = 0.8 / 1.2
    (1.0, 1.0),        # 1.0 / (2 - 1.0); the estimate is the measurement
])
def test_vrf_x_approaches_exponential_smoother_as_h_vanishes(g, expected_vrf_x):
    # With h -> 0 and k = 0: x_n = (1 - g) * x_{n-1} + g * z_n (plus a constant trend)
    # V = (1 - g)^2 * V + g^2 * sigma^2, so V / sigma^2 = g / (2 - g)
    vrf_x, _, _ = make_filter(g, 1e-6, 0.0).VRF()

    assert vrf_x == pytest.approx(expected_vrf_x, rel=1e-4)


def test_vrf_derivatives_vanish_when_their_gains_vanish():
    _, vrf_dx, vrf_ddx = make_filter(0.5, 1e-6, 0.0).VRF()

    # dx receives almost none of the noise (h -> 0), so its variance -> 0
    assert vrf_dx == pytest.approx(0.0, abs=1e-9)
    # ddx receives none of the noise (k = 0), so its variance is 0
    assert vrf_ddx == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("dt", [0.1, 2.0, 5.0])
def test_vrf_scales_with_time_step_according_to_units(dt):
    base_x, base_dx, base_ddx = make_filter(0.5, 0.2, 0.01, dt=1.0).VRF()
    vrf_x, vrf_dx, vrf_ddx = make_filter(0.5, 0.2, 0.01, dt=dt).VRF()

    # gains are dimensionless, so VAR(x)/sigma^2 is independent of dt
    assert vrf_x == pytest.approx(base_x)
    # dx is per unit time, so its variance scales as 1 / dt^2
    assert vrf_dx == pytest.approx(base_dx / dt**2)
    # ddx is per unit time squared, so its variance scales as 1 / dt^4
    assert vrf_ddx == pytest.approx(base_ddx / dt**4)


# LOOKS WRONG: VRF returns are documented as type(x), I would expect scalar factors set by the gains and dt, because an array-valued x does not by itself make the normalized variance array-valued.
# LOOKS WRONG: VRF says the values are "as given in the equations below", I would expect closed forms in g, h, k and dt, because the equations shown only define VRF as a variance ratio.
# LOOKS WRONG: the class says "If order > 0, then 0.0 is assumed for the higher order terms", I would expect no mention of order, because the constructor has no order argument and requires dx and ddx.
# LOOKS WRONG: the class says x[1] and x[2] hold the derivatives, I would expect x to hold only the tracked value, because dx and ddx are separate arguments and attributes.

# NOT SETTLED: VRF values for nonzero h and k depend on formulas and a k scaling (for example k/dt^2 or 2k/dt^2) that are not given. Which update equations and closed-form VRF expressions should the method follow?
