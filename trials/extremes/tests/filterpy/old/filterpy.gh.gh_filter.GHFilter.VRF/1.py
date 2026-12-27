import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# Definition used (from the VRF docstring):
#   VRF(x)  = VAR(x_{n,n})  / sigma^2
#   VRF(dx) = VAR(dx_{n,n}) / sigma^2
# sigma^2 is the variance of white measurement noise, and VAR is the
# steady-state (n -> infinity) variance of the filter estimate.
#
# The g-h recursion, which reproduces the class docstring examples, is
#   x_pred = x + dx*T
#   x      = x_pred + g*(z - x_pred)
#   dx     = dx + (h/T)*(z - x_pred)
# so s = [x, dx] obeys s' = A s + B z, with
#   A = [[1-g, (1-g)*T], [-h/T, 1-h]],  B = [g, h/T]
# The normalized steady-state covariance P therefore solves P = A P A' + B B'.
# Writing P = [[a, b], [b, c]], the expected values below are its a and c.


def make_filter(g, h, dt, x=0.0, dx=0.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def test_vrf_returns_two_values():
    result = make_filter(0.8, 0.2, 1.0).VRF()
    assert len(result) == 2


def test_vrf_g08_h02_unit_step():
    # A = [[.2, .2], [-.2, .8]], B = [.8, .2]
    # solution: a = 15/22, b = 3.5/22, c = 1/22
    # check a: .04*15/22 + .08*3.5/22 + .04*1/22 + .64 = 15/22
    # check c: .04*15/22 - .32*3.5/22 + .64*1/22 + .04 = 1/22
    vrf_x, vrf_dx = make_filter(0.8, 0.2, 1.0).VRF()
    assert vrf_x == pytest.approx(15 / 22)
    assert vrf_dx == pytest.approx(1 / 22)


def test_vrf_g05_h01_unit_step():
    # A = [[.5, .5], [-.1, .9]], B = [.5, .1]
    # solution: a = 11/29 = 55/145, b = 8/145, c = 2/145
    # check a: (.25*55 + .5*8 + .25*2)/145 + .25 = 18.25/145 + 36.25/145 = 54.5/145
    #          (exact b = 8.5/145: .25*55 + .5*8.5 + .25*2 = 18.5; 18.5 + 36.25 = 54.75)
    # closed form of the solution:
    #   a = (2g^2 + h(2-3g)) / (g(4-2g-h)) = (.5 + .05) / (.5*2.9) = 11/29
    #   c = 2h^2 / (g T^2 (4-2g-h))        = .02 / (.5*2.9)       = 2/145
    vrf_x, vrf_dx = make_filter(0.5, 0.1, 1.0).VRF()
    assert vrf_x == pytest.approx(11 / 29)
    assert vrf_dx == pytest.approx(2 / 145)


def test_vrf_g_one_passes_measurement_noise_to_x():
    # g = 1 gives x_{n,n} = z_n, so VAR(x) / sigma^2 = 1
    # c = 2h^2 / (g(4-2g-h)) = 2*.25 / (1*1.5) = 1/3
    vrf_x, vrf_dx = make_filter(1.0, 0.5, 1.0).VRF()
    assert vrf_x == pytest.approx(1.0)
    assert vrf_dx == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "dt, expected_dx",
    [
        (0.5, 2 / 11),  # (1/22) / 0.5^2 = 4/22 = 2/11
        (2.0, 1 / 88),  # (1/22) / 2^2 = 1/88
        (10.0, 1 / 2200),  # (1/22) / 10^2 = 1/2200
    ],
)
def test_vrf_time_step_scaling(dt, expected_dx):
    vrf_x, vrf_dx = make_filter(0.8, 0.2, dt).VRF()
    # position variance does not depend on the time step: 15/22
    assert vrf_x == pytest.approx(15 / 22)
    # derivative is per unit time, so its variance scales as 1/dt^2
    assert vrf_dx == pytest.approx(expected_dx)


@pytest.mark.parametrize(
    "g, h, dt",
    [
        (0.2, 0.02, 1.0),
        (0.6, 0.3, 0.1),
        (0.9, 0.8, 3.0),
        (1.2, 0.4, 1.0),
    ],
)
def test_vrf_matches_sum_of_squared_impulse_response(g, h, dt):
    # For white noise, VAR(output)/sigma^2 = sum of squared impulse response.
    x, dx = 0.0, 0.0
    sum_x, sum_dx = 0.0, 0.0
    for n in range(5000):
        z = 1.0 if n == 0 else 0.0
        x_pred = x + dx * dt
        residual = z - x_pred
        x = x_pred + g * residual
        dx = dx + h * residual / dt
        sum_x += x * x
        sum_dx += dx * dx

    vrf_x, vrf_dx = make_filter(g, h, dt).VRF()
    assert vrf_x == pytest.approx(sum_x, rel=1e-8)
    assert vrf_dx == pytest.approx(sum_dx, rel=1e-8)


def test_vrf_independent_of_initial_state():
    # the variance ratio depends on the gains and time step, not on x or dx
    vrf_x, vrf_dx = make_filter(0.8, 0.2, 1.0, x=100.0, dx=-7.0).VRF()
    assert vrf_x == pytest.approx(15 / 22)
    assert vrf_dx == pytest.approx(1 / 22)


def test_vrf_unchanged_by_measurements():
    f = make_filter(0.8, 0.2, 1.0)
    for z in np.array([1.0, 5.0, -3.0]):
        f.update(z)
    vrf_x, vrf_dx = f.VRF()
    assert vrf_x == pytest.approx(15 / 22)
    assert vrf_dx == pytest.approx(1 / 22)


def test_vrf_does_not_modify_filter_state():
    f = make_filter(0.8, 0.2, 1.0, x=3.0, dx=2.0)
    f.VRF()
    assert f.x == 3.0
    assert f.dx == 2.0


# LOOKS WRONG: VRF docs mention ddx and give VRF(ddx), I would expect only x and dx, because a g-h filter has no second derivative and only vrf_x and vrf_dx are listed as returns.
# LOOKS WRONG: class docs describe x[1], x[2] and "order > 0" for order 1 and 2 filters, I would expect x and dx only, because GHFilter takes no order argument and holds dx separately.
# LOOKS WRONG: the example "f.update(array([2,4])" is stated as runnable, I would expect "f.update(array([2,4]))", because a closing parenthesis is missing.
