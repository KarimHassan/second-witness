import numpy as np
import pytest

from filterpy.leastsq.least_squares import LeastSquaresFilter


def flat(a):
    return np.asarray(a, dtype=float).ravel()


def run(f, zs):
    for z in zs:
        result = f.update(z)
    return result


def batch_fit(zs, dt, order):
    """Least squares polynomial fit: value and derivatives at the latest time."""
    n = len(zs)
    t = (np.arange(n) - (n - 1)) * dt  # latest sample is at t = 0
    A = np.vander(t, order + 1, increasing=True)
    c = np.linalg.lstsq(A, np.asarray(zs, dtype=float), rcond=None)[0]
    factorials = np.array([1.0, 1.0, 2.0])[:order + 1]
    return c * factorials


@pytest.mark.parametrize("order", [0, 1, 2])
def test_step_counter(order):
    f = LeastSquaresFilter(dt=0.1, order=order)
    assert f.n == 0  # no calls yet
    f.update(1.0)
    assert f.n == 1  # one call
    f.update(2.0)
    assert f.n == 2  # two calls


@pytest.mark.parametrize("order", [0, 1, 2])
def test_return_value_is_same_as_x(order):
    f = LeastSquaresFilter(dt=0.1, order=order)
    for z in [1.0, 4.0, 2.0, 8.0]:
        result = f.update(z)
        np.testing.assert_array_equal(result, f.x)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_x_has_documented_shape(order):
    f = LeastSquaresFilter(dt=0.1, order=order)
    result = f.update(1.0)
    assert np.shape(result) == (order + 1, 1)  # documented (order + 1, 1)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_first_estimate_equals_first_measurement(order):
    f = LeastSquaresFilter(dt=0.25, order=order)
    result = f.update(7.0)
    # one point: the least squares value at that time is the point itself
    assert flat(result)[0] == pytest.approx(7.0)


def test_order0_is_running_mean():
    f = LeastSquaresFilter(dt=1.0, order=0)
    assert flat(f.update(2.0))[0] == pytest.approx(2.0)  # 2/1
    assert flat(f.update(4.0))[0] == pytest.approx(3.0)  # (2+4)/2
    assert flat(f.update(9.0))[0] == pytest.approx(5.0)  # (2+4+9)/3


def test_order1_hand_computed():
    f = LeastSquaresFilter(dt=0.5, order=1)
    f.update(1.0)
    # line through (0,1), (0.5,3): value 3, slope (3-1)/0.5 = 4
    np.testing.assert_allclose(flat(f.update(3.0)), [3.0, 4.0])
    # z = 1,3,2: mean 2, slope per step (2-1)/2 = 0.5, so 1.0 per second;
    # latest value 2 + 0.5*1 = 2.5
    np.testing.assert_allclose(flat(f.update(2.0)), [2.5, 1.0])
    # z = 1,3,2,6: mean 3, slope per step (-1.5-1.5+1+9)/5 = 1.4, so 2.8/s;
    # latest value 3 + 1.4*1.5 = 5.1
    np.testing.assert_allclose(flat(f.update(6.0)), [5.1, 2.8])


def test_order2_hand_computed():
    f = LeastSquaresFilter(dt=0.5, order=2)
    f.update(1.0)
    f.update(3.0)
    # exact parabola through 1,3,2. In steps u from the middle:
    # 3 + 0.5u - 1.5u^2. At u=1: value 2, slope (0.5-3)/0.5 = -5,
    # second derivative -3/0.25 = -12
    np.testing.assert_allclose(flat(f.update(2.0)), [2.0, -5.0, -12.0])
    # z = 1,3,2,6 with u = -1.5..1.5: 3 + 1.4u + 0.5(u^2 - 1.25).
    # At u=1.5: value 3+2.1+0.5 = 5.6, slope (1.4+1.5)/0.5 = 5.8,
    # second derivative 1/0.25 = 4
    np.testing.assert_allclose(flat(f.update(6.0)), [5.6, 5.8, 4.0])


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("dt", [0.1, 1.0, 2.5])
def test_matches_batch_least_squares(order, dt):
    zs = np.random.RandomState(3).normal(5.0, 2.0, size=30)
    f = LeastSquaresFilter(dt=dt, order=order)
    for i, z in enumerate(zs):
        result = f.update(z)
        if i >= order:  # at least order+1 points determine the fit
            np.testing.assert_allclose(
                flat(result), batch_fit(zs[:i + 1], dt, order),
                rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_tracks_exact_polynomial(order):
    dt = 0.2
    coeffs = [4.0, -3.0, 1.5][:order + 1]
    f = LeastSquaresFilter(dt=dt, order=order)
    for i in range(20):
        t = i * dt
        result = f.update(sum(c * t**p for p, c in enumerate(coeffs)))
    t = 19 * dt  # 3.8
    expected = {
        0: [4.0],
        1: [4.0 - 3.0 * t, -3.0],
        2: [4.0 - 3.0 * t + 1.5 * t**2, -3.0 + 3.0 * t, 3.0],
    }[order]
    np.testing.assert_allclose(flat(result), expected, rtol=1e-8)


@pytest.mark.parametrize("order, gains", [
    # weight of the newest of 4 samples in the least squares fit, dt = 0.5
    (0, [0.25]),           # 1/4
    (1, [0.7, 0.6]),       # 1/4 + 1.5*1.5/5; (1.5/5)/0.5
    (2, [0.95, 2.1, 2.0]), # .25+.45+.25; (.3+.75)/.5; .5/.25
])
def test_gains_after_four_updates(order, gains):
    f = LeastSquaresFilter(dt=0.5, order=order)
    run(f, [1.0, 3.0, 2.0, 6.0])
    np.testing.assert_allclose(flat(f.K)[:order + 1], gains)


@pytest.mark.parametrize("order, residual", [
    (0, 4.0),  # 6 - mean(1,3,2) = 6 - 2
    (1, 3.0),  # 6 - (2.5 + 1.0*0.5)
    (2, 8.0),  # 6 - (2 - 5*0.5 - 0.5*12*0.25) = 6 - (-2)
])
def test_residual(order, residual):
    f = LeastSquaresFilter(dt=0.5, order=order)
    run(f, [1.0, 3.0, 2.0, 6.0])
    assert np.asarray(f.y).item() == pytest.approx(residual)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_noise_sigma_does_not_influence_output(order):
    a = LeastSquaresFilter(dt=0.3, order=order, noise_sigma=0.0)
    b = LeastSquaresFilter(dt=0.3, order=order, noise_sigma=25.0)
    for z in [1.0, 5.0, -2.0, 7.0, 3.0]:
        np.testing.assert_allclose(a.update(z), b.update(z))


@pytest.mark.parametrize("order", [0, 1, 2])
def test_update_after_reset_matches_new_filter(order):
    used = LeastSquaresFilter(dt=0.3, order=order)
    run(used, [10.0, -4.0, 8.0, 20.0])
    used.reset()
    assert used.n == 0  # state at construction
    fresh = LeastSquaresFilter(dt=0.3, order=order)
    for z in [1.0, 5.0, -2.0, 7.0]:
        np.testing.assert_allclose(used.update(z), fresh.update(z))
    assert used.n == 4  # four calls since reset


# LOOKS WRONG: "K[1] for orders 0 and 1" should be "K[1] for orders 1 and 2", because order 0 has one gain and order 2 has three.
# LOOKS WRONG: the example reads lsq.error and lsq.derror, but the documented estimates are in lsq.x (x[0], x[1]) and no such attributes are listed.
# LOOKS WRONG: y is "difference between measurement projection of previous estimate", which should read "between the measurement and the projection of the previous estimate".

# NOT SETTLED: with fewer than order+1 measurements the derivatives are not determined by the data; what should x[1] and x[2] be during those first updates?
