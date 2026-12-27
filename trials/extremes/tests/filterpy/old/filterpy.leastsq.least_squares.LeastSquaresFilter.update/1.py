import numpy as np
import pytest

from filterpy.leastsq.least_squares import LeastSquaresFilter


def flat(a):
    return np.asarray(a, dtype=float).reshape(-1)


def feed(lsq, zs):
    for z in zs:
        lsq.update(z)
    return lsq


@pytest.mark.parametrize("order", [0, 1, 2])
def test_n_is_zero_before_first_update_and_counts_updates(order):
    lsq = LeastSquaresFilter(dt=0.5, order=order)
    assert lsq.n == 0  # no calls yet
    for expected_n, z in enumerate([1.0, 3.0, 4.0, 8.0], start=1):
        lsq.update(z)
        assert lsq.n == expected_n  # one step per call


@pytest.mark.parametrize("order", [0, 1, 2])
def test_x_has_documented_shape(order):
    lsq = LeastSquaresFilter(dt=0.5, order=order)
    feed(lsq, [1.0, 3.0, 4.0, 8.0])
    assert np.shape(lsq.x) == (order + 1, 1)  # documented (order + 1, 1)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_update_returns_current_estimate(order):
    lsq = LeastSquaresFilter(dt=0.5, order=order)
    for z in [1.0, 3.0, 4.0, 8.0]:
        result = lsq.update(z)
        np.testing.assert_allclose(flat(result), flat(lsq.x))  # same as self.x


def test_order0_is_running_mean():
    lsq = LeastSquaresFilter(dt=0.1, order=0)
    # means: 2/1=2, (2+4)/2=3, (2+4+9)/3=5, (2+4+9+1)/4=4
    for z, expected in zip([2.0, 4.0, 9.0, 1.0], [2.0, 3.0, 5.0, 4.0]):
        np.testing.assert_allclose(flat(lsq.update(z)), [expected])


def test_order0_residual_and_gain():
    lsq = feed(LeastSquaresFilter(dt=0.1, order=0), [2.0, 4.0, 9.0, 1.0])
    # previous estimate (2+4+9)/3 = 5; residual 1 - 5 = -4
    np.testing.assert_allclose(flat(lsq.y), [-4.0])
    # new estimate 4 = 5 + K*(-4), so K = 1/4
    np.testing.assert_allclose(flat(lsq.K)[0], 0.25)


def test_order1_estimates_match_least_squares_line():
    lsq = LeastSquaresFilter(dt=0.5, order=1)
    lsq.update(1.0)

    # two points (0,1), (0.5,3): x=3, slope=(3-1)/0.5=4
    np.testing.assert_allclose(flat(lsq.update(3.0)), [3.0, 4.0])

    # t=0,.5,1; z=1,3,4; mean t=.5, mean z=8/3
    # slope=(-.5*1 + .5*4)/.5=3; x(1)=8/3+3*.5=25/6
    np.testing.assert_allclose(flat(lsq.update(4.0)), [25 / 6, 3.0])

    # t=0,.5,1,1.5; z=1,3,4,8; mean t=.75, mean z=4
    # Stt=1.25; Stz=-.75-.75+1+6=5.5; slope=4.4; x(1.5)=4+4.4*.75=7.3
    np.testing.assert_allclose(flat(lsq.update(8.0)), [7.3, 4.4])


def test_order1_residual_and_gains():
    lsq = feed(LeastSquaresFilter(dt=0.5, order=1), [1.0, 3.0, 4.0, 8.0])
    # projection = 25/6 + 3*.5 = 17/3; residual = 8 - 17/3 = 7/3
    np.testing.assert_allclose(flat(lsq.y), [7 / 3])
    # K0=(7.3-17/3)/(7/3)=0.7; K1=(4.4-3)/(7/3)=0.6
    np.testing.assert_allclose(flat(lsq.K)[:2], [0.7, 0.6])


def test_order2_estimates_match_least_squares_parabola():
    lsq = LeastSquaresFilter(dt=0.5, order=2)
    lsq.update(1.0)
    lsq.update(2.0)

    # through (0,1), (.5,2), (1,5): 1+0t+4t^2
    # at t=1: x=5, x'=8, x''=8
    np.testing.assert_allclose(flat(lsq.update(5.0)), [5.0, 8.0, 8.0])

    # u=k-1.5; z=1,2,5,12; fit a0 + a1*u + a2*(u^2-1.25)
    # a0=20/4=5; a1=18/5=3.6; a2=(1-2-5+12)/4=1.5
    # at u=1.5: x=5+5.4+1.5=11.9; x'=(3.6+4.5)/.5=16.2; x''=3/.25=12
    np.testing.assert_allclose(flat(lsq.update(12.0)), [11.9, 16.2, 12.0])


def test_order2_residual_and_gains():
    lsq = feed(LeastSquaresFilter(dt=0.5, order=2), [1.0, 2.0, 5.0, 12.0])
    # projection = 5 + 8*.5 + .5*8*.25 = 10; residual = 12 - 10 = 2
    np.testing.assert_allclose(flat(lsq.y), [2.0])
    # K0=(11.9-10)/2=.95
    # K1=(16.2-(8+8*.5))/2=2.1
    # K2=(12-8)/2=2
    np.testing.assert_allclose(flat(lsq.K)[:3], [0.95, 2.1, 2.0])


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("dt", [0.1, 1.0, 3.0])
def test_matches_batch_least_squares_on_noisy_data(order, dt):
    rng = np.random.default_rng(1234)
    zs = rng.normal(5.0, 3.0, size=30)
    lsq = LeastSquaresFilter(dt=dt, order=order)
    for i, z in enumerate(zs):
        lsq.update(z)
        if i < order:
            continue  # fewer points than unknowns
        # fit all data so far, with time measured from the newest sample,
        # so coefficient c_k gives derivative k! * c_k at the current time
        t = (np.arange(i + 1) - i) * dt
        A = np.vander(t, order + 1, increasing=True)
        c = np.linalg.lstsq(A, zs[:i + 1], rcond=None)[0]
        expected = c * np.array([1.0, 1.0, 2.0])[:order + 1]
        np.testing.assert_allclose(flat(lsq.x), expected, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_tracks_exact_polynomial(order):
    dt = 0.2
    coeffs = [3.0, -2.0, 0.5][:order + 1]
    lsq = LeastSquaresFilter(dt=dt, order=order)
    for k in range(20):
        t = k * dt
        lsq.update(sum(c * t**p for p, c in enumerate(coeffs)))
    t = 19 * dt  # = 3.8
    expected = {
        0: [3.0],
        1: [3.0 - 2.0 * t, -2.0],
        2: [3.0 - 2.0 * t + 0.5 * t**2, -2.0 + t, 1.0],
    }[order]
    np.testing.assert_allclose(flat(lsq.x), expected, atol=1e-8)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_noise_sigma_does_not_influence_output(order):
    a = LeastSquaresFilter(dt=0.5, order=order)
    b = LeastSquaresFilter(dt=0.5, order=order, noise_sigma=23.0)
    for z in [1.0, 3.0, 4.0, 8.0, -2.0]:
        np.testing.assert_allclose(flat(a.update(z)), flat(b.update(z)))


@pytest.mark.parametrize("order", [0, 1, 2])
def test_reset_restores_constructed_state(order):
    used = feed(LeastSquaresFilter(dt=0.5, order=order), [10.0, -3.0, 7.0, 2.0])
    used.reset()
    fresh = LeastSquaresFilter(dt=0.5, order=order)
    assert used.n == 0
    np.testing.assert_allclose(flat(used.x), flat(fresh.x))
    for z in [1.0, 3.0, 4.0, 8.0]:
        np.testing.assert_allclose(flat(used.update(z)), flat(fresh.update(z)))


@pytest.mark.parametrize("order", [0, 1, 2])
def test_errors_returns_a_result(order):
    lsq = LeastSquaresFilter(dt=0.5, order=order, noise_sigma=2.0)
    feed(lsq, [1.0, 3.0, 4.0, 8.0, 9.0])
    assert lsq.errors() is not None  # documented as returning values


# LOOKS WRONG: "K[1] for orders 0 and 1", expected "orders 1 and 2", since an order 0 filter has one gain and an order 2 filter needs a second gain for x'
# LOOKS WRONG: the example reads lsq.error and lsq.derror, expected lsq.x or lsq.errors(), since no error or derror attribute is documented
# LOOKS WRONG: the errors() description stops at "standard deviation of the", expected a complete sentence saying what is returned
# NOT SETTLED: errors() gives no formula or return layout; what exactly are the "error" and "standard deviation", in what order and shape, and by which equations?
# NOT SETTLED: with fewer than order + 1 measurements the least squares fit is not unique; what should x contain during those first updates?
