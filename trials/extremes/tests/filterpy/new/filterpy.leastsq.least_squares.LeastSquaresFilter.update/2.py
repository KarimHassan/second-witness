import numpy as np
import pytest

from filterpy.leastsq.least_squares import LeastSquaresFilter


def check(got, expected, rtol=1e-9):
    np.testing.assert_allclose(np.ravel(got), expected, rtol=rtol, atol=0)


def feed(f, zs):
    out = None
    for z in zs:
        out = f.update(z)
    return out


def test_order0_is_running_mean():
    f = LeastSquaresFilter(dt=1.0, order=0)
    # means: 2/1=2, (2+4)/2=3, (2+4+9)/3=5, (2+4+9+1)/4=4
    for z, expected in zip([2.0, 4.0, 9.0, 1.0], [2.0, 3.0, 5.0, 4.0]):
        check(f.update(z), [expected])


def test_order1_matches_line_fit():
    f = LeastSquaresFilter(dt=0.5, order=1)
    f.update(1.0)
    # line through (0,1), (0.5,3): x=3, v=(3-1)/0.5=4
    check(f.update(3.0), [3.0, 4.0])
    # k=0,1,2; z=1,3,2: mean z=2, slope/step=((-1)(-1)+(1)(0))/2=0.5
    # x=2+0.5*1=2.5, v=0.5/0.5=1
    check(f.update(2.0), [2.5, 1.0])
    # k=0..3; z=1,3,2,6: mean k=1.5, mean z=3, Sxy=3+0-0.5+4.5=7, Sxx=5
    # x=3+1.4*1.5=5.1, v=1.4/0.5=2.8
    check(f.update(6.0), [5.1, 2.8])


def test_order2_recovers_exact_quadratic():
    f = LeastSquaresFilter(dt=0.1, order=2)
    # z = 1 + 2t + 3t^2, t = 0, 0.1, ..., 0.5
    zs = [1.0, 1.23, 1.52, 1.87, 2.28, 2.75]
    # at t=0.5: x=1+1+0.75=2.75, v=2+6*0.5=5, a=2*3=6
    check(feed(f, zs), [2.75, 5.0, 6.0])


def test_order2_noisy_data_matches_quadratic_fit():
    f = LeastSquaresFilter(dt=2.0, order=2)
    # k=0..3, z=0,0,0,1; orthogonal polynomials 1, 2k-3, (k-1.5)^2-1.25
    # coefficients: 1/4, 3/20, 1/4
    # x(k=3)=0.25+0.15*3+0.25*1=0.95
    # v=(0.3+0.25*2*1.5)/dt=1.05/2=0.525
    # a=(2*0.25)/dt^2=0.5/4=0.125
    check(feed(f, [0.0, 0.0, 0.0, 1.0]), [0.95, 0.525, 0.125])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_order0_scaled_measurements(scale):
    f = LeastSquaresFilter(dt=1.0, order=0)
    # mean of 2,4,9 = 5, times scale
    check(feed(f, [2 * scale, 4 * scale, 9 * scale]), [5 * scale])


@pytest.mark.parametrize("scale,T", [(1e-12, 1e12), (1e12, 1e-12)])
def test_order1_very_small_and_very_large(scale, T):
    f = LeastSquaresFilter(dt=0.5 * T, order=1)
    zs = [1 * scale, 3 * scale, 2 * scale, 6 * scale]
    # from the unscaled line fit: x=5.1*scale, v=2.8*scale/T
    check(feed(f, zs), [5.1 * scale, 2.8 * scale / T])


@pytest.mark.parametrize("scale,T", [(1e-12, 1e12), (1e12, 1e-12)])
def test_order2_very_small_and_very_large(scale, T):
    f = LeastSquaresFilter(dt=2.0 * T, order=2)
    # from the unscaled fit: x=0.95*scale, v=0.525*scale/T, a=0.125*scale/T^2
    check(feed(f, [0.0, 0.0, 0.0, scale]),
          [0.95 * scale, 0.525 * scale / T, 0.125 * scale / T**2])


def test_return_value_is_self_x():
    f = LeastSquaresFilter(dt=0.5, order=1)
    out = feed(f, [1.0, 3.0, 2.0])
    np.testing.assert_array_equal(out, f.x)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_estimate_has_documented_shape(order):
    f = LeastSquaresFilter(dt=1.0, order=order)
    out = f.update(1.0)
    # documented: np.array (order + 1, 1)
    assert out.shape == (order + 1, 1)


def test_step_counter_counts_updates():
    f = LeastSquaresFilter(dt=1.0, order=1)
    assert f.n == 0
    f.update(1.0)
    assert f.n == 1
    f.update(2.0)
    assert f.n == 2


def test_gains_order1():
    f = LeastSquaresFilter(dt=0.5, order=1)
    feed(f, [1.0, 3.0, 2.0])
    # LS gains at n=3: K0=2(2n-1)/(n(n+1))=10/12
    # K1=6/(n(n+1)dt)=6/(12*0.5)=1
    check(f.K, [10.0 / 12.0, 1.0])


def test_residual_magnitude():
    f = LeastSquaresFilter(dt=0.5, order=1)
    feed(f, [1.0, 3.0, 2.0, 6.0])
    # projection from n=3: 2.5+1.0*0.5=3; |6-3|=3
    check(np.abs(f.y), [3.0])


def test_noise_sigma_does_not_change_output():
    a = LeastSquaresFilter(dt=0.5, order=1, noise_sigma=0.0)
    b = LeastSquaresFilter(dt=0.5, order=1, noise_sigma=25.0)
    zs = [1.0, 3.0, 2.0, 6.0]
    # line fit from above: x=5.1, v=2.8
    check(feed(a, zs), [5.1, 2.8])
    check(feed(b, zs), [5.1, 2.8])


@pytest.mark.parametrize("order", [0, 1, 2])
def test_update_after_reset_matches_new_object(order):
    used = LeastSquaresFilter(dt=0.5, order=order)
    feed(used, [100.0, -50.0, 70.0, 12.0])
    used.reset()
    assert used.n == 0
    fresh = LeastSquaresFilter(dt=0.5, order=order)
    for z in [1.0, 3.0, 2.0, 6.0]:
        check(used.update(z), np.ravel(fresh.update(z)))


def test_second_update_uses_new_measurement():
    f = LeastSquaresFilter(dt=1.0, order=0)
    check(f.update(10.0), [10.0])
    # (10+20)/2=15
    check(f.update(20.0), [15.0])


# LOOKS WRONG: "K[1] for orders 0 and 1" is stated, I would expect "K[1] for orders 1 and 2", because an order 0 filter has one gain and an order 2 filter has three.
# LOOKS WRONG: the example reads lsq.error and lsq.derror, I would expect a call to lsq.errors(), because neither attribute is documented.

# NOT SETTLED: the estimate before order+1 measurements have arrived is not unique in a least squares fit; what should x' and x'' be then?
# NOT SETTLED: the sign of the residual y is not stated; is it measurement minus projection, or the reverse?
