import numpy as np
import pytest

from filterpy.leastsq.least_squares import LeastSquaresFilter

RTOL = 1e-9

# Order 0: the least squares constant is the mean of all measurements.
Z0 = [2.0, 4.0, 9.0]
MEANS0 = [2.0, 3.0, 5.0]  # 2/1, (2+4)/2, (2+4+9)/3

# Order 1, dt=0.5: straight line fit to Z1 at step index k = 0..3.
# mean k = 1.5, mean z = 16/4 = 4
# Sxy = (-1.5)(-3) + (-0.5)(-1) + (0.5)(0) + (1.5)(4) = 11, Sxx = 5
# slope per step = 11/5 = 2.2
Z1 = [1.0, 3.0, 4.0, 8.0]
X1 = 7.3   # 4 + 2.2*1.5
DX1 = 4.4  # 2.2/0.5

# Order 2, dt=0.5: parabola fit to Z2 at centred index u = -2..2.
# Orthogonal polynomials: 1, u, u^2-2
# c0 = 21/5, c1 = 19/10, c2 = sum((u^2-2)z)/14 = 5/14
Z2 = [1.0, 2.0, 4.0, 5.0, 9.0]
X2 = 61.0 / 7.0      # 21/5 + (19/10)*2 + (5/14)*2
DX2 = 233.0 / 35.0   # (19/10 + 2*(5/14)*2) / 0.5
DDX2 = 20.0 / 7.0    # 2*(5/14) / 0.5^2

CASES = [
    (0, Z0, [5.0]),
    (1, Z1, [X1, DX1]),
    (2, Z2, [X2, DX2, DDX2]),
]


def run(f, zs):
    out = None
    for z in zs:
        out = f.update(z)
    return out


def check(got, expected):
    got = np.ravel(got)
    assert got.shape == (len(expected),)
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=0)


def test_order0_running_mean():
    f = LeastSquaresFilter(dt=0.5, order=0)
    for z, mean in zip(Z0, MEANS0):
        check(f.update(z), [mean])


@pytest.mark.parametrize("order, zs, expected", CASES)
def test_matches_batch_least_squares(order, zs, expected):
    f = LeastSquaresFilter(dt=0.5, order=order)
    out = run(f, zs)
    check(out, expected)
    check(f.x, expected)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_x_has_documented_shape(order):
    f = LeastSquaresFilter(dt=0.5, order=order)
    out = run(f, Z2)
    assert np.shape(out) == (order + 1, 1)
    assert np.shape(f.x) == (order + 1, 1)


def test_order1_intermediate_step():
    f = LeastSquaresFilter(dt=0.5, order=1)
    # line through [1, 3, 4]: mean = 8/3, slope per step = (4-1)/2 = 1.5
    # x = 8/3 + 1.5 = 25/6, dx = 1.5/0.5 = 3
    check(run(f, Z1[:3]), [25.0 / 6.0, 3.0])


def test_order1_exact_line():
    f = LeastSquaresFilter(dt=0.1, order=1)
    # z = 5 - 2t at t = 0, 0.1, ..., 0.9; last x = 5 - 2*0.9 = 3.2
    out = run(f, [5.0 - 2.0 * 0.1 * k for k in range(10)])
    check(out, [3.2, -2.0])


def test_order2_exact_parabola():
    f = LeastSquaresFilter(dt=0.1, order=2)
    # z = 1 + 2t + 3t^2, t_last = 0.9
    # x = 1 + 1.8 + 2.43 = 5.23, dx = 2 + 6*0.9 = 7.4, ddx = 6
    out = run(f, [1 + 2 * (0.1 * k) + 3 * (0.1 * k) ** 2 for k in range(10)])
    check(out, [5.23, 7.4, 6.0])


@pytest.mark.parametrize("order", [0, 1, 2])
def test_n_counts_updates(order):
    f = LeastSquaresFilter(dt=0.5, order=order)
    assert f.n == 0
    for i, z in enumerate(Z2, start=1):
        f.update(z)
        assert f.n == i


def test_order0_gain_and_residual():
    f = LeastSquaresFilter(dt=0.5, order=0)
    run(f, Z0)
    # K = 1/n = 1/3; y = 9 - 3 (previous mean) = 6
    np.testing.assert_allclose(np.ravel(f.K)[0], 1.0 / 3.0, rtol=RTOL)
    np.testing.assert_allclose(np.ravel(f.y), [6.0], rtol=RTOL)


def test_order1_gains_and_residual():
    f = LeastSquaresFilter(dt=0.5, order=1)
    run(f, Z1)
    # n=4: K1 = 2(2n-1)/(n(n+1)) = 14/20; K2 = 6/(n(n+1)dt) = 6/10
    np.testing.assert_allclose(np.ravel(f.K)[:2], [0.7, 0.6], rtol=RTOL)
    # y = 8 - (25/6 + 3*0.5) = 7/3
    np.testing.assert_allclose(np.ravel(f.y), [7.0 / 3.0], rtol=RTOL)


def test_order2_gains():
    f = LeastSquaresFilter(dt=0.5, order=2)
    run(f, Z2)
    # n=5, n(n+1)(n+2) = 210
    # K1 = 3(3n^2-3n+2)/210 = 186/210 = 31/35
    # K2 = 18(2n-1)/(210*0.5) = 162/105 = 54/35
    # K3 = 60/(210*0.25) = 8/7
    np.testing.assert_allclose(
        np.ravel(f.K), [31.0 / 35.0, 54.0 / 35.0, 8.0 / 7.0], rtol=RTOL)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
@pytest.mark.parametrize("order, zs, expected", CASES)
def test_scaled_measurements(scale, order, zs, expected):
    f = LeastSquaresFilter(dt=0.5, order=order)
    # the fit is linear in z, so every estimate scales with z
    out = run(f, [z * scale for z in zs])
    check(out, [e * scale for e in expected])


@pytest.mark.parametrize("tscale", [1e-12, 1e12])
@pytest.mark.parametrize("order, zs, expected", CASES)
def test_scaled_time_step(tscale, order, zs, expected):
    f = LeastSquaresFilter(dt=0.5 * tscale, order=order)
    # the i-th derivative scales as 1/dt^i
    out = run(f, zs)
    check(out, [e / tscale ** i for i, e in enumerate(expected)])


@pytest.mark.parametrize("order, zs, expected", CASES)
def test_noise_sigma_does_not_influence_output(order, zs, expected):
    f = LeastSquaresFilter(dt=0.5, order=order, noise_sigma=123.0)
    check(run(f, zs), expected)


@pytest.mark.parametrize("order, zs, expected", CASES)
def test_reset_then_reuse(order, zs, expected):
    f = LeastSquaresFilter(dt=0.5, order=order)
    run(f, [100.0, -50.0, 30.0, 7.0])
    f.reset()
    assert f.n == 0
    check(run(f, zs), expected)


def test_second_call_with_changed_measurement():
    f = LeastSquaresFilter(dt=0.5, order=0)
    check(f.update(2.0), [2.0])
    check(f.update(10.0), [6.0])  # (2+10)/2


# LOOKS WRONG: "K[1] for orders 0 and 1" is stated, I would expect "K[1] for orders 1 and 2", because an order 0 filter has only one gain and an order 2 filter has three.
# LOOKS WRONG: the example reads lsq.error and lsq.derror, I would expect lsq.x or lsq.errors(), because neither attribute is documented and the estimates are held in x.
# NOT SETTLED: with fewer than order+1 measurements the derivatives are not determined by the data; what should x contain during those first updates?
