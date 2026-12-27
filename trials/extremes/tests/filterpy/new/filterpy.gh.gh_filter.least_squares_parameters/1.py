import numpy as np
import pytest

from filterpy.gh.gh_filter import least_squares_parameters


def check(n, expected_g, expected_h):
    g, h = least_squares_parameters(n)
    np.testing.assert_allclose(g, expected_g, rtol=1e-6, atol=0)
    np.testing.assert_allclose(h, expected_h, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "n, expected_g, expected_h",
    [
        # g = 2*(0+1)/(2*1) = 2/2; h = 6/(2*1) = 3
        (0, 1.0, 3.0),
        # g = 2*(2+1)/(3*2) = 6/6; h = 6/(3*2) = 1
        (1, 1.0, 1.0),
        # g = 2*(4+1)/(4*3) = 10/12; h = 6/12
        (2, 10 / 12, 0.5),
        # g = 2*(6+1)/(5*4) = 14/20; h = 6/20
        (3, 0.7, 0.3),
        # g = 2*(18+1)/(11*10) = 38/110; h = 6/110
        (9, 38 / 110, 6 / 110),
        # g = 2*(200+1)/(102*101) = 402/10302; h = 6/10302
        (100, 402 / 10302, 6 / 10302),
    ],
)
def test_documented_values(n, expected_g, expected_h):
    check(n, expected_g, expected_h)


def test_returns_pair():
    result = least_squares_parameters(4)
    assert len(result) == 2


def test_very_large_n_gives_very_small_gains():
    # n = 1e12
    # g = 2*(2e12+1)/((1e12+2)*(1e12+1)), approximately 4e-12
    # h = 6/((1e12+2)*(1e12+1)), approximately 6e-24
    check(10**12, 4e-12, 6e-24)


def test_second_call_with_different_n():
    # n=3: g = 14/20; h = 6/20
    check(3, 0.7, 0.3)
    # n=4: g = 2*9/(6*5) = 18/30; h = 6/30
    check(4, 0.6, 0.2)
    # back to n=3: same as the first call
    check(3, 0.7, 0.3)


def test_recursion_matches_batch_least_squares_line_fit():
    z = np.array([2.0, 3.5, 3.0, 6.0, 7.5, 7.0, 10.0, 11.0])
    x, dx, dt = 0.0, 0.0, 1.0

    for n, measurement in enumerate(z):
        g, h = least_squares_parameters(n)
        prediction = x + dx * dt
        residual = measurement - prediction
        x = prediction + g * residual
        dx = dx + h * residual / dt

        # a line needs at least two points
        if n >= 1:
            t = np.arange(n + 1) * dt
            slope, intercept = np.polyfit(t, z[:n + 1], 1)
            # least-squares position at the latest time and its slope
            np.testing.assert_allclose(x, intercept + slope * t[-1], rtol=1e-6)
            np.testing.assert_allclose(dx, slope, rtol=1e-6)
