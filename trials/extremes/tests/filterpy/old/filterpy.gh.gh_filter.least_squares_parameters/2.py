import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter, least_squares_parameters


@pytest.mark.parametrize(
    "n, expected_g, expected_h",
    [
        # (n+2)(n+1) = 2*1 = 2; g = 2*1/2 = 1; h = 6/2 = 3
        (0, 1.0, 3.0),
        # (n+2)(n+1) = 3*2 = 6; g = 2*3/6 = 1; h = 6/6 = 1
        (1, 1.0, 1.0),
        # (n+2)(n+1) = 4*3 = 12; g = 2*5/12 = 5/6; h = 6/12 = 1/2
        (2, 5.0 / 6.0, 0.5),
        # (n+2)(n+1) = 5*4 = 20; g = 2*7/20 = 0.7; h = 6/20 = 0.3
        (3, 0.7, 0.3),
        # (n+2)(n+1) = 6*5 = 30; g = 2*9/30 = 0.6; h = 6/30 = 0.2
        (4, 0.6, 0.2),
        # (n+2)(n+1) = 11*10 = 110; g = 2*19/110 = 38/110; h = 6/110
        (9, 38.0 / 110.0, 6.0 / 110.0),
        # (n+2)(n+1) = 102*101 = 10302; g = 2*201/10302 = 402/10302; h = 6/10302
        (100, 402.0 / 10302.0, 6.0 / 10302.0),
        # (n+2)(n+1) = 1000002*1000001 = 1000003000002
        # g = 2*2000001/1000003000002 = 4000002/1000003000002; h = 6/1000003000002
        (1000000, 4000002.0 / 1000003000002.0, 6.0 / 1000003000002.0),
    ],
)
def test_values_match_documented_formulas(n, expected_g, expected_h):
    g, h = least_squares_parameters(n)
    assert g == pytest.approx(expected_g, rel=1e-12, abs=0)
    assert h == pytest.approx(expected_h, rel=1e-12, abs=0)


def test_returns_pair_of_floats():
    result = least_squares_parameters(5)
    assert len(result) == 2
    assert isinstance(result[0], float)
    assert isinstance(result[1], float)


@pytest.mark.parametrize("dt", [1.0, 0.25, 3.0])
def test_gh_recursion_reproduces_least_squares_line(dt):
    # An order 1 least-squares filter must give, at every step n >= 1, the
    # end value and slope of the straight line fitted to samples 0..n.
    z = np.array([2.0, 3.5, 3.0, 6.0, 8.5, 8.0, 11.0, 15.0, 14.5, 18.0])
    t = np.arange(len(z)) * dt
    x, dx = 0.0, 0.0

    for n, measurement in enumerate(z):
        g, h = least_squares_parameters(n)
        prediction = x + dx * dt
        residual = measurement - prediction
        dx = dx + h * residual / dt
        x = prediction + g * residual

        if n == 0:
            # g_0 = 1, so the estimate equals the first measurement, 2.0
            assert x == pytest.approx(2.0)
        else:
            # expected values: ordinary least-squares fit of z[0..n] against t
            slope, intercept = np.polyfit(t[: n + 1], z[: n + 1], 1)
            assert x == pytest.approx(intercept + slope * t[n])
            assert dx == pytest.approx(slope)


def test_documented_example_with_constant_measurement():
    lsf = GHFilter(0, 0, 1, 0, 0)
    z = 10
    for i in range(10):
        g, h = least_squares_parameters(i)
        lsf.update(z, g, h)

    # least-squares line through ten samples of 10 is value 10, slope 0
    assert lsf.x == pytest.approx(10.0)
    assert lsf.dx == pytest.approx(0.0, abs=1e-12)
