import numpy as np
import pytest

from filterpy.gh.gh_filter import least_squares_parameters


@pytest.mark.parametrize(
    "n, expected_g, expected_h",
    [
        (0, 1.0, 3.0),                  # g = 2*1/(2*1) = 1;      h = 6/(2*1) = 3
        (1, 1.0, 1.0),                  # g = 2*3/(3*2) = 1;      h = 6/(3*2) = 1
        (2, 5.0 / 6.0, 0.5),            # g = 2*5/(4*3) = 10/12;  h = 6/(4*3) = 1/2
        (3, 0.7, 0.3),                  # g = 2*7/(5*4) = 14/20;  h = 6/(5*4) = 6/20
        (4, 0.6, 0.2),                  # g = 2*9/(6*5) = 18/30;  h = 6/(6*5) = 6/30
        (5, 11.0 / 21.0, 1.0 / 7.0),    # g = 2*11/(7*6) = 22/42; h = 6/(7*6) = 6/42
        (10, 7.0 / 22.0, 1.0 / 22.0),   # g = 2*21/(12*11) = 42/132; h = 6/132
        (98, 197.0 / 4950.0, 1.0 / 1650.0),  # g = 2*197/(100*99); h = 6/9900
    ],
)
def test_documented_values(n, expected_g, expected_h):
    g, h = least_squares_parameters(n)
    assert g == pytest.approx(expected_g, rel=1e-12)
    assert h == pytest.approx(expected_h, rel=1e-12)


def test_returns_pair_of_floats():
    result = least_squares_parameters(3)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert all(isinstance(value, float) for value in result)


def test_large_n():
    n = 1_000_000
    g, h = least_squares_parameters(n)
    # g = 2*(2*1000000 + 1) / (1000002 * 1000001)
    assert g == pytest.approx(4_000_002 / (1_000_002 * 1_000_001), rel=1e-12)
    # h = 6 / (1000002 * 1000001)
    assert h == pytest.approx(6 / (1_000_002 * 1_000_001), rel=1e-12)


def test_matches_formulas_over_range():
    for n in range(200):
        g, h = least_squares_parameters(n)
        # g = 2(2n+1) / ((n+2)(n+1))
        assert g == pytest.approx(2 * (2 * n + 1) / ((n + 2) * (n + 1)), rel=1e-12)
        # h = 6 / ((n+2)(n+1))
        assert h == pytest.approx(6 / ((n + 2) * (n + 1)), rel=1e-12)


@pytest.mark.parametrize("dt", [1.0, 0.25, 3.0])
def test_gh_recursion_reproduces_least_squares_line(dt):
    z = np.array([2.0, 5.0, 4.0, 9.0, 8.0, 13.0, 12.0, 18.0, 17.0, 21.0])
    t = dt * np.arange(len(z))
    x, dx = 0.0, 0.0

    for n, measurement in enumerate(z):
        g, h = least_squares_parameters(n)
        prediction = x + dx * dt
        residual = measurement - prediction
        x = prediction + g * residual
        dx = dx + h * residual / dt

        # A line needs two points, so compare from the second measurement on.
        if n >= 1:
            # expected: ordinary least-squares line through z[0..n]
            slope, intercept = np.polyfit(t[: n + 1], z[: n + 1], 1)
            assert x == pytest.approx(intercept + slope * t[n], rel=1e-9)
            assert dx == pytest.approx(slope, rel=1e-9)
