import numpy as np
import pytest

from filterpy.gh.gh_filter import least_squares_parameters


def check(n, expected_g, expected_h):
    g, h = least_squares_parameters(n)
    np.testing.assert_allclose(g, expected_g, rtol=1e-6)
    np.testing.assert_allclose(h, expected_h, rtol=1e-6)


@pytest.mark.parametrize(
    "n, expected_g, expected_h",
    [
        # g = 2*(0+1)/(2*1) = 1;  h = 6/(2*1) = 3
        (0, 1.0, 3.0),
        # g = 2*(2+1)/(3*2) = 1;  h = 6/(3*2) = 1
        (1, 1.0, 1.0),
        # g = 2*(4+1)/(4*3) = 10/12;  h = 6/(4*3) = 0.5
        (2, 10.0 / 12.0, 0.5),
        # g = 2*(6+1)/(5*4) = 14/20;  h = 6/(5*4) = 0.3
        (3, 0.7, 0.3),
        # g = 2*(8+1)/(6*5) = 18/30;  h = 6/(6*5) = 0.2
        (4, 0.6, 0.2),
        # g = 2*(18+1)/(11*10) = 38/110;  h = 6/(11*10) = 6/110
        (9, 38.0 / 110.0, 6.0 / 110.0),
    ],
)
def test_values_match_documented_formulas(n, expected_g, expected_h):
    check(n, expected_g, expected_h)


def test_returns_pair_of_floats():
    result = least_squares_parameters(5)
    assert len(result) == 2
    g, h = result
    assert isinstance(g, float)
    assert isinstance(h, float)


def test_large_n_gives_small_parameters():
    # (n+2)(n+1) = 1000002 * 1000001 = 1000003000002
    # g = 2*(2000000+1)/1000003000002 = 4000002/1000003000002
    # h = 6/1000003000002
    check(10**6, 4000002.0 / 1000003000002.0, 6.0 / 1000003000002.0)


def test_very_large_n_gives_very_small_parameters():
    # n = 1e12: the lower-order terms are about 1e-12 relative
    # g = 2*(2e12+1)/((1e12+2)*(1e12+1)) ~= 4e12/1e24 = 4e-12
    # h = 6/((1e12+2)*(1e12+1)) ~= 6/1e24 = 6e-24
    check(10**12, 4e-12, 6e-24)


def test_second_call_with_different_n_is_independent():
    # n=2: g = 10/12, h = 6/12
    check(2, 10.0 / 12.0, 0.5)
    # n=9: g = 38/110, h = 6/110
    check(9, 38.0 / 110.0, 6.0 / 110.0)
    # back to n=2: same as the first call
    check(2, 10.0 / 12.0, 0.5)


def test_sequential_calls_follow_formulas():
    for n in range(10):
        # g = 2*(2n+1)/((n+2)*(n+1));  h = 6/((n+2)*(n+1))
        denominator = float((n + 2) * (n + 1))
        check(n, 2.0 * (2 * n + 1) / denominator, 6.0 / denominator)
