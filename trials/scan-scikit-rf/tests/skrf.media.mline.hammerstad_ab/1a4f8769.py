# These tests do NOT verify the numerical values of a or b: the documentation
# gives no formula for them. They check only the shape of the interface.
import numpy as np
import pytest

from skrf.media.mline import hammerstad_ab

# ordinary inputs: positive u, relative permittivity above 1
CASES = [(0.1, 2.2), (1.0, 4.4), (2.0, 9.8), (10.0, 12.9)]


@pytest.mark.parametrize("u, ep_r", CASES)
def test_returns_two_finite_real_parameters(u, ep_r):
    result = hammerstad_ab(u, ep_r)

    assert len(result) == 2  # "parameters", named a and b
    for value in result:
        assert np.ndim(value) == 0  # scalar inputs
        assert np.isrealobj(value)
        assert np.isfinite(value)


@pytest.mark.parametrize("u, ep_r", CASES)
def test_repeated_calls_give_same_result(u, ep_r):
    first = hammerstad_ab(u, ep_r)
    second = hammerstad_ab(u, ep_r)

    np.testing.assert_array_equal(first, second)


def test_array_inputs_match_scalar_calls():
    u = np.array([case[0] for case in CASES])
    ep_r = np.array([case[1] for case in CASES])

    a, b = hammerstad_ab(u, ep_r)
    a = np.broadcast_to(a, u.shape)
    b = np.broadcast_to(b, u.shape)

    for i, (u_i, ep_r_i) in enumerate(CASES):
        a_i, b_i = hammerstad_ab(u_i, ep_r_i)
        # expected: the scalar result for the same pair of inputs
        assert a[i] == pytest.approx(a_i, rel=1e-12)
        assert b[i] == pytest.approx(b_i, rel=1e-12)


def test_inputs_are_not_modified():
    u = np.array([0.1, 1.0, 10.0])
    ep_r = np.array([2.2, 4.4, 12.9])

    hammerstad_ab(u, ep_r)

    np.testing.assert_array_equal(u, np.array([0.1, 1.0, 10.0]))
    np.testing.assert_array_equal(ep_r, np.array([2.2, 4.4, 12.9]))


# LOOKS WRONG: the return type is stated as a single NumberLike, but I would expect a pair such as tuple[NumberLike, NumberLike], since the name "ab" and "parameters" indicate two values.

# NOT SETTLED: no formulas, edition or validity range are given for a and b, so their values are untested; which Hammerstad equations should they follow?
# NOT SETTLED: u and ep_r are not defined; is u the ratio w/h (with or without a strip thickness correction), and is ep_r the substrate's bulk relative permittivity?
