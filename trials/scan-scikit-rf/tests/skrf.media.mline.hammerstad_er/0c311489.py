import numpy as np
import pytest

from skrf.media.mline import hammerstad_er

# The documentation gives no formula for the value and does not define u, a or b.
# These tests check only what follows from the result being a quasi-static
# relative permittivity, and from the NumberLike signature.
# a = 1.0 and b = 0.55 are arbitrary positive inputs, not derived values.


@pytest.mark.parametrize("u", [0.1, 0.5, 1.0, 2.0, 10.0])
def test_air_dielectric_gives_unity(u):
    result = hammerstad_er(u, 1.0, 1.0, 0.55)
    # only air is present, so the relative permittivity is 1
    assert result == pytest.approx(1.0)


@pytest.mark.parametrize("u", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("ep_r", [2.2, 4.4, 9.8])
def test_result_lies_between_air_and_substrate(u, ep_r):
    result = hammerstad_er(u, ep_r, 1.0, 0.55)
    # a mixture of air (1) and substrate (ep_r) lies in [1, ep_r]
    assert np.isreal(result)
    assert 1.0 <= result <= ep_r


def test_array_u_matches_scalar_calls():
    u = np.array([0.1, 1.0, 10.0])
    result = hammerstad_er(u, 4.4, 1.0, 0.55)
    # each element must equal the scalar call with the same inputs
    expected = [hammerstad_er(float(x), 4.4, 1.0, 0.55) for x in u]
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected)


def test_array_ep_r_matches_scalar_calls():
    ep_r = np.array([2.2, 4.4, 9.8])
    result = hammerstad_er(1.0, ep_r, 1.0, 0.55)
    # each element must equal the scalar call with the same inputs
    expected = [hammerstad_er(1.0, float(e), 1.0, 0.55) for e in ep_r]
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected)


# NOT SETTLED: no formula or specific Hammerstad publication is given for the permittivity, so which expression (e.g. original or later revised fit) should the value follow?
# NOT SETTLED: u, a and b are not defined, so what does each represent (e.g. is u the strip width over substrate height, with any thickness correction) and how are a and b obtained?
