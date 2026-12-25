import numpy as np
import pytest

from skrf.network import Network, stdev


def make_network(s):
    s = np.asarray(s, dtype=complex)
    f = np.arange(1, s.shape[0] + 1) * 1e9
    return Network(f=f, s=s.copy(), z0=50, f_unit="Hz")


def one_port(value):
    return make_network([[[value]]])


def assert_is_std(result, sum_sq, n):
    # The documentation does not say whether the divisor is n or n - 1,
    # so either is accepted, but it must be the same for every element.
    result = np.asarray(result)
    sum_sq = np.asarray(sum_sq, dtype=float)
    assert result.shape == sum_sq.shape
    population = np.sqrt(sum_sq / n)
    sample = np.sqrt(sum_sq / (n - 1))
    assert (
        np.allclose(result, population, rtol=1e-10, atol=1e-12)
        or np.allclose(result, sample, rtol=1e-10, atol=1e-12)
    ), f"got {result}, expected {population} or {sample}"


def random_s(seed, shape=(4, 2, 2)):
    rng = np.random.default_rng(seed)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def test_returns_real_nonnegative_ndarray_with_s_shape():
    result = stdev([make_network(random_s(i)) for i in range(3)])
    assert isinstance(result, np.ndarray)
    assert result.shape == (4, 2, 2)  # (frequencies, ports, ports)
    assert np.allclose(np.imag(result), 0)
    assert np.all(np.real(result) >= 0)


def test_two_real_values():
    result = stdev([one_port(0.1), one_port(0.5)])
    # mean = 0.3; sum of squares = 0.2**2 + 0.2**2 = 0.08
    assert_is_std(result, [[[0.08]]], 2)


def test_two_imaginary_values_have_nonzero_spread():
    result = stdev([one_port(1j), one_port(-1j)])
    # mean = 0; sum of squares = |1j|**2 + |-1j|**2 = 2
    assert_is_std(result, [[[2.0]]], 2)


def test_three_complex_values():
    result = stdev([one_port(0), one_port(3), one_port(3j)])
    # mean = 1+1j; |-1-1j|**2 + |2-1j|**2 + |-1+2j|**2 = 2 + 5 + 5 = 12
    assert_is_std(result, [[[12.0]]], 3)


def test_each_frequency_and_port_pair_is_independent():
    base = random_s(1, shape=(3, 2, 2))
    delta = np.arange(1, 13).reshape(3, 2, 2) * (0.03 + 0.04j)
    result = stdev([make_network(base), make_network(base + delta)])
    # deviations are +/- delta/2, so sum of squares = |delta|**2 / 2
    assert_is_std(result, np.abs(delta) ** 2 / 2, 2)


def test_identical_networks_give_zero():
    s = random_s(2)
    result = stdev([make_network(s) for _ in range(3)])
    # every deviation from the mean is 0
    assert np.allclose(result, np.zeros((4, 2, 2)), atol=1e-12)


def test_order_of_networks_does_not_matter():
    networks = [make_network(random_s(i)) for i in range(4)]
    assert np.allclose(stdev(networks), stdev(networks[::-1]))


def test_common_offset_does_not_change_result():
    arrays = [random_s(i) for i in range(3)]
    plain = stdev([make_network(s) for s in arrays])
    shifted = stdev([make_network(s + (2 - 3j)) for s in arrays])
    assert np.allclose(plain, shifted)


def test_complex_scale_factor_scales_by_its_magnitude():
    arrays = [random_s(i) for i in range(3)]
    plain = stdev([make_network(s) for s in arrays])
    scaled = stdev([make_network((3 + 4j) * s) for s in arrays])
    # |3+4j| = 5
    assert np.allclose(scaled, 5 * plain)


def test_default_attr_is_s():
    networks = [make_network(random_s(i)) for i in range(3)]
    assert np.allclose(stdev(networks), stdev(networks, attr="s"))


def test_attr_s_re_uses_only_real_parts():
    result = stdev([one_port(0.1 + 0.7j), one_port(0.5 - 0.2j)], attr="s_re")
    # real parts 0.1, 0.5; mean 0.3; sum of squares = 0.04 + 0.04 = 0.08
    assert_is_std(result, [[[0.08]]], 2)


def test_attr_s_im_uses_only_imaginary_parts():
    result = stdev([one_port(0.9 + 0.1j), one_port(-0.3 + 0.7j)], attr="s_im")
    # imaginary parts 0.1, 0.7; mean 0.4; sum of squares = 0.09 + 0.09 = 0.18
    assert_is_std(result, [[[0.18]]], 2)


def test_attr_s_mag_ignores_phase():
    networks = [one_port(0.5), one_port(-0.5), one_port(0.5j)]
    # all magnitudes are 0.5, so every deviation is 0
    assert np.allclose(stdev(networks, attr="s_mag"), [[[0.0]]], atol=1e-12)


def test_attr_s_db_is_spread_of_decibel_values():
    result = stdev([one_port(1), one_port(10)], attr="s_db")
    # 20*log10(1) = 0, 20*log10(10) = 20; mean 10; sum of squares = 100 + 100 = 200
    assert_is_std(result, [[[200.0]]], 2)


@pytest.mark.parametrize("attr", ["s", "s_re", "s_mag"])
def test_input_networks_are_not_modified(attr):
    arrays = [random_s(i) for i in range(3)]
    networks = [make_network(s) for s in arrays]
    stdev(networks, attr=attr)
    for network, original in zip(networks, arrays):
        assert np.array_equal(network.s, original)


# LOOKS WRONG: the parameters are described as "the list of networks to average" and "name of attribute to average", I would expect "to take the standard deviation of", since the function is documented as computing a standard deviation and not a mean.
# LOOKS WRONG: the return value is described as computed after "combining the s-parameter values", I would expect the values of the attribute named by `attr`, since `attr` can select something other than `s`.

# NOT SETTLED: population or sample standard deviation: should the sum of squared deviations be divided by N or by N - 1?
