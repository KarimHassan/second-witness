import numpy as np
import pytest

from skrf.network import Network, average

FREQ = np.array([1e9, 2e9])


def make_ntwk(s, z0=50):
    return Network(f=FREQ, s=np.array(s, dtype=complex), z0=z0, f_unit="Hz")


def polar_value(mag, deg):
    return mag * np.exp(1j * np.deg2rad(deg))


def test_returns_network():
    a = make_ntwk([[[0.2]], [[0.4]]])
    b = make_ntwk([[[0.6]], [[0.8]]])
    assert isinstance(average([a, b]), Network)


def test_complex_average_one_port():
    a = make_ntwk([[[0.2 + 0.4j]], [[-0.5 + 0.1j]]])
    b = make_ntwk([[[0.6 - 0.2j]], [[0.1 + 0.5j]]])
    result = average([a, b])
    expected = np.array([
        [[0.4 + 0.1j]],   # ((0.2+0.6) + (0.4-0.2)j) / 2
        [[-0.2 + 0.3j]],  # ((-0.5+0.1) + (0.1+0.5)j) / 2
    ])
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_complex_average_three_two_ports():
    a = make_ntwk([[[0.1, 0.2], [0.3, 0.4]], [[0.1j, 0.2j], [0.3j, 0.4j]]])
    b = make_ntwk([[[0.2, 0.3], [0.4, 0.5]], [[0.2j, 0.3j], [0.4j, 0.5j]]])
    c = make_ntwk([[[0.6, 0.7], [0.8, 0.9]], [[0.6j, 0.7j], [0.8j, 0.9j]]])
    result = average([a, b, c])
    expected = np.array([
        # (0.1+0.2+0.6)/3=0.3, (0.2+0.3+0.7)/3=0.4
        # (0.3+0.4+0.8)/3=0.5, (0.4+0.5+0.9)/3=0.6
        [[0.3, 0.4], [0.5, 0.6]],
        # same sums as above, all multiplied by j
        [[0.3j, 0.4j], [0.5j, 0.6j]],
    ])
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_default_is_not_polar():
    a = make_ntwk([[[1]], [[1]]])
    b = make_ntwk([[[1j]], [[1j]]])
    result = average([a, b])
    # (1 + j) / 2 = 0.5 + 0.5j
    expected = np.full((2, 1, 1), 0.5 + 0.5j)
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_polar_averages_magnitude_and_phase():
    a = make_ntwk([[[polar_value(0.2, 10)]], [[polar_value(0.5, -80)]]])
    b = make_ntwk([[[polar_value(0.6, 70)]], [[polar_value(0.9, -20)]]])
    result = average([a, b], polar=True)
    expected = np.array([
        [[polar_value(0.4, 40)]],   # mag (0.2+0.6)/2, phase (10+70)/2
        [[polar_value(0.7, -50)]],  # mag (0.5+0.9)/2, phase (-80-20)/2
    ])
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_polar_two_port_three_networks():
    def two_port(mag, deg):
        return make_ntwk(np.full((2, 2, 2), polar_value(mag, deg)))

    result = average(
        [two_port(0.1, 0), two_port(0.2, 30), two_port(0.6, 90)], polar=True
    )
    # mag (0.1+0.2+0.6)/3 = 0.3, phase (0+30+90)/3 = 40 deg
    expected = np.full((2, 2, 2), polar_value(0.3, 40))
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


@pytest.mark.parametrize("polar", [False, True])
def test_single_network_is_unchanged(polar):
    s = [[[0.3 + 0.4j]], [[-0.2 - 0.1j]]]
    result = average([make_ntwk(s)], polar=polar)
    # average of one value is that value
    np.testing.assert_allclose(result.s, np.array(s), atol=1e-12)


@pytest.mark.parametrize("polar", [False, True])
def test_frequency_and_common_z0_are_kept(polar):
    a = make_ntwk([[[0.2]], [[0.4]]], z0=75)
    b = make_ntwk([[[0.6]], [[0.8]]], z0=75)
    result = average([a, b], polar=polar)
    np.testing.assert_allclose(result.f, [1e9, 2e9])
    np.testing.assert_allclose(result.z0, np.full((2, 1), 75))


@pytest.mark.parametrize("polar", [False, True])
def test_inputs_are_not_modified(polar):
    s_a = np.array([[[0.2 + 0.1j]], [[0.4 + 0.2j]]])
    s_b = np.array([[[0.6 + 0.3j]], [[0.8 + 0.4j]]])
    a = make_ntwk(s_a.copy())
    b = make_ntwk(s_b.copy())
    average([a, b], polar=polar)
    np.testing.assert_allclose(a.s, s_a)
    np.testing.assert_allclose(b.s, s_b)

# NOT SETTLED: with polar=True, phases straddling the ±180° branch cut (e.g. 179° and -179°) could average to 0° or 180°; should phase be wrapped, unwrapped along frequency, or averaged circularly?
# NOT SETTLED: for networks with different z0, should their S-parameters be renormalized to a common impedance before averaging, and which z0 should the result carry?
