import numpy as np
import pytest

from control import ss
from control.xferfcn import tf


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_siso_continuous_coefficients_and_value():
    sys = tf([1, 2], [3, 4, 5])
    assert (sys.ninputs, sys.noutputs) == (1, 1)
    assert sys.dt == 0
    # at s=1: (1+2)/(3+4+5) = 3/12 = 0.25
    close(sys(1.0), 0.25)
    # at s=j: (2+j)/(-3+4j+5) = (2+j)/(2+4j) = (8-6j)/20 = 0.4-0.3j
    close(sys(1j), 0.4 - 0.3j)


@pytest.mark.parametrize("dt", [0.1, True, None])
def test_timebase_argument(dt):
    sys = tf([1], [1, 0.5], dt)
    if dt is None:
        assert sys.dt is None
    elif dt is True:
        assert sys.dt is True
    else:
        assert sys.dt == 0.1
    # at x=1.5: 1/(1.5+0.5) = 0.5
    close(sys(1.5), 0.5)


def test_mimo_from_documentation_example():
    num = [[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]
    den = [[[9., 8., 7.], [6., 5., 4.]], [[3., 2., 1.], [-1., -2., -3.]]]
    sys = tf(num, den)
    assert (sys.noutputs, sys.ninputs) == (2, 2)
    # at s=1: 3/24, 7/15, 11/6, 15/(-6)
    close(sys(1.0), [[3 / 24, 7 / 15], [11 / 6, -15 / 6]])


def test_mimo_common_denominator():
    sys = tf([[[1], [2]], [[3], [4]]], [1, 1])
    assert (sys.noutputs, sys.ninputs) == (2, 2)
    # at s=1 every denominator is 2: 1/2, 2/2, 3/2, 4/2
    close(sys(1.0), [[0.5, 1.0], [1.5, 2.0]])


def test_mimo_from_siso_blocks():
    g11 = tf([1], [1, 1])
    g12 = tf([2], [1, 2])
    g21 = tf([3], [1, 3])
    g22 = tf([4, 0], [1, 4])
    sys = tf([[g11, g12], [g21, g22]])
    assert (sys.noutputs, sys.ninputs) == (2, 2)
    assert sys.dt == 0
    # at s=1: 1/2, 2/3, 3/4, 4/5
    close(sys(1.0), [[1 / 2, 2 / 3], [3 / 4, 4 / 5]])


def test_s_variable_algebra():
    s = tf('s')
    assert s.dt == 0
    close(s(2 + 3j), 2 + 3j)
    g = (s + 1) / (s**2 + 2 * s + 1)
    # at s=3: 4/16 = 0.25
    close(g(3.0), 0.25)


def test_z_variable():
    z = tf('z')
    assert z.isdtime(strictly=True)
    # the variable z evaluates to the point itself
    close(z(0.5 + 0.25j), 0.5 + 0.25j)


def test_convert_state_space():
    sys_ss = ss([[1, -2], [3, -4]], [[5], [7]], [[6, 8]], 9)
    sys = tf(sys_ss)
    # det(sI-A) = s^2+3s+2
    # C adj(sI-A) B = 6(5s+6) + 8(7s+8) = 86s+100
    # G = (9s^2+113s+118)/(s^2+3s+2)
    # G(1) = 240/6 = 40, G(2) = 380/10 = 38
    close(sys(1.0), 40.0)
    close(sys(2.0), 38.0)
    assert sys.dt == 0


def test_convert_discrete_state_space_keeps_timebase():
    sys = tf(ss([[0.5]], [[1]], [[2]], [[0]], 0.2))
    assert sys.dt == 0.2
    # G(z) = 2/(z-0.5); G(1.5) = 2
    close(sys(1.5), 2.0)


def test_convert_transfer_function_creates_new_object():
    original = tf([1], [1, 2], inputs='force', outputs='position')
    copy = tf(original)
    assert copy is not original
    assert copy.input_labels == ['force']
    assert copy.output_labels == ['position']
    # G(1) = 1/3
    close(copy(1.0), 1 / 3)


def test_signal_and_system_names():
    sys = tf([1], [1, 1], inputs=['a'], outputs=['b'], name='plant')
    assert sys.input_labels == ['a']
    assert sys.output_labels == ['b']
    assert sys.name == 'plant'


def test_signal_prefixes():
    sys = tf([1], [1, 1], input_prefix='in', output_prefix='out')
    assert sys.input_labels == ['in[0]']
    assert sys.output_labels == ['out[0]']


def test_very_small_gain():
    sys = tf([2e-12], [1, 3])
    # G(1) = 2e-12/4 = 5e-13
    close(sys(1.0), 5e-13)


def test_very_large_gain():
    sys = tf([2e12], [1, 3])
    # G(1) = 2e12/4 = 5e11
    close(sys(1.0), 5e11)


def test_very_slow_pole():
    sys = tf([3e-12], [1, 2e-12])
    # G(1e-12) = 3e-12/(1e-12+2e-12) = 1
    close(sys(1e-12), 1.0)
    # G(1) = 3e-12/(1+2e-12)
    close(sys(1.0), 3e-12 / (1 + 2e-12))


def test_convert_state_space_very_small_gain():
    sys = tf(ss([[0, 1], [-2, -3]], [[0], [1]], [[1e-12, 0]], [[0]]))
    # G = 1e-12/(s^2+3s+2); G(1) = 1e-12/6
    close(sys(1.0), 1e-12 / 6)


def test_convert_state_space_very_large_gain():
    sys = tf(ss([[0, 1], [-2, -3]], [[0], [1]], [[1e12, 0]], [[0]]))
    # G = 1e12/(s^2+3s+2); G(1) = 1e12/6
    close(sys(1.0), 1e12 / 6)


def test_second_call_with_modified_input():
    num = [1.0, 2.0]
    den = [1.0, 3.0]
    first = tf(num, den)
    # G(1) = 3/4
    close(first(1.0), 0.75)
    num[1] = 7.0
    second = tf(num, den)
    # G(1) = (1+7)/4 = 2
    close(second(1.0), 2.0)


def test_second_call_with_different_timebase():
    first = tf([1], [1, 1], 0.1)
    second = tf([1], [1, 1], 0.5)
    assert first.dt == 0.1
    assert second.dt == 0.5


def test_mismatched_dimensions_raise_value_error():
    num = [[[1], [1]], [[1], [1]]]
    den = [[[1, 1]], [[1, 1]]]
    with pytest.raises(ValueError):
        tf(num, den)


# LOOKS WRONG: tf('z') is described as the "delay operator", I would expect "forward shift (advance) operator", because z advances a signal by one step and z^-1 is the delay.
