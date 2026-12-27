import numpy as np
import pytest

from control import ss
from control.xferfcn import TransferFunction, tf


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_siso_continuous_value_and_default_timebase():
    sys = tf([2, 3, 4], [1, 5, 6])
    assert isinstance(sys, TransferFunction)
    assert sys.ninputs == 1
    assert sys.noutputs == 1
    assert sys.dt == 0
    # s=1: (2+3+4)/(1+5+6) = 9/12
    check(sys(1), 0.75)
    # s=1j: (-2+3j+4)/(-1+5j+6) = (2+3j)/(5+5j)
    check(sys(1j), (2 + 3j) / (5 + 5j))


@pytest.mark.parametrize("dt", [True, 0.1, None])
def test_timebase_argument(dt):
    sys = tf([1], [1, 0.5], dt)
    assert sys.dt is dt if dt is None or dt is True else sys.dt == dt
    # z=2: 1/(2+0.5) = 0.4
    check(sys(2), 0.4)


def test_s_operator():
    s = tf('s')
    assert s.dt == 0
    # the variable s evaluated at 3 is 3
    check(s(3), 3)
    G = (s + 1) / (s**2 + 2*s + 1)
    # s=3: 4/(9+6+1) = 0.25
    check(G(3), 0.25)


def test_z_variable():
    z = tf('z')
    assert z.dt is True
    # the variable z evaluated at 2 is 2
    check(z(2), 2)


def test_mimo_documented_example():
    num = [[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]
    den = [[[9., 8., 7.], [6., 5., 4.]], [[3., 2., 1.], [-1., -2., -3.]]]
    sys = tf(num, den)
    assert sys.ninputs == 2
    assert sys.noutputs == 2
    # s=1: 3/24, 7/15; 11/6, 15/(-6)
    check(sys(1), [[3/24, 7/15], [11/6, -15/6]])


def test_mimo_common_denominator():
    sys = tf([[[1], [2]], [[3], [4]]], [1, 1])
    # s=1: each numerator divided by 1+1 = 2
    check(sys(1), [[0.5, 1.0], [1.5, 2.0]])


def test_mimo_from_siso_transfer_functions():
    g11 = tf([1], [1, 1])
    g12 = tf([2], [1, 2])
    g21 = tf([3], [1, 3])
    g22 = tf([4], [1, 4])
    sys = tf([[g11, g12], [g21, g22]])
    assert sys.ninputs == 2
    assert sys.noutputs == 2
    # s=1: 1/2, 2/3; 3/4, 4/5
    check(sys(1), [[1/2, 2/3], [3/4, 4/5]])


def test_state_space_conversion():
    sys_ss = ss([[1, -2], [3, -4]], [[5], [7]], [[6, 8]], 9)
    sys = tf(sys_ss)
    assert isinstance(sys, TransferFunction)
    assert sys.dt == 0
    # det(sI-A) = s^2+3s+2, C adj(sI-A) B = 86s+100
    # G = (9s^2+113s+118)/(s^2+3s+2)
    # s=1: 240/6 = 40
    check(sys(1), 40)
    # s=2: (36+226+118)/12 = 380/12
    check(sys(2), 380/12)


def test_convert_transfer_function_creates_new_object():
    original = tf([1], [1, 1])
    converted = tf(original)
    assert converted is not original
    # s=1: 1/2
    check(converted(1), 0.5)


def test_conversion_keeps_signal_names():
    sys_ss = ss([[-1]], [[1]], [[1]], 0, inputs=['force'], outputs=['position'])
    sys = tf(sys_ss)
    assert sys.input_labels == ['force']
    assert sys.output_labels == ['position']


def test_signal_and_system_names():
    sys = tf([1], [1, 1], inputs='a', outputs='b', name='plant')
    assert sys.input_labels == ['a']
    assert sys.output_labels == ['b']
    assert sys.name == 'plant'


def test_signal_prefixes():
    sys = tf([1], [1, 1], input_prefix='in', output_prefix='out')
    assert sys.input_labels[0].startswith('in')
    assert sys.output_labels[0].startswith('out')


def test_very_small_numerator():
    sys = tf([1e-12], [1, 1])
    # s=1: 1e-12/2 = 5e-13
    check(sys(1), 5e-13)


def test_very_large_numerator():
    sys = tf([1e12], [1, 1])
    # s=1: 1e12/2 = 5e11
    check(sys(1), 5e11)


def test_very_large_denominator_coefficient():
    sys = tf([1], [1e12, 1])
    # s=1: 1/(1e12+1)
    check(sys(1), 1 / (1e12 + 1))


def test_very_small_time_constant():
    sys = tf([1], [1e-12, 1])
    # s=1e12j: 1/(1j+1) = 0.5-0.5j
    check(sys(1e12j), 0.5 - 0.5j)


def test_state_space_very_small_gain():
    sys = tf(ss([[-1]], [[1]], [[1e-12]], 0))
    # G = 1e-12/(s+1); s=1: 5e-13
    check(sys(1), 5e-13)


def test_state_space_very_large_gain():
    sys = tf(ss([[-1]], [[1]], [[1e12]], 0))
    # G = 1e12/(s+1); s=1: 5e11
    check(sys(1), 5e11)


def test_second_call_after_changing_numerator():
    num = np.array([1.0, 2.0])
    den = np.array([1.0, 3.0])
    first = tf(num, den)
    num[1] = 5.0
    second = tf(num, den)
    # s=1: (1+5)/(1+3) = 1.5
    check(second(1), 1.5)
    # first system was built from (s+2)/(s+3): 3/4
    check(first(1), 0.75)


def test_second_conversion_after_changing_timebase():
    first = tf(ss([[0.5]], [[1]], [[1]], 0, 0.1))
    second = tf(ss([[0.5]], [[1]], [[1]], 0, 0.2))
    assert first.dt == 0.1
    assert second.dt == 0.2
    # z=1: 1/(1-0.5) = 2
    check(second(1), 2)


def test_display_format_changes_printout_not_value():
    poly = tf([1, 3, 2], [1, 7, 12], display_format='poly', name='g')
    zpk = tf([1, 3, 2], [1, 7, 12], display_format='zpk', name='g')
    assert str(poly) != str(zpk)
    # s=1: 6/20 = 0.3
    check(poly(1), 0.3)
    check(zpk(1), 0.3)


def test_unequal_dimensions_raise_value_error():
    with pytest.raises(ValueError):
        tf([[[1], [1]]], [[[1, 1]], [[1, 1]]])


def test_incorrect_type_raises_type_error():
    with pytest.raises(TypeError):
        tf(object(), [1, 1])


# LOOKS WRONG: tf('z') is described as the "delay operator", I would expect "forward shift (advance) operator", because z advances by one step and z^-1 is the delay.
