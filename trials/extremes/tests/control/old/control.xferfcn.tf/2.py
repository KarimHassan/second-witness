import re

import numpy as np
import pytest

import control
from control.xferfcn import tf

POINTS = [0.5, 2.0, 1.0 + 2.0j, -0.3 + 0.7j]


def assert_siso(sys, num, den):
    assert sys.ninputs == 1
    assert sys.noutputs == 1
    for x in POINTS:
        expected = np.polyval(num, x) / np.polyval(den, x)
        np.testing.assert_allclose(sys(x), expected, rtol=1e-9, atol=1e-12)


def assert_mimo(sys, num, den):
    assert sys.noutputs == len(num)
    assert sys.ninputs == len(num[0])
    for x in POINTS:
        expected = np.array(
            [[np.polyval(num[i][j], x) / np.polyval(den[i][j], x)
              for j in range(len(num[0]))]
             for i in range(len(num))])
        np.testing.assert_allclose(sys(x), expected, rtol=1e-9, atol=1e-12)


def test_siso_from_coefficients_in_descending_powers():
    sys = tf([2, 3, 4], [1, 5, 6, 7])
    # at s=1: (2+3+4)/(1+5+6+7) = 9/19
    np.testing.assert_allclose(sys(1.0), 9 / 19)
    # (2s^2+3s+4)/(s^3+5s^2+6s+7)
    assert_siso(sys, [2, 3, 4], [1, 5, 6, 7])


def test_default_timebase_is_continuous():
    sys = tf([1], [1, 1])
    assert sys.dt == 0  # documented default: 0, continuous time


@pytest.mark.parametrize("dt", [0.1, 2.0, True, None, 0])
def test_third_argument_sets_timebase(dt):
    sys = tf([1], [1, 0.5], dt)
    if dt is None or dt is True:
        assert sys.dt is dt
    else:
        assert sys.dt == dt
    # 1/(x+0.5), independent of timebase
    assert_siso(sys, [1], [1, 0.5])


def test_dt_keyword_sets_timebase():
    sys = tf([1], [1, 0.5], dt=0.25)
    assert sys.dt == 0.25


def test_accepts_numpy_arrays():
    sys = tf(np.array([1.0, 2.0]), np.array([1.0, 3.0, 5.0]))
    # (s+2)/(s^2+3s+5)
    assert_siso(sys, [1, 2], [1, 3, 5])


def test_mimo_documentation_example():
    num = [[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]
    den = [[[9., 8., 7.], [6., 5., 4.]], [[3., 2., 1.], [-1., -2., -3.]]]
    sys = tf(num, den)
    # 2nd input to 1st output at s=1: (3+4)/(6+5+4) = 7/15
    np.testing.assert_allclose(sys(1.0)[0, 1], 7 / 15)
    assert_mimo(sys, num, den)


def test_non_square_mimo_orientation():
    num = [[[1], [2], [3]], [[4], [5], [6]]]
    den = [[[1, 1], [1, 2], [1, 3]], [[1, 4], [1, 5], [1, 6]]]
    sys = tf(num, den)
    assert sys.noutputs == 2
    assert sys.ninputs == 3
    # output 2, input 3 at s=1: 6/(1+6) = 6/7
    np.testing.assert_allclose(sys(1.0)[1, 2], 6 / 7)
    assert_mimo(sys, num, den)


def test_mimo_with_common_1d_denominator():
    num = [[[1], [2]], [[3], [4]]]
    sys = tf(num, [1, 1])
    # every entry is num[i][j]/(s+1)
    assert_mimo(sys, num, [[[1, 1], [1, 1]], [[1, 1], [1, 1]]])


def test_mimo_discrete():
    num = [[[1], [2]]]
    den = [[[1, 0.1], [1, 0.2]]]
    sys = tf(num, den, 0.5)
    assert sys.dt == 0.5
    assert_mimo(sys, num, den)


def test_s_operator():
    s = tf('s')
    assert s.dt == 0
    assert_siso(s, [1, 0], [1])  # H(s) = s


def test_s_operator_algebra_from_example():
    s = tf('s')
    G = (s + 1) / (s**2 + 2*s + 1)
    # (s+1)/(s^2+2s+1)
    assert_siso(G, [1, 1], [1, 2, 1])


def test_z_operator_is_discrete_shift_variable():
    z = tf('z')
    assert z.isdtime(strict=True)
    assert_siso(z, [1, 0], [1])  # H(z) = z


def test_state_space_conversion_from_example():
    sys_ss = control.ss([[1, -2], [3, -4]], [[5], [7]], [[6, 8]], 9)
    sys = tf(sys_ss)
    assert isinstance(sys, control.TransferFunction)
    assert sys.dt == 0
    # det(sI-A) = (s-1)(s+4)+6 = s^2+3s+2
    # C adj(sI-A) B = 6(5s+6) + 8(7s+8) = 86s+100
    # plus D=9: 9s^2+27s+18 + 86s+100 = 9s^2+113s+118
    assert_siso(sys, [9, 113, 118], [1, 3, 2])


def test_discrete_state_space_conversion_keeps_timebase():
    sys = tf(control.ss([[0.5]], [[2]], [[3]], [[1]], 0.1))
    assert sys.dt == 0.1
    # 3*2/(z-0.5) + 1 = (z+5.5)/(z-0.5)
    assert_siso(sys, [1, 5.5], [1, -0.5])


def test_converting_transfer_function_creates_new_object():
    original = tf([1, 2], [1, 3, 4])
    converted = tf(original)
    assert converted is not original
    assert_siso(converted, [1, 2], [1, 3, 4])


def test_conversion_keeps_signal_names():
    original = control.ss([[-1]], [[1]], [[1]], [[0]],
                          inputs=['force'], outputs=['position'])
    converted = tf(original)
    assert converted.input_labels == ['force']
    assert converted.output_labels == ['position']


def test_conversion_can_rename_signals():
    original = tf([1], [1, 1], inputs='a', outputs='b')
    converted = tf(original, inputs='c', outputs='d')
    assert converted.input_labels == ['c']
    assert converted.output_labels == ['d']


def test_combine_siso_systems_into_mimo():
    g11 = tf([1], [1, 1])
    g12 = tf([2], [1, 2])
    g21 = tf([3], [1, 3])
    g22 = tf([4, 1], [1, 4])
    sys = tf([[g11, g12], [g21, g22]])
    assert_mimo(sys,
                [[[1], [2]], [[3], [4, 1]]],
                [[[1, 1], [1, 2]], [[1, 3], [1, 4]]])


def test_combine_discrete_systems_with_dt():
    g1 = tf([1], [1, 0.1], 0.2)
    g2 = tf([2], [1, 0.3], 0.2)
    sys = tf([[g1], [g2]], 0.2)
    assert sys.dt == 0.2
    assert_mimo(sys, [[[1]], [[2]]], [[[1, 0.1]], [[1, 0.3]]])


def test_names_for_system_and_signals():
    sys = tf([1], [1, 1], name='plant', inputs=['r'], outputs=['y_out'])
    assert sys.name == 'plant'
    assert sys.input_labels == ['r']
    assert sys.output_labels == ['y_out']


def test_generic_system_name():
    sys = tf([1], [1, 1])
    assert re.fullmatch(r"sys\[\d+\]", sys.name)


def test_default_signal_prefixes():
    sys = tf([[[1], [1]]], [1, 1])
    assert len(sys.input_labels) == 2
    assert all(label.startswith('u') for label in sys.input_labels)
    assert all(label.startswith('y') for label in sys.output_labels)


def test_custom_signal_prefixes():
    sys = tf([1], [1, 1], input_prefix='in', output_prefix='out')
    assert sys.input_labels[0].startswith('in')
    assert sys.output_labels[0].startswith('out')


def test_display_format_poly_and_zpk():
    # 2s+4 = 2(s+2); s^2+4s+3 = (s+1)(s+3)
    poly = str(tf([2, 4], [1, 4, 3], display_format='poly'))
    zpk = str(tf([2, 4], [1, 4, 3], display_format='zpk'))
    assert "2 s + 4" in poly
    assert "s + 2" in zpk
    assert "2 s + 4" not in zpk


def test_mismatched_dimensions_raise_value_error():
    num = [[[1], [1]], [[1], [1]]]  # 2 x 2
    den = [[[1, 1]], [[1, 1]]]      # 2 x 1
    with pytest.raises(ValueError):
        tf(num, den)


def test_incorrect_type_raises_type_error():
    with pytest.raises(TypeError):
        tf(object(), [1, 1])


# LOOKS WRONG: tf('z') is described as the "delay operator" (and used for "unit delays"), but I would expect z to be the forward shift (advance) operator, since the unit delay is z^-1 = 1/z.

# NOT SETTLED: the timebase of tf('z') when no dt is given is not stated (the general default of 0 would be continuous), so should it be dt=True?
