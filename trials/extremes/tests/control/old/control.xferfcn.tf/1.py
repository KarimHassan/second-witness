import numpy as np
import pytest

from control.xferfcn import tf, TransferFunction
from control import ss


def assert_entry(sys, i, j, num, den, points=(0.3, 1.7, -0.45, 2.0 + 1.0j)):
    """Compare entry (i, j) with num/den as a rational function, ignoring scaling."""
    for x in points:
        actual = np.polyval(sys.num[i][j], x) / np.polyval(sys.den[i][j], x)
        expected = np.polyval(num, x) / np.polyval(den, x)
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_siso_from_coefficients():
    sys = tf([3.0, 4.0], [6.0, 5.0, 4.0])
    assert isinstance(sys, TransferFunction)
    assert (sys.noutputs, sys.ninputs) == (1, 1)
    # (3s + 4) / (6s^2 + 5s + 4)
    assert_entry(sys, 0, 0, [3, 4], [6, 5, 4])


def test_coefficients_are_in_descending_powers():
    sys = tf([2, 3, 4], [1])
    # 2*2^2 + 3*2 + 4 = 18
    np.testing.assert_allclose(sys(2.0), 18.0)


def test_default_timebase_is_continuous():
    # documented default dt = 0
    assert tf([1], [1, 1]).dt == 0


def test_default_timebase_constant_gain():
    # documented default dt = 0
    assert tf([2], [1]).dt == 0


@pytest.mark.parametrize("dt", [0.1, 2.5, True, None, 0])
def test_explicit_timebase(dt):
    sys = tf([1], [1, 0.5], dt)
    if dt is None or dt is True:
        assert sys.dt is dt
    else:
        assert sys.dt == dt
        assert sys.dt is not True


def test_mimo_docstring_example():
    num = [[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]
    den = [[[9., 8., 7.], [6., 5., 4.]], [[3., 2., 1.], [-1., -2., -3.]]]
    sys = tf(num, den)
    assert (sys.noutputs, sys.ninputs) == (2, 2)
    # num[i][j] / den[i][j] is from input j+1 to output i+1
    for i in range(2):
        for j in range(2):
            assert_entry(sys, i, j, num[i][j], den[i][j])


def test_mimo_non_square_dimensions():
    num = [[[1], [2], [3]], [[4], [5], [6]]]
    den = [[[1, 1], [1, 2], [1, 3]], [[1, 4], [1, 5], [1, 6]]]
    sys = tf(num, den)
    # p = 2 outputs, m = 3 inputs
    assert (sys.noutputs, sys.ninputs) == (2, 3)
    # entry (1, 2) = 6 / (s + 6)
    assert_entry(sys, 1, 2, [6], [1, 6])


def test_mimo_common_1d_denominator():
    num = [[[1], [2]], [[3], [4]]]
    sys = tf(num, [1, 5])
    assert (sys.noutputs, sys.ninputs) == (2, 2)
    # each entry is num[i][j] / (s + 5)
    for i in range(2):
        for j in range(2):
            assert_entry(sys, i, j, num[i][j], [1, 5])


def test_combine_siso_transfer_functions():
    g11 = tf([1], [1, 1])
    g12 = tf([2], [1, 2])
    g21 = tf([3], [1, 3])
    g22 = tf([4, 1], [1, 4])
    sys = tf([[g11, g12], [g21, g22]])
    assert (sys.noutputs, sys.ninputs) == (2, 2)
    assert_entry(sys, 0, 0, [1], [1, 1])
    assert_entry(sys, 0, 1, [2], [1, 2])
    assert_entry(sys, 1, 0, [3], [1, 3])
    assert_entry(sys, 1, 1, [4, 1], [1, 4])


def test_combine_discrete_transfer_functions_with_dt():
    g1 = tf([1], [1, 0.5], 0.1)
    g2 = tf([2], [1, 0.2], 0.1)
    sys = tf([[g1, g2]], 0.1)
    assert sys.dt == 0.1
    assert (sys.noutputs, sys.ninputs) == (1, 2)
    assert_entry(sys, 0, 1, [2], [1, 0.2])


def test_s_operator():
    s = tf('s')
    assert s.dt == 0
    # differentiator: G(x) = x
    assert_entry(s, 0, 0, [1, 0], [1])


def test_z_operator():
    z = tf('z')
    # discrete time; documented operator evaluates to z itself
    assert z.dt is True
    assert_entry(z, 0, 0, [1, 0], [1])


def test_s_algebra_example():
    s = tf('s')
    g = (s + 1) / (s**2 + 2*s + 1)
    # (s + 1) / (s^2 + 2s + 1)
    assert_entry(g, 0, 0, [1, 1], [1, 2, 1])


def test_convert_state_space():
    sys_ss = ss([[1, -2], [3, -4]], [[5], [7]], [[6, 8]], 9)
    sys = tf(sys_ss)
    assert isinstance(sys, TransferFunction)
    assert sys.dt == 0
    # det(sI - A) = (s - 1)(s + 4) + 6 = s^2 + 3s + 2
    # adj(sI - A) B = [5(s + 4) - 14, 15 + 7(s - 1)] = [5s + 6, 7s + 8]
    # C adj B = 6(5s + 6) + 8(7s + 8) = 86s + 100
    # plus D det = 9s^2 + 27s + 18, total 9s^2 + 113s + 118
    assert_entry(sys, 0, 0, [9, 113, 118], [1, 3, 2])


def test_convert_discrete_state_space_keeps_timebase():
    sys = tf(ss([[0.5]], [[2]], [[3]], [[0]], 0.2))
    assert sys.dt == 0.2
    # 3 * 2 / (z - 0.5) = 6 / (z - 0.5)
    assert_entry(sys, 0, 0, [6], [1, -0.5])


def test_convert_transfer_function_creates_new_object():
    original = tf([1, 2], [1, 3, 4])
    sys = tf(original)
    assert sys is not original
    assert_entry(sys, 0, 0, [1, 2], [1, 3, 4])


def test_conversion_keeps_signal_names():
    original = ss([[-1]], [[1]], [[1]], [[0]], inputs='force', outputs='position')
    sys = tf(original)
    assert sys.input_labels == ['force']
    assert sys.output_labels == ['position']


def test_conversion_overrides_signal_names():
    original = ss([[-1]], [[1]], [[1]], [[0]], inputs='a', outputs='b')
    sys = tf(original, inputs='c', outputs='d', name='plant')
    assert sys.input_labels == ['c']
    assert sys.output_labels == ['d']
    assert sys.name == 'plant'


def test_named_signals_from_coefficients():
    sys = tf([[[1], [2]]], [[[1, 1], [1, 2]]],
             inputs=['a', 'b'], outputs=['c'], name='g')
    assert sys.input_labels == ['a', 'b']
    assert sys.output_labels == ['c']
    assert sys.name == 'g'


def test_default_names():
    sys = tf([1], [1, 1])
    assert sys.input_labels[0].startswith('u')
    assert sys.output_labels[0].startswith('y')
    assert sys.name.startswith('sys[')


def test_signal_prefixes():
    sys = tf([1], [1, 1], input_prefix='in', output_prefix='out')
    assert sys.input_labels[0].startswith('in')
    assert sys.output_labels[0].startswith('out')


def test_display_format_changes_printing_not_values():
    poly = tf([1, 3, 2], [1, 7, 12], display_format='poly', name='g')
    zpk = tf([1, 3, 2], [1, 7, 12], display_format='zpk', name='g')
    assert str(poly) != str(zpk)
    assert_entry(poly, 0, 0, [1, 3, 2], [1, 7, 12])
    assert_entry(zpk, 0, 0, [1, 3, 2], [1, 7, 12])


def test_unequal_dimensions_raise_value_error():
    num = [[[1], [1]]]          # 1 output, 2 inputs
    den = [[[1, 1]], [[1, 2]]]  # 2 outputs, 1 input
    with pytest.raises(ValueError):
        tf(num, den)


def test_incorrect_type_raises_type_error():
    with pytest.raises(TypeError):
        tf(object(), [1, 1])
