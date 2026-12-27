import re

import numpy as np
import pytest

import control as ct
from control.statesp import StateSpace, summing_junction


def gain(sys, output_name, input_name):
    """Direct term from a named input to a named output."""
    row = list(sys.output_labels).index(output_name)
    col = list(sys.input_labels).index(input_name)
    return np.asarray(sys.D)[row, col]


def apply(sys, signals):
    """Evaluate the static system on signals given by input name."""
    u = np.array([signals[label] for label in sys.input_labels], dtype=float)
    y = np.asarray(sys.D) @ u
    return dict(zip(sys.output_labels, y))


def test_returns_static_state_space():
    sys = summing_junction(inputs=['a', 'b'])
    assert isinstance(sys, StateSpace)
    assert sys.nstates == 0
    assert sys.ninputs == 2
    assert sys.noutputs == 1


def test_integer_inputs_default_names_and_gains():
    sys = summing_junction(inputs=3)
    assert list(sys.input_labels) == ['u[0]', 'u[1]', 'u[2]']
    assert list(sys.output_labels) == ['y']
    # y = u0 + u1 + u2, so D = [1, 1, 1]
    np.testing.assert_array_equal(sys.D, [[1, 1, 1]])


def test_integer_inputs_with_prefix():
    sys = summing_junction(inputs=2, prefix='w')
    assert list(sys.input_labels) == ['w[0]', 'w[1]']
    # y = w0 + w1
    np.testing.assert_array_equal(sys.D, [[1, 1]])


def test_single_string_input():
    sys = summing_junction(inputs='r', output='e')
    assert list(sys.input_labels) == ['r']
    assert list(sys.output_labels) == ['e']
    # e = r
    np.testing.assert_array_equal(sys.D, [[1]])


def test_negated_input():
    sys = summing_junction(inputs=['r', '-y'], output='e')
    assert list(sys.input_labels) == ['r', 'y']
    assert list(sys.output_labels) == ['e']
    # e = r - y, so D = [1, -1]
    np.testing.assert_array_equal(sys.D, [[1, -1]])


def test_all_inputs_negated():
    sys = summing_junction(inputs=['-a', '-b'])
    assert list(sys.input_labels) == ['a', 'b']
    # y = -a - b
    np.testing.assert_array_equal(sys.D, [[-1, -1]])


def test_single_negated_string():
    sys = summing_junction(inputs='-d')
    assert list(sys.input_labels) == ['d']
    # y = -d
    np.testing.assert_array_equal(sys.D, [[-1]])


@pytest.mark.parametrize('dimension', [2, 3])
def test_vector_junction(dimension):
    sys = summing_junction(
        inputs=['r', '-y'], output='e', dimension=dimension)
    assert sys.nstates == 0
    # two signals, each of size `dimension`
    assert sys.ninputs == 2 * dimension
    assert sys.noutputs == dimension
    assert set(sys.input_labels) == {
        f'{s}[{i}]' for s in ('r', 'y') for i in range(dimension)}
    assert set(sys.output_labels) == {f'e[{i}]' for i in range(dimension)}
    for i in range(dimension):
        for j in range(dimension):
            # e[i] = r[i] - y[i], with no coupling between elements
            assert gain(sys, f'e[{i}]', f'r[{j}]') == (1 if i == j else 0)
            assert gain(sys, f'e[{i}]', f'y[{j}]') == (-1 if i == j else 0)


def test_explicit_name():
    sys = summing_junction(inputs=2, name='adder')
    assert sys.name == 'adder'


def test_generic_names_are_unique():
    first = summing_junction(inputs=2)
    second = summing_junction(inputs=2)
    assert re.fullmatch(r'sys\[\d+\]', first.name)
    assert re.fullmatch(r'sys\[\d+\]', second.name)
    assert first.name != second.name


def test_very_small_signals():
    sys = summing_junction(inputs=['r', '-y'], output='e')
    out = apply(sys, {'r': 5e-12, 'y': 2e-12})
    # 5e-12 - 2e-12 = 3e-12
    np.testing.assert_allclose(out['e'], 3e-12, rtol=1e-6, atol=0)


def test_very_large_signals():
    sys = summing_junction(inputs=['r', '-y'], output='e')
    out = apply(sys, {'r': 5e12, 'y': -2e12})
    # 5e12 - (-2e12) = 7e12
    np.testing.assert_allclose(out['e'], 7e12, rtol=1e-6, atol=0)


def test_small_and_large_vector_elements():
    sys = summing_junction(inputs=['a', 'b'], dimension=2)
    out = apply(sys, {'a[0]': 1e-12, 'b[0]': 2e-12,
                      'a[1]': 1e12, 'b[1]': 2e12})
    # 1e-12 + 2e-12 = 3e-12
    np.testing.assert_allclose(out['y[0]'], 3e-12, rtol=1e-6, atol=0)
    # 1e12 + 2e12 = 3e12
    np.testing.assert_allclose(out['y[1]'], 3e12, rtol=1e-6, atol=0)


def test_second_call_with_same_list():
    inputs = ['r', '-y']
    summing_junction(inputs=inputs)
    second = summing_junction(inputs=inputs)
    assert list(second.input_labels) == ['r', 'y']
    # y_out = r - y again
    np.testing.assert_array_equal(second.D, [[1, -1]])


def test_second_call_after_changing_sign():
    inputs = ['r', '-y']
    first = summing_junction(inputs=inputs)
    inputs[1] = 'y'
    second = summing_junction(inputs=inputs)
    # new junction: r + y
    np.testing.assert_array_equal(second.D, [[1, 1]])
    # earlier junction is still r - y
    np.testing.assert_array_equal(first.D, [[1, -1]])


def test_second_call_after_changing_dimension():
    summing_junction(inputs=['a', 'b'], dimension=2)
    second = summing_junction(inputs=['a', 'b'], dimension=3)
    # 2 signals * 3 = 6 inputs, 3 outputs
    assert second.ninputs == 6
    assert second.noutputs == 3
    assert set(second.output_labels) == {'y[0]', 'y[1]', 'y[2]'}


def test_second_call_after_changing_prefix():
    summing_junction(inputs=2, prefix='a')
    second = summing_junction(inputs=2, prefix='b')
    assert list(second.input_labels) == ['b[0]', 'b[1]']


def test_documented_interconnection():
    P = ct.tf(1, [1, 0], inputs='u', outputs='y')
    C = ct.tf(10, [1, 1], inputs='e', outputs='u')
    sumblk = summing_junction(inputs=['r', '-y'], output='e')
    T = ct.interconnect([P, C, sumblk], inputs='r', outputs='y')
    assert (T.ninputs, T.noutputs, T.nstates) == (1, 1, 2)
    # T = PC/(1 + PC) = 10/(s^2 + s + 10)
    # at s = 1j: 10/(-1 + 1j + 10) = 10/(9 + 1j)
    np.testing.assert_allclose(
        np.squeeze(T(1j)), 10 / (9 + 1j), rtol=1e-6, atol=0)


# LOOKS WRONG: `prefix` is said to "create the names of the states", I would expect "names of the inputs", because the junction has no states and the next sentence says the input names use the prefix.

# NOT SETTLED: With an integer `inputs` and a `dimension`, what are the input signals called and how many are there?
# NOT SETTLED: With `dimension` set and several inputs, are the inputs ordered by signal (r[0], r[1], y[0], y[1]) or by element (r[0], y[0], r[1], y[1])?
