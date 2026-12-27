import numpy as np
import pytest

import control as ct
from control.statesp import StateSpace, summing_junction


def gains(sys):
    """Map (output label, input label) to the direct-term entry."""
    D = np.asarray(sys.D)
    return {
        (out, inp): D[i, j]
        for i, out in enumerate(sys.output_labels)
        for j, inp in enumerate(sys.input_labels)
    }


def assert_static(sys, ninputs, noutputs):
    assert isinstance(sys, StateSpace)
    assert sys.nstates == 0
    assert sys.ninputs == ninputs
    assert sys.noutputs == noutputs
    assert np.asarray(sys.D).shape == (noutputs, ninputs)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_integer_inputs_sum_with_default_names(n):
    sys = summing_junction(inputs=n)
    assert_static(sys, n, 1)
    assert sys.input_labels == [f"u[{i}]" for i in range(n)]
    assert sys.output_labels == ["y"]
    # y = u[0] + ... + u[n-1], so every gain is +1
    np.testing.assert_array_equal(sys.D, np.ones((1, n)))


def test_integer_inputs_with_prefix():
    sys = summing_junction(inputs=3, prefix="e")
    assert sys.input_labels == ["e[0]", "e[1]", "e[2]"]
    # plain sum of three inputs
    np.testing.assert_array_equal(sys.D, [[1, 1, 1]])


def test_single_string_input():
    sys = summing_junction(inputs="r", output="e")
    assert_static(sys, 1, 1)
    assert sys.input_labels == ["r"]
    assert sys.output_labels == ["e"]
    # e = r
    np.testing.assert_array_equal(sys.D, [[1]])


def test_list_inputs_with_sign_change():
    sys = summing_junction(inputs=["r", "-y", "d"], output="e")
    assert_static(sys, 3, 1)
    assert sys.input_labels == ["r", "y", "d"]
    assert sys.output_labels == ["e"]
    # e = r - y + d
    np.testing.assert_array_equal(sys.D, [[1, -1, 1]])


def test_all_inputs_negated():
    sys = summing_junction(inputs=["-a", "-b"])
    assert sys.input_labels == ["a", "b"]
    assert sys.output_labels == ["y"]
    # y = -a - b
    np.testing.assert_array_equal(sys.D, [[-1, -1]])


def test_dimension_creates_elementwise_mimo_junction():
    sys = summing_junction(inputs=["r", "-y"], output="e", dimension=3)
    assert_static(sys, 6, 3)
    assert set(sys.input_labels) == {
        f"{s}[{i}]" for s in ("r", "y") for i in range(3)}
    assert sys.output_labels == ["e[0]", "e[1]", "e[2]"]
    g = gains(sys)
    for i in range(3):
        for k in range(3):
            # e[i] = r[i] - y[i]; no coupling between different indices
            assert g[f"e[{i}]", f"r[{k}]"] == (1 if i == k else 0)
            assert g[f"e[{i}]", f"y[{k}]"] == (-1 if i == k else 0)


def test_dimension_with_default_output_name():
    sys = summing_junction(inputs=["a", "b"], dimension=2)
    assert sys.output_labels == ["y[0]", "y[1]"]
    g = gains(sys)
    for i in range(2):
        for k in range(2):
            # y[i] = a[i] + b[i]
            assert g[f"y[{i}]", f"a[{k}]"] == (1 if i == k else 0)
            assert g[f"y[{i}]", f"b[{k}]"] == (1 if i == k else 0)


def test_dimension_one_uses_indexed_names():
    sys = summing_junction(inputs=["r", "-y"], output="e", dimension=1)
    assert_static(sys, 2, 1)
    assert sys.input_labels == ["r[0]", "y[0]"]
    assert sys.output_labels == ["e[0]"]
    # e[0] = r[0] - y[0]
    np.testing.assert_array_equal(sys.D, [[1, -1]])


def test_explicit_name():
    sys = summing_junction(inputs=2, name="adder")
    assert sys.name == "adder"


def test_generic_names_are_unique():
    first = summing_junction(inputs=2)
    second = summing_junction(inputs=2)
    assert first.name.startswith("sys[")
    assert second.name.startswith("sys[")
    assert first.name != second.name


@pytest.mark.parametrize("r, y, expected", [
    (3e-12, 1e-12, 2e-12),   # 3e-12 - 1e-12 = 2e-12
    (5e12, -2e12, 7e12),     # 5e12 - (-2e12) = 7e12
])
def test_extreme_signal_magnitudes(r, y, expected):
    sys = summing_junction(inputs=["r", "-y"])
    got = np.asarray(sys.D) @ np.array([r, y])
    np.testing.assert_allclose(got, [expected], rtol=1e-6)


def test_second_call_after_changing_input_list():
    inputs = ["r", "-y"]
    first = summing_junction(inputs=inputs, output="e")
    assert inputs == ["r", "-y"]
    inputs[1] = "y"
    second = summing_junction(inputs=inputs, output="e")
    assert second.input_labels == ["r", "y"]
    # e = r + y
    np.testing.assert_array_equal(second.D, [[1, 1]])
    # first system is unchanged: e = r - y
    np.testing.assert_array_equal(first.D, [[1, -1]])


def test_second_call_after_changing_dimension_and_prefix():
    summing_junction(inputs=["a", "-b"], dimension=3)
    sys = summing_junction(inputs=["a", "-b"])
    assert_static(sys, 2, 1)
    assert sys.input_labels == ["a", "b"]
    # y = a - b
    np.testing.assert_array_equal(sys.D, [[1, -1]])

    summing_junction(inputs=2, prefix="v")
    default = summing_junction(inputs=2)
    assert default.input_labels == ["u[0]", "u[1]"]


def test_documented_interconnect_example():
    P = ct.tf(1, [1, 0], inputs="u", outputs="y")
    C = ct.tf(10, [1, 1], inputs="e", outputs="u")
    sumblk = summing_junction(inputs=["r", "-y"], output="e")
    T = ct.interconnect([P, C, sumblk], inputs="r", outputs="y")
    assert (T.ninputs, T.noutputs, T.nstates) == (1, 1, 2)
    # T = PC/(1 + PC) = 10/(s^2 + s + 10); at s = 1j: 10/(9 + 1j)
    np.testing.assert_allclose(
        np.squeeze(T(1j)), 10 / (9 + 1j), rtol=1e-6)


# LOOKS WRONG: `prefix` is said to create "the names of the states", I would expect "the names of the inputs", because the junction has no states and the next sentence describes input names.

# NOT SETTLED: with an integer `inputs` (names already 'u[i]') combined with `dimension`, what are the input signal names and their ordering?
