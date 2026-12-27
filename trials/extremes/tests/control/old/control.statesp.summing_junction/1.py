import numpy as np
import pytest
import control as ct

from control.statesp import summing_junction


def assert_static(sys, ninputs, noutputs):
    assert isinstance(sys, ct.StateSpace)
    assert sys.nstates == 0
    assert sys.ninputs == ninputs
    assert sys.noutputs == noutputs
    assert np.asarray(sys.D).shape == (noutputs, ninputs)


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_integer_inputs_sum_with_default_names(count):
    sys = summing_junction(inputs=count)
    assert_static(sys, count, 1)
    # names are u[0] ... u[count-1]; output defaults to y
    assert list(sys.input_labels) == [f"u[{i}]" for i in range(count)]
    assert list(sys.output_labels) == ["y"]
    # y = u[0] + u[1] + ..., so every gain is +1
    np.testing.assert_allclose(sys.D, np.ones((1, count)))


def test_integer_inputs_with_prefix():
    sys = summing_junction(inputs=3, prefix="w")
    assert list(sys.input_labels) == ["w[0]", "w[1]", "w[2]"]
    np.testing.assert_allclose(sys.D, [[1, 1, 1]])


def test_single_string_input():
    sys = summing_junction(inputs="r", output="e")
    assert_static(sys, 1, 1)
    assert list(sys.input_labels) == ["r"]
    assert list(sys.output_labels) == ["e"]
    np.testing.assert_allclose(sys.D, [[1]])  # e = r


def test_list_of_positive_inputs():
    sys = summing_junction(inputs=["a", "b", "c"], output="total")
    assert_static(sys, 3, 1)
    assert list(sys.input_labels) == ["a", "b", "c"]
    assert list(sys.output_labels) == ["total"]
    np.testing.assert_allclose(sys.D, [[1, 1, 1]])  # total = a + b + c


def test_negated_input():
    sys = summing_junction(inputs=["r", "-y"], output="e")
    assert_static(sys, 2, 1)
    # the minus sign sets the gain and is not part of the signal name
    assert list(sys.input_labels) == ["r", "y"]
    np.testing.assert_allclose(sys.D, [[1, -1]])  # e = r - y


def test_all_inputs_negated():
    sys = summing_junction(inputs=["-a", "-b"])
    assert list(sys.input_labels) == ["a", "b"]
    assert list(sys.output_labels) == ["y"]
    np.testing.assert_allclose(sys.D, [[-1, -1]])  # y = -a - b


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_dimension_creates_elementwise_sum(dimension):
    sys = summing_junction(
        inputs=["r", "-y"], output="e", dimension=dimension)
    # 2 signals * dimension inputs; 1 signal * dimension outputs
    assert_static(sys, 2 * dimension, dimension)
    inputs = list(sys.input_labels)
    outputs = list(sys.output_labels)
    assert sorted(inputs) == sorted(
        f"{s}[{i}]" for s in ["r", "y"] for i in range(dimension))
    assert sorted(outputs) == sorted(f"e[{i}]" for i in range(dimension))
    D = np.asarray(sys.D)
    for i in range(dimension):
        for j in range(dimension):
            row = outputs.index(f"e[{i}]")
            same = 1 if i == j else 0
            # e[i] = r[i] - y[i], with no coupling between channels
            assert D[row, inputs.index(f"r[{j}]")] == pytest.approx(same)
            assert D[row, inputs.index(f"y[{j}]")] == pytest.approx(-same)


def test_system_name():
    sys = summing_junction(inputs=2, name="adder")
    assert sys.name == "adder"


def test_documented_feedback_example():
    P = ct.tf(1, [1, 0], inputs="u", outputs="y")
    C = ct.tf(10, [1, 1], inputs="e", outputs="u")
    sumblk = summing_junction(inputs=["r", "-y"], output="e")
    T = ct.interconnect([P, C, sumblk], inputs="r", outputs="y")
    assert (T.ninputs, T.noutputs, T.nstates) == (1, 1, 2)
    # PC = 10/(s^2 + s), so T = PC/(1 + PC) = 10/(s^2 + s + 10)
    # at s = 1j: 10/(-1 + 1j + 10) = 10/(9 + 1j)
    np.testing.assert_allclose(np.squeeze(T(1j)), 10 / (9 + 1j))


# LOOKS WRONG: `prefix` is said to create "the names of the states", I would expect "the names of the inputs", since the junction has no states and the next sentence describes input names.

# NOT SETTLED: integer `inputs` combined with `dimension` has no explicit signal name to index, so what should the input names and their ordering be?
