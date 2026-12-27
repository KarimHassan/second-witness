import numpy as np
import pytest

import control as ct
from control.statesp import StateSpace, summing_junction


def gain(sys, out_name, in_name):
    """Return the direct term from the named input to the named output."""
    i = sys.output_labels.index(out_name)
    j = sys.input_labels.index(in_name)
    return np.asarray(sys.D)[i, j]


def test_returns_static_statespace():
    sys = summing_junction(inputs=3)
    assert isinstance(sys, StateSpace)
    assert sys.nstates == 0  # documented: no states
    assert sys.ninputs == 3  # integer count 3
    assert sys.noutputs == 1  # one scalar sum


@pytest.mark.parametrize("count", [1, 2, 5])
def test_integer_inputs_default_names_and_unit_gains(count):
    sys = summing_junction(inputs=count)
    assert list(sys.input_labels) == [f"u[{i}]" for i in range(count)]
    assert list(sys.output_labels) == ["y"]  # documented default output
    # y = u[0] + ... + u[count-1], so every gain is +1
    np.testing.assert_allclose(sys.D, np.ones((1, count)))


def test_integer_inputs_with_prefix():
    sys = summing_junction(inputs=3, prefix="v")
    assert list(sys.input_labels) == ["v[0]", "v[1]", "v[2]"]
    np.testing.assert_allclose(sys.D, [[1, 1, 1]])  # y = v0 + v1 + v2


def test_single_string_input():
    sys = summing_junction(inputs="r")
    assert list(sys.input_labels) == ["r"]
    assert list(sys.output_labels) == ["y"]
    np.testing.assert_allclose(sys.D, [[1]])  # y = r


def test_list_inputs_with_sign_change():
    sys = summing_junction(inputs=["r", "-y"], output="e")
    assert list(sys.input_labels) == ["r", "y"]  # sign is not part of the name
    assert list(sys.output_labels) == ["e"]
    np.testing.assert_allclose(sys.D, [[1, -1]])  # e = r - y


def test_mixed_signs_preserve_list_order():
    sys = summing_junction(inputs=["-a", "b", "-c", "d"], output="s")
    assert list(sys.input_labels) == ["a", "b", "c", "d"]
    np.testing.assert_allclose(sys.D, [[-1, 1, -1, 1]])  # s = -a + b - c + d


def test_name_keyword():
    sys = summing_junction(inputs=2, name="adder")
    assert sys.name == "adder"


def test_dimension_creates_mimo_junction():
    sys = summing_junction(inputs=["r", "-d"], output="e", dimension=3)
    assert sys.nstates == 0
    assert sys.ninputs == 6  # 2 signals * dimension 3
    assert sys.noutputs == 3  # 1 signal * dimension 3
    assert sorted(sys.input_labels) == sorted(
        [f"{s}[{i}]" for s in ("r", "d") for i in range(3)])
    assert list(sys.output_labels) == ["e[0]", "e[1]", "e[2]"]
    for i in range(3):
        for k in range(3):
            # e[i] = r[i] - d[i]: +1 and -1 when i == k, otherwise 0
            assert gain(sys, f"e[{i}]", f"r[{k}]") == pytest.approx(int(i == k))
            assert gain(sys, f"e[{i}]", f"d[{k}]") == pytest.approx(-int(i == k))


def test_dimension_with_default_output_name():
    sys = summing_junction(inputs="r", dimension=2)
    assert list(sys.input_labels) == ["r[0]", "r[1]"]
    assert list(sys.output_labels) == ["y[0]", "y[1]"]
    np.testing.assert_allclose(sys.D, np.eye(2))  # y[i] = r[i]


def test_documented_interconnect_example():
    P = ct.tf(1, [1, 0], inputs="u", outputs="y")
    C = ct.tf(10, [1, 1], inputs="e", outputs="u")
    sumblk = summing_junction(inputs=["r", "-y"], output="e")
    T = ct.interconnect([P, C, sumblk], inputs="r", outputs="y")
    assert (T.ninputs, T.noutputs, T.nstates) == (1, 1, 2)
    # T = PC/(1+PC) = 10/(s^2 + s + 10); at s = 1j: 10/(-1 + 1j + 10) = 10/(9 + 1j)
    np.testing.assert_allclose(np.squeeze(T(1j)), 10 / (9 + 1j))


# LOOKS WRONG: `prefix` is said to create "the names of the states", I would expect the names of the inputs, because the junction has no states and the next sentence describes input names.

# NOT SETTLED: integer `inputs` combined with `dimension` has no stated naming scheme; should the names be like 'u[0][1]', flat 'u[i]', or something else?
# NOT SETTLED: with several inputs and `dimension` > 1, the order of the input vector is unstated; is it grouped by signal (r[0], r[1], d[0], d[1]) or by channel (r[0], d[0], r[1], d[1])?
