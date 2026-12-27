import re

import numpy as np
import pytest

from control import StateSpace, TransferFunction, ss, tf
from control.xferfcn import ss2tf

# Test points away from every pole used below
POINTS = [0.0, 1.0, 2.0, 0.5j, 3j, 1.0 + 2.0j]

A = [[-1, -2], [3, -4]]
B = [[5], [6]]
C = [[7, 8]]
D = [[9]]


def evaluate(sys, s, output=0, input=0):
    num = sys.num[output][input]
    den = sys.den[output][input]
    return np.polyval(num, s) / np.polyval(den, s)


def expected_example(s):
    # sI - A = [[s+1, 2], [-3, s+4]]
    # det = (s+1)(s+4) + 6 = s^2 + 5s + 10
    # adj = [[s+4, -2], [3, s+1]]
    # adj B = [5(s+4) - 12, 15 + 6(s+1)] = [5s+8, 6s+21]
    # C adj B = 7(5s+8) + 8(6s+21) = 83s + 224
    # + D det = 9s^2 + 45s + 90
    # numerator = 9s^2 + 128s + 314
    return (9 * s**2 + 128 * s + 314) / (s**2 + 5 * s + 10)


def check_example(result):
    assert isinstance(result, TransferFunction)
    assert result.ninputs == 1
    assert result.noutputs == 1
    for s in POINTS:
        np.testing.assert_allclose(
            evaluate(result, s), expected_example(s), rtol=1e-8)


def test_four_matrices_example():
    check_example(ss2tf(A, B, C, D))


def test_state_space_object_example():
    check_example(ss2tf(ss(A, B, C, D)))


def test_numpy_array_inputs():
    check_example(ss2tf(np.array(A), np.array(B), np.array(C), np.array(D)))


def test_string_inputs():
    check_example(ss2tf("-1, -2; 3, -4", "5; 6", "7, 8", "9"))


def test_first_order_strictly_proper():
    # G = 4 * 3 / (s + 2) = 12 / (s + 2)
    result = ss2tf([[-2]], [[3]], [[4]], [[0]])
    for s in POINTS:
        np.testing.assert_allclose(
            evaluate(result, s), 12 / (s + 2), rtol=1e-8)


def test_integrator():
    # G = 1 * 1 / (s - 0) = 1/s
    result = ss2tf([[0]], [[1]], [[1]], [[0]])
    for s in [1.0, 2.0, 0.5j, 1.0 + 2.0j]:
        np.testing.assert_allclose(evaluate(result, s), 1 / s, rtol=1e-8)


def test_single_input_two_outputs():
    # (sI - A)^-1 B = [1, s] / (s^2 + 3s + 2)
    # y1 = 1 / (s^2 + 3s + 2)
    # y2 = s / (s^2 + 3s + 2) + 1 = (s^2 + 4s + 2) / (s^2 + 3s + 2)
    result = ss2tf([[0, 1], [-2, -3]], [[0], [1]],
                   [[1, 0], [0, 1]], [[0], [1]])
    assert result.ninputs == 1
    assert result.noutputs == 2
    for s in POINTS:
        den = s**2 + 3 * s + 2
        np.testing.assert_allclose(
            evaluate(result, s, 0, 0), 1 / den, rtol=1e-8)
        np.testing.assert_allclose(
            evaluate(result, s, 1, 0), (s**2 + 4 * s + 2) / den, rtol=1e-8)


def test_mimo_channel_ordering():
    # (sI - A)^-1 = diag(1/(s+1), 1/(s+2))
    # C (sI - A)^-1 B, with B = [[1, 2], [3, 4]] and C = I:
    #   G11 = 1/(s+1), G12 = 2/(s+1)
    #   G21 = 3/(s+2), G22 = 4/(s+2)
    result = ss2tf(ss([[-1, 0], [0, -2]], [[1, 2], [3, 4]],
                      [[1, 0], [0, 1]], [[0, 0], [0, 0]]))
    assert result.ninputs == 2
    assert result.noutputs == 2
    for s in POINTS:
        expected = [[1 / (s + 1), 2 / (s + 1)],
                    [3 / (s + 2), 4 / (s + 2)]]
        for i in range(2):
            for j in range(2):
                np.testing.assert_allclose(
                    evaluate(result, s, i, j), expected[i][j],
                    rtol=1e-8, atol=1e-10)


def test_creates_new_object_and_leaves_original():
    sys = ss(A, B, C, D)
    result = ss2tf(sys)
    assert result is not sys
    assert isinstance(sys, StateSpace)
    np.testing.assert_array_equal(sys.A, A)
    np.testing.assert_array_equal(sys.B, B)
    np.testing.assert_array_equal(sys.C, C)
    np.testing.assert_array_equal(sys.D, D)


def test_discrete_time_system_stays_discrete():
    # G(z) = 1 / (z - 0.5)
    result = ss2tf(ss([[0.5]], [[1]], [[1]], [[0]], 0.1))
    assert result.dt == 0.1
    for z in [1.0, 2.0, 1j]:
        np.testing.assert_allclose(
            evaluate(result, z), 1 / (z - 0.5), rtol=1e-8)


def test_signal_names_kept_from_original():
    sys = ss(A, B, C, D, inputs=["force"], outputs=["position"])
    result = ss2tf(sys)
    assert result.input_labels == ["force"]
    assert result.output_labels == ["position"]


def test_signal_and_system_names_overridden():
    sys = ss(A, B, C, D, inputs=["force"], outputs=["position"])
    result = ss2tf(sys, inputs=["u_new"], outputs=["y_new"], name="plant")
    assert result.input_labels == ["u_new"]
    assert result.output_labels == ["y_new"]
    assert result.name == "plant"
    check_example(result)


def test_keyword_names_with_matrices():
    result = ss2tf(A, B, C, D, inputs="u_in", outputs="y_out", name="plant")
    assert result.input_labels == ["u_in"]
    assert result.output_labels == ["y_out"]
    assert result.name == "plant"
    check_example(result)


def test_generic_name_when_unspecified_from_matrices():
    result = ss2tf(A, B, C, D)
    assert re.fullmatch(r"sys\[\d+\]", result.name)


def test_generic_name_when_unspecified_from_system():
    result = ss2tf(ss(A, B, C, D, name="original"))
    assert re.fullmatch(r"sys\[\d+\]", result.name)


def test_transfer_function_argument_raises_type_error():
    with pytest.raises(TypeError):
        ss2tf(tf([1], [1, 1]))


def test_non_system_argument_raises_type_error():
    with pytest.raises(TypeError):
        ss2tf([[1, 2], [3, 4]])


@pytest.mark.parametrize("args", [(A, B), (A, B, C), (A, B, C, D, D)])
def test_invalid_number_of_arguments_raises_value_error(args):
    with pytest.raises(ValueError):
        ss2tf(*args)


@pytest.mark.parametrize("args", [
    ([[1, 2, 3], [4, 5, 6]], B, C, D),  # A not square
    (A, [[1], [2], [3]], C, D),         # B has 3 rows, A has 2
    (A, B, [[1, 2, 3]], D),             # C has 3 columns, A has 2
    (A, B, C, [[1, 2]]),                # D has 2 columns, B has 1
])
def test_inconsistent_matrix_sizes_raise_value_error(args):
    with pytest.raises(ValueError):
        ss2tf(*args)
