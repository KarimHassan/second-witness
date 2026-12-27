import re

import numpy as np
import pytest

import control as ct
from control.xferfcn import ss2tf

A = [[-1, -2], [3, -4]]
B = [[5], [6]]
C = [[7, 8]]
D = [[9]]

POINTS = [0.5, 2.0, 1j, 1 + 3j]


def documented_example(s):
    # det(sI - A) = (s+1)(s+4) + 6 = s^2 + 5s + 10
    # adj(sI - A) B = [5(s+4) - 12, 15 + 6(s+1)] = [5s + 8, 6s + 21]
    # C adj(sI - A) B = 7(5s+8) + 8(6s+21) = 83s + 224
    # add 9 (s^2 + 5s + 10): 9s^2 + 128s + 314
    return (9 * s**2 + 128 * s + 314) / (s**2 + 5 * s + 10)


def check_response(sys, expected):
    for s in POINTS:
        value = np.asarray(sys(s, squeeze=False))
        np.testing.assert_allclose(value, expected(s), rtol=1e-9, atol=1e-9)


def example_expected(s):
    return np.array([[documented_example(s)]])


def test_four_matrices_give_transfer_function():
    sys = ss2tf(A, B, C, D)
    assert isinstance(sys, ct.TransferFunction)
    assert sys.ninputs == 1
    assert sys.noutputs == 1
    check_response(sys, example_expected)


def test_coefficients_of_documented_example():
    sys = ss2tf(A, B, C, D)
    num = np.asarray(sys.num[0][0], dtype=float)
    den = np.asarray(sys.den[0][0], dtype=float)
    lead = den[0]
    # denominator: s^2 + 5s + 10
    np.testing.assert_allclose(den / lead, [1, 5, 10], rtol=1e-9)
    # numerator: 9s^2 + 128s + 314
    np.testing.assert_allclose(num / lead, [9, 128, 314], rtol=1e-9)


def test_state_space_object_is_converted():
    sys_ss = ct.ss(A, B, C, D)
    sys = ss2tf(sys_ss)
    assert isinstance(sys, ct.TransferFunction)
    assert sys is not sys_ss
    check_response(sys, example_expected)


def test_string_matrices():
    sys = ss2tf("-1, -2; 3, -4", "5; 6", "7, 8", "9")
    check_response(sys, example_expected)


def test_mimo_channels_are_in_correct_positions():
    sys = ss2tf([[-1, 0], [0, -2]], [[1, 0], [0, 1]],
                [[1, 2], [3, 4]], [[0, 1], [0, 0]])
    assert sys.ninputs == 2
    assert sys.noutputs == 2

    def expected(s):
        # C diag(1/(s+1), 1/(s+2)) I + D
        return np.array([
            [1 / (s + 1), 2 / (s + 2) + 1],
            [3 / (s + 1), 4 / (s + 2)],
        ])

    check_response(sys, expected)


def test_non_square_system_dimensions_and_values():
    sys = ss2tf(ct.ss([[-3]], [[1, 2]], [[1], [4], [5]], np.zeros((3, 2))))
    assert sys.ninputs == 2
    assert sys.noutputs == 3

    def expected(s):
        # C B / (s+3) = [[1, 2], [4, 8], [5, 10]] / (s+3)
        return np.array([[1, 2], [4, 8], [5, 10]]) / (s + 3)

    check_response(sys, expected)


def test_discrete_time_system_keeps_timebase():
    sys = ss2tf(ct.ss([[0.5]], [[2]], [[3]], [[1]], 0.1))
    assert sys.dt == 0.1

    def expected(z):
        # 3 * 2 / (z - 0.5) + 1
        return np.array([[6 / (z - 0.5) + 1]])

    check_response(sys, expected)


def test_signal_names_are_inherited():
    sys_ss = ct.ss(A, B, C, D, inputs=["force"], outputs=["position"])
    sys = ss2tf(sys_ss)
    assert sys.input_labels == ["force"]
    assert sys.output_labels == ["position"]


def test_signal_and_system_names_can_be_overridden():
    sys_ss = ct.ss(A, B, C, D, inputs=["force"], outputs=["position"])
    sys = ss2tf(sys_ss, inputs=["u_new"], outputs=["y_new"], name="plant")
    assert sys.input_labels == ["u_new"]
    assert sys.output_labels == ["y_new"]
    assert sys.name == "plant"


def test_names_accepted_with_matrix_form():
    sys = ss2tf(A, B, C, D, inputs="a", outputs="b", name="from_matrices")
    assert sys.input_labels == ["a"]
    assert sys.output_labels == ["b"]
    assert sys.name == "from_matrices"


def test_generic_name_for_matrix_form():
    sys = ss2tf(A, B, C, D)
    assert re.fullmatch(r"sys\[\d+\]", sys.name)


def test_generic_name_for_converted_system():
    sys = ss2tf(ct.ss(A, B, C, D, name="original"))
    assert re.fullmatch(r"sys\[\d+\]", sys.name)


@pytest.mark.parametrize("args", [(A, B), (A, B, C), (A, B, C, D, D)])
def test_invalid_number_of_arguments(args):
    with pytest.raises(ValueError):
        ss2tf(*args)


@pytest.mark.parametrize("matrices", [
    ([[-1, -2]], B, C, D),
    (A, [[1], [2], [3]], C, D),
    (A, B, [[1, 2, 3]], D),
    (A, B, C, [[1, 2]]),
])
def test_inconsistent_matrix_sizes(matrices):
    with pytest.raises(ValueError):
        ss2tf(*matrices)


def test_transfer_function_input_raises_type_error():
    with pytest.raises(TypeError):
        ss2tf(ct.tf([1], [1, 1]))


def test_non_system_input_raises_type_error():
    with pytest.raises(TypeError):
        ss2tf("not a system")


# LOOKS WRONG: the four-matrix form says "For details see: `tf`", I would expect a reference to `ss`, because A, B, C, D are state-space matrices whose format `tf` does not describe.

# NOT SETTLED: uncontrollable or unobservable modes can be cancelled or kept as common factors; should the returned transfer function be a minimal realization?
