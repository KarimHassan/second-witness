import re

import numpy as np
import pytest

import control as ct
from control.statesp import StateSpace, ss


A2 = [[-1, -2], [3, -4]]
B2 = [[5], [7]]
C2 = [[6, 8]]
D2 = [[9]]


def response(sys, s):
    """Evaluate C (sI - A)^-1 B + D from the system matrices."""
    A = np.asarray(sys.A, dtype=float)
    B = np.asarray(sys.B, dtype=float)
    C = np.asarray(sys.C, dtype=float)
    D = np.asarray(sys.D, dtype=float)
    n = A.shape[0]
    if n == 0:
        return D
    return C @ np.linalg.solve(s * np.eye(n) - A, B) + D


def assert_matrices(sys, A, B, C, D):
    for actual, expected in ((sys.A, A), (sys.B, B), (sys.C, C), (sys.D, D)):
        expected = np.asarray(expected, dtype=float)
        assert np.shape(actual) == expected.shape
        np.testing.assert_allclose(actual, expected)


def test_four_matrices_give_continuous_state_space():
    sys = ss(A2, B2, C2, D2)
    assert isinstance(sys, StateSpace)
    assert_matrices(sys, A2, B2, C2, D2)
    assert sys.dt == 0  # documented default: continuous time
    assert (sys.nstates, sys.ninputs, sys.noutputs) == (2, 1, 1)


def test_documented_example_dc_gain():
    sys = ss(A2, B2, C2, D2)
    # det(-A) = 1*4 - 2*(-3) = 10; (-A)^-1 B = [4*5 - 2*7, 3*5 + 1*7]/10
    # = [0.6, 2.2]; C*that + D = 6*0.6 + 8*2.2 + 9 = 30.2
    np.testing.assert_allclose(response(sys, 0), [[30.2]])


def test_mimo_matrix_dimensions_and_values():
    A = [[-1, 0], [0, -2]]
    B = [[1, 0, 2], [0, 1, 3]]
    C = [[1, 1], [2, 0]]
    D = [[0, 1, 0], [1, 0, 1]]
    sys = ss(A, B, C, D)
    assert_matrices(sys, A, B, C, D)
    assert (sys.nstates, sys.ninputs, sys.noutputs) == (2, 3, 2)


def test_siso_one_dimensional_b_c_and_scalar_d():
    sys = ss(A2, [5, 7], [6, 8], 9)
    # B is a 2x1 column, C is a 1x2 row, D is 1x1
    assert_matrices(sys, A2, B2, C2, D2)


@pytest.mark.parametrize("dt", [True, 0.5, None, 0])
def test_fifth_positional_argument_sets_timebase(dt):
    sys = ss(A2, B2, C2, D2, dt)
    assert_matrices(sys, A2, B2, C2, D2)
    if dt is None:
        assert sys.dt is None
    elif dt is True:
        assert sys.dt is True
    else:
        assert sys.dt == dt


def test_dt_keyword_sets_sampling_time():
    sys = ss(A2, B2, C2, D2, dt=0.25)
    assert sys.dt == 0.25


def test_convert_state_space_returns_new_equal_system():
    original = ss(A2, B2, C2, D2, 0.1)
    converted = ss(original)
    assert converted is not original
    assert isinstance(converted, StateSpace)
    assert_matrices(converted, A2, B2, C2, D2)
    assert converted.dt == 0.1


def test_convert_strictly_proper_transfer_function():
    sys = ss(ct.tf([2.0], [1.0, 3.0]))
    assert isinstance(sys, StateSpace)
    assert sys.dt == 0
    assert sys.nstates == 1
    np.testing.assert_allclose(response(sys, 0), [[2 / 3]])  # 2/(0+3)
    np.testing.assert_allclose(response(sys, 1), [[0.5]])  # 2/(1+3)


def test_convert_biproper_transfer_function():
    sys = ss(ct.tf([1.0, 2.0], [1.0, 1.0]))
    np.testing.assert_allclose(sys.D, [[1.0]])  # limit of (s+2)/(s+1) is 1
    np.testing.assert_allclose(response(sys, 0), [[2.0]])  # 2/1
    np.testing.assert_allclose(response(sys, 1), [[1.5]])  # 3/2


def test_convert_discrete_transfer_function_keeps_timebase():
    sys = ss(ct.tf([1.0], [1.0, -0.5], 0.1))
    assert sys.dt == 0.1
    np.testing.assert_allclose(response(sys, 2), [[2 / 3]])  # 1/(2-0.5)


def test_convert_transfer_function_with_scipy_method():
    sys = ss(ct.tf([1.0], [1.0, 3.0, 2.0]), method="scipy")
    assert sys.nstates == 2  # second-order, no common factors
    np.testing.assert_allclose(response(sys, 0), [[0.5]])  # 1/2
    np.testing.assert_allclose(response(sys, 1), [[1 / 6]])  # 1/(1+3+2)


def test_default_signal_names():
    sys = ss(A2, [[1, 0], [0, 1]], [[1, 0], [0, 1]], [[0, 0], [0, 0]])
    assert sys.input_labels == ["u[0]", "u[1]"]
    assert sys.output_labels == ["y[0]", "y[1]"]
    assert sys.state_labels == ["x[0]", "x[1]"]


def test_named_signals_and_system_name():
    sys = ss(A2, B2, C2, D2, inputs=["force"], outputs=["pos"],
             states=["p", "v"], name="plant")
    assert sys.input_labels == ["force"]
    assert sys.output_labels == ["pos"]
    assert sys.state_labels == ["p", "v"]
    assert sys.name == "plant"


def test_single_string_signal_names():
    sys = ss(A2, B2, C2, D2, inputs="force", outputs="pos")
    assert sys.input_labels == ["force"]
    assert sys.output_labels == ["pos"]


def test_signal_prefixes():
    sys = ss(A2, B2, C2, D2, input_prefix="in", output_prefix="out",
             state_prefix="z")
    assert sys.input_labels == ["in[0]"]
    assert sys.output_labels == ["out[0]"]
    assert sys.state_labels == ["z[0]", "z[1]"]


def test_generic_system_names_are_unique():
    first = ss(A2, B2, C2, D2)
    second = ss(A2, B2, C2, D2)
    assert re.fullmatch(r"sys\[\d+\]", first.name)
    assert re.fullmatch(r"sys\[\d+\]", second.name)
    assert first.name != second.name


def test_remove_useless_states_true():
    # second state has no coupling to the other state, input or output
    sys = ss([[-1, 0], [0, 0]], [[2], [0]], [[3, 0]], [[0]],
             remove_useless_states=True)
    assert sys.nstates == 1
    np.testing.assert_allclose(response(sys, 1), [[3.0]])  # 3*2/(1+1)


def test_remove_useless_states_false_keeps_all_states():
    sys = ss([[-1, 0], [0, 0]], [[2], [0]], [[3, 0]], [[0]],
             remove_useless_states=False)
    assert_matrices(sys, [[-1, 0], [0, 0]], [[2], [0]], [[3, 0]], [[0]])


@pytest.mark.parametrize("A, B, C, D", [
    ([[1, 2, 3], [4, 5, 6]], [[1], [1]], [[1, 1, 1]], [[0]]),  # A not square
    (A2, [[1], [1], [1]], C2, D2),  # B rows differ from number of states
    (A2, B2, [[1, 1, 1]], D2),  # C columns differ from number of states
    (A2, B2, C2, [[1, 1]]),  # D columns differ from number of inputs
    (A2, B2, C2, [[1], [1]]),  # D rows differ from number of outputs
])
def test_inconsistent_sizes_raise_value_error(A, B, C, D):
    with pytest.raises(ValueError):
        ss(A, B, C, D)


# NOT SETTLED: "states that have no effect on the input/output dynamics" for remove_useless_states could mean only structurally disconnected states or every uncontrollable or unobservable state; which states should be removed?
# NOT SETTLED: A, B, C, D may be a "string" but no format is given; what string syntax should be accepted?
