import re

import numpy as np
import pytest

from control import tf
from control.statesp import StateSpace, ss

A = [[-1, -2], [3, -4]]
B = [[5], [7]]
C = [[6, 8]]
D = [[9]]


def response(sys, s):
    """Evaluate C (sI - A)^-1 B + D from the documented state equations."""
    n = sys.A.shape[0]
    return sys.C @ np.linalg.solve(s * np.eye(n) - sys.A, sys.B) + sys.D


def assert_matrices(sys, a, b, c, d):
    for actual, expected in ((sys.A, a), (sys.B, b), (sys.C, c), (sys.D, d)):
        assert actual.shape == np.shape(expected)
        np.testing.assert_allclose(actual, expected)


def test_four_matrices_are_stored_in_continuous_time():
    sys = ss(A, B, C, D)
    assert isinstance(sys, StateSpace)
    assert_matrices(sys, A, B, C, D)
    assert sys.dt == 0  # documented default: continuous time


@pytest.mark.parametrize("dt", [0, 0.1, 2.5])
def test_fifth_argument_sets_numeric_timebase(dt):
    sys = ss(A, B, C, D, dt)
    assert_matrices(sys, A, B, C, D)
    assert sys.dt == dt


def test_dt_true_is_unspecified_sampling_time():
    assert ss(A, B, C, D, True).dt is True


def test_dt_none_is_unspecified_timebase():
    assert ss(A, B, C, D, None).dt is None


def test_siso_accepts_1d_b_c_and_scalar_d():
    sys = ss(A, [5, 7], [6, 8], 9)
    # B is a 2x1 column, C is a 1x2 row, D is 1x1
    assert_matrices(sys, A, B, C, D)


def test_matrices_given_as_strings():
    sys = ss("-1 -2; 3 -4", "5; 7", "6 8", "9")
    assert_matrices(sys, A, B, C, D)


def test_mimo_dimensions_are_preserved():
    a = [[-1, 0], [0, -2]]
    b = [[1, 2, 3], [4, 5, 6]]
    c = [[1, 0], [0, 1]]
    d = [[0, 0, 1], [0, 1, 0]]
    sys = ss(a, b, c, d)
    assert_matrices(sys, a, b, c, d)
    assert (sys.nstates, sys.ninputs, sys.noutputs) == (2, 3, 2)


def test_default_signal_names():
    sys = ss(A, B, C, D)
    assert sys.input_labels == ["u[0]"]
    assert sys.output_labels == ["y[0]"]
    assert sys.state_labels == ["x[0]", "x[1]"]


def test_explicit_signal_and_system_names():
    sys = ss(A, B, C, D, inputs=["force"], outputs=["position"],
             states=["p", "v"], name="plant")
    assert sys.input_labels == ["force"]
    assert sys.output_labels == ["position"]
    assert sys.state_labels == ["p", "v"]
    assert sys.name == "plant"


def test_signal_prefixes():
    sys = ss(A, B, C, D, input_prefix="in", output_prefix="out",
             state_prefix="z")
    assert sys.input_labels == ["in[0]"]
    assert sys.output_labels == ["out[0]"]
    assert sys.state_labels == ["z[0]", "z[1]"]


def test_generic_system_names_are_unique():
    first = ss(A, B, C, D)
    second = ss(A, B, C, D)
    assert re.fullmatch(r"sys\[\d+\]", first.name)
    assert re.fullmatch(r"sys\[\d+\]", second.name)
    assert first.name != second.name


def test_state_space_argument_creates_new_equal_system():
    original = ss(A, B, C, D, 0.5)
    copy = ss(original)
    assert copy is not original
    assert isinstance(copy, StateSpace)
    assert_matrices(copy, A, B, C, D)
    assert copy.dt == 0.5


def test_transfer_function_is_converted():
    sys = ss(tf([2.0], [1.0, 3.0]))
    assert isinstance(sys, StateSpace)
    assert sys.nstates == 1  # denominator s + 3 is first order
    np.testing.assert_allclose(sys.A, [[-3.0]])  # pole: s + 3 = 0
    np.testing.assert_allclose(sys.D, [[0.0]], atol=1e-12)  # strictly proper
    # G(0) = 2 / (0 + 3) = 2/3
    np.testing.assert_allclose(response(sys, 0), [[2 / 3]])
    # G(1) = 2 / (1 + 3) = 0.5
    np.testing.assert_allclose(response(sys, 1), [[0.5]])


def test_transfer_function_with_feedthrough_using_scipy():
    sys = ss(tf([2.0, 1.0], [1.0, 3.0]), method="scipy")
    # (2s + 1)/(s + 3) tends to 2 as s grows
    np.testing.assert_allclose(sys.D, [[2.0]])
    # G(1) = (2 + 1) / (1 + 3) = 0.75
    np.testing.assert_allclose(response(sys, 1), [[0.75]])


def test_discrete_transfer_function_keeps_timebase():
    sys = ss(tf([1.0], [1.0, -0.5], 0.2))
    assert sys.dt == 0.2
    # G(z=1) = 1 / (1 - 0.5) = 2
    np.testing.assert_allclose(response(sys, 1), [[2.0]])


def test_useless_states_are_kept_by_default():
    sys = ss([[-1, 0], [0, -2]], [[1], [0]], [[1, 0]], [[0]])
    assert sys.nstates == 2


def test_remove_useless_states_removes_all_zero_state():
    sys = ss([[-1, 0], [0, 0]], [[1], [0]], [[1, 0]], [[0]],
             remove_useless_states=True)
    assert_matrices(sys, [[-1]], [[1]], [[1]], [[0]])


def test_remove_useless_states_removes_decoupled_stable_state():
    # The second state is not driven by u or x1, and does not reach y or x1,
    # so it has no effect on the input/output dynamics.
    sys = ss([[-1, 0], [0, -2]], [[1], [0]], [[1, 0]], [[0]],
             remove_useless_states=True)
    assert_matrices(sys, [[-1]], [[1]], [[1]], [[0]])


@pytest.mark.parametrize("a, b, c, d", [
    ([[1, 2, 3], [4, 5, 6]], B, C, D),      # A not square
    (A, [[1], [2], [3]], C, D),             # B has 3 rows, A has 2 states
    (A, B, [[1, 2, 3]], D),                 # C has 3 columns, A has 2 states
    (A, B, C, [[1, 2]]),                    # D has 2 inputs, B has 1
    (A, B, C, [[1], [2]]),                  # D has 2 outputs, C has 1
])
def test_inconsistent_sizes_raise_value_error(a, b, c, d):
    with pytest.raises(ValueError):
        ss(a, b, c, d)
