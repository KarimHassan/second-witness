import numpy as np
import pytest

import control
from control import tf
from control.statesp import StateSpace, ss


A2 = [[-1, -2], [3, -4]]
B2 = [[5], [7]]
C2 = [[6, 8]]
D2 = [[9]]


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def transfer(sys, s):
    """C (sI - A)^-1 B + D, computed from the returned matrices."""
    n = sys.A.shape[0]
    return sys.C @ np.linalg.solve(s * np.eye(n) - sys.A, sys.B) + sys.D


def test_four_matrices_are_stored():
    sys = ss(A2, B2, C2, D2)
    assert isinstance(sys, StateSpace)
    close(sys.A, A2)
    close(sys.B, B2)
    close(sys.C, C2)
    close(sys.D, D2)
    assert (sys.nstates, sys.ninputs, sys.noutputs) == (2, 1, 1)
    assert sys.dt == 0


def test_dc_gain_of_documented_example():
    sys = ss(A2, B2, C2, D2)
    # det(-A) = 1*4 - 2*(-3) = 10; (-A)^-1 = [[4, -2], [3, 1]] / 10
    # (-A)^-1 B = [4*5 - 2*7, 3*5 + 1*7] / 10 = [0.6, 2.2]
    # C * that + D = 6*0.6 + 8*2.2 + 9 = 30.2
    close(transfer(sys, 0), [[30.2]])


def test_mimo_dimensions_and_matrices():
    A = [[-1, 0], [0, -2]]
    B = [[1, 2, 3], [4, 5, 6]]
    C = [[1, 0], [0, 1]]
    D = [[0, 0, 1], [1, 0, 0]]
    sys = ss(A, B, C, D)
    assert (sys.nstates, sys.ninputs, sys.noutputs) == (2, 3, 2)
    close(sys.B, B)
    close(sys.D, D)


def test_siso_one_dimensional_b_c_and_scalar_d():
    sys = ss(A2, [5, 7], [6, 8], 9)
    close(sys.B, [[5], [7]])  # B is a column
    close(sys.C, [[6, 8]])    # C is a row
    close(sys.D, [[9]])


def test_string_matrices():
    sys = ss("-1 -2; 3 -4", "5; 7", "6 8", "9")
    close(sys.A, A2)
    close(sys.B, B2)
    close(sys.C, C2)
    close(sys.D, D2)


@pytest.mark.parametrize("dt", [True, 0.5, 1e-12, 1e12])
def test_fifth_argument_sets_timebase(dt):
    sys = ss(A2, B2, C2, D2, dt)
    if dt is True:
        assert sys.dt is True
    else:
        close(sys.dt, dt)
    assert sys.isdtime(strict=True)


def test_dt_keyword_none_is_unspecified():
    sys = ss(A2, B2, C2, D2, dt=None)
    assert sys.dt is None


def test_very_large_dc_gain():
    sys = ss([[-1e-12]], [[2]], [[3]], [[0]])
    close(sys.A, [[-1e-12]])
    # C * B / (-A) = 3 * 2 / 1e-12 = 6e12
    close(transfer(sys, 0), [[6e12]])


def test_very_small_dc_gain():
    sys = ss([[-1e12]], [[2]], [[3]], [[0]])
    close(sys.A, [[-1e12]])
    # 3 * 2 / 1e12 = 6e-12
    close(transfer(sys, 0), [[6e-12]])


def test_tiny_input_and_feedthrough_are_kept():
    sys = ss([[-2]], [[4e-12]], [[1]], [[5e-12]])
    close(sys.B, [[4e-12]])
    close(sys.D, [[5e-12]])
    # 1 * 4e-12 / 2 + 5e-12 = 7e-12
    close(transfer(sys, 0), [[7e-12]])


def test_convert_transfer_function():
    sys = ss(tf([2.0], [1, 3]))
    assert isinstance(sys, StateSpace)
    assert sys.nstates == 1
    assert sys.dt == 0
    # H(0) = 2 / 3
    close(transfer(sys, 0), [[2 / 3]])
    # H(1j) = 2 / (3 + 1j) = (6 - 2j) / 10
    close(transfer(sys, 1j), [[0.6 - 0.2j]])


def test_convert_second_order_transfer_function_scipy():
    sys = ss(tf([1, 2], [1, 4, 3]), method="scipy")
    # H(0) = 2 / 3
    close(transfer(sys, 0), [[2 / 3]])
    # H(1) = (1 + 2) / (1 + 4 + 3) = 3 / 8
    close(transfer(sys, 1), [[0.375]])


@pytest.mark.parametrize("num, expected", [
    (3e-12, 1.5e-12),  # 3e-12 / 2
    (3e12, 1.5e12),    # 3e12 / 2
])
def test_convert_transfer_function_extreme_gain(num, expected):
    sys = ss(tf([num], [1, 2]))
    close(transfer(sys, 0), [[expected]])


@pytest.mark.parametrize("pole, expected", [
    (1e-12, 1e12),  # 1 / 1e-12
    (1e12, 1e-12),  # 1 / 1e12
])
def test_convert_transfer_function_extreme_pole(pole, expected):
    sys = ss(tf([1], [1, pole]))
    close(transfer(sys, 0), [[expected]])


def test_convert_discrete_transfer_function_keeps_timebase():
    sys = ss(tf([1], [1, -0.5], 0.1))
    close(sys.dt, 0.1)
    # H(z=1) = 1 / (1 - 0.5) = 2
    close(transfer(sys, 1), [[2.0]])


def test_convert_state_space_creates_new_system():
    original = ss(A2, B2, C2, D2, 0.25)
    copy = ss(original)
    assert copy is not original
    close(copy.A, A2)
    close(copy.B, B2)
    close(copy.C, C2)
    close(copy.D, D2)
    close(copy.dt, 0.25)


def test_signal_and_system_names():
    sys = ss(A2, B2, C2, D2, inputs=["force"], outputs=["pos"],
             states=["p", "v"], name="plant")
    assert sys.input_labels == ["force"]
    assert sys.output_labels == ["pos"]
    assert sys.state_labels == ["p", "v"]
    assert sys.name == "plant"


def test_default_signal_names():
    sys = ss(A2, B2, C2, D2)
    assert sys.input_labels == ["u[0]"]
    assert sys.output_labels == ["y[0]"]
    assert sys.state_labels == ["x[0]", "x[1]"]


def test_signal_prefixes():
    sys = ss(A2, B2, C2, D2, input_prefix="in", output_prefix="out",
             state_prefix="z")
    assert sys.input_labels == ["in[0]"]
    assert sys.output_labels == ["out[0]"]
    assert sys.state_labels == ["z[0]", "z[1]"]


def test_remove_useless_states_keyword():
    A = [[-1, 0], [0, 0]]
    B = [[1], [0]]
    C = [[1, 0]]
    kept = ss(A, B, C, 0, remove_useless_states=False)
    removed = ss(A, B, C, 0, remove_useless_states=True)
    assert kept.nstates == 2
    assert removed.nstates == 1
    close(removed.A, [[-1]])
    close(removed.B, [[1]])
    close(removed.C, [[1]])


def test_remove_useless_states_keeps_weakly_coupled_state():
    sys = ss([[-1, 0], [0, -2]], [[1], [1e-12]], [[0, 1]], 0,
             remove_useless_states=True)
    # only the second state reaches the output: 1e-12 / 2 = 5e-13
    close(transfer(sys, 0), [[5e-13]])


def test_remove_useless_states_config_change_between_calls(monkeypatch):
    args = ([[-1, 0], [0, 0]], [[1], [0]], [[1, 0]], 0)
    key = "statesp.remove_useless_states"
    monkeypatch.setitem(control.config.defaults, key, False)
    assert ss(*args).nstates == 2
    monkeypatch.setitem(control.config.defaults, key, True)
    assert ss(*args).nstates == 1


def test_second_call_after_changing_input_matrix():
    A = np.array([[-2.0]])
    first = ss(A, [[1]], [[1]], [[0]])
    # 1 / 2 = 0.5
    close(transfer(first, 0), [[0.5]])
    A[0, 0] = -4.0
    second = ss(A, [[1]], [[1]], [[0]])
    close(second.A, [[-4]])
    # 1 / 4 = 0.25
    close(transfer(second, 0), [[0.25]])


def test_second_conversion_with_changed_source():
    first = ss(tf([2], [1, 3]))
    second = ss(tf([8], [1, 3]))
    # 2 / 3 and 8 / 3
    close(transfer(first, 0), [[2 / 3]])
    close(transfer(second, 0), [[8 / 3]])


@pytest.mark.parametrize("A, B, C, D", [
    ([[1, 2]], [[1]], [[1]], [[0]]),       # A not square
    (A2, [[1]], C2, D2),                   # B has wrong row count
    (A2, B2, [[1]], D2),                   # C has wrong column count
    (A2, B2, C2, [[1, 2]]),                # D has wrong column count
])
def test_inconsistent_sizes_raise(A, B, C, D):
    with pytest.raises(ValueError):
        ss(A, B, C, D)


# LOOKS WRONG: "Convert a linear system into space system form", expected "into state space form", since a word appears to be missing or misplaced.

# NOT SETTLED: what counts as a state with "no effect on the input/output dynamics" - should remove_useless_states also remove uncontrollable or unobservable states whose rows or columns are not all zero?
