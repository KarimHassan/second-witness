import numpy as np
import pytest

import control as ct
from control.statesp import ss

A = [[-1.0, -2.0], [3.0, -4.0]]
B = [[5.0], [7.0]]
C = [[6.0, 8.0]]
D = [[9.0]]


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def response(sys, s):
    """Evaluate C (sI - A)^-1 B + D from the returned matrices."""
    n = sys.A.shape[0]
    return sys.C @ np.linalg.solve(s * np.eye(n) - sys.A, sys.B) + sys.D


def test_four_matrices_are_stored_in_continuous_time():
    sys = ss(A, B, C, D)
    assert isinstance(sys, ct.StateSpace)
    close(sys.A, A)
    close(sys.B, B)
    close(sys.C, C)
    close(sys.D, D)
    assert sys.dt == 0  # documented default: continuous time


@pytest.mark.parametrize("dt", [0.5, True, None, 1e-12, 1e12])
def test_fifth_positional_argument_sets_timebase(dt):
    sys = ss(A, B, C, D, dt)
    if dt is None or dt is True:
        assert sys.dt is dt
    else:
        close(sys.dt, dt)
    close(sys.A, A)
    close(sys.B, B)


def test_dt_keyword_sets_timebase():
    sys = ss(A, B, C, D, dt=0.25)
    close(sys.dt, 0.25)


def test_siso_accepts_1d_b_c_and_scalar_d():
    sys = ss(A, [5.0, 7.0], [6.0, 8.0], 9.0)
    assert sys.B.shape == (2, 1)
    assert sys.C.shape == (1, 2)
    assert sys.D.shape == (1, 1)
    close(sys.B, B)
    close(sys.C, C)
    close(sys.D, D)


def test_string_matrices():
    sys = ss("-1 -2; 3 -4", "5; 7", "6 8", "9")
    close(sys.A, A)
    close(sys.B, B)
    close(sys.C, C)
    close(sys.D, D)


def test_mimo_dimensions_and_values():
    B2 = [[1.0, 2.0], [3.0, 4.0]]
    C3 = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    D32 = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    sys = ss(A, B2, C3, D32)
    assert (sys.nstates, sys.ninputs, sys.noutputs) == (2, 2, 3)
    close(sys.B, B2)
    close(sys.C, C3)
    close(sys.D, D32)


def test_very_small_values_give_very_small_response():
    sys = ss([[-2.0]], [[3e-12]], [[4.0]], [[5e-12]])
    close(sys.B, [[3e-12]])
    close(sys.D, [[5e-12]])
    # D - C B / A = 5e-12 + 4 * 3e-12 / 2 = 1.1e-11
    close(response(sys, 0), [[1.1e-11]])


def test_very_large_values_give_very_large_response():
    sys = ss([[-2.0]], [[3e12]], [[4.0]], [[5e12]])
    close(sys.B, [[3e12]])
    close(sys.D, [[5e12]])
    # D - C B / A = 5e12 + 4 * 3e12 / 2 = 1.1e13
    close(response(sys, 0), [[1.1e13]])


def test_tiny_coupling_state_is_not_removed_as_useless():
    sys = ss([[-1.0, 0.0], [0.0, -2.0]], [[1.0], [1e-12]], [[1.0, 1.0]], 0,
             remove_useless_states=True)
    assert sys.nstates == 2
    # 1/1 + 1e-12/2 = 1.0000000000005
    close(response(sys, 0), [[1.0000000000005]])
    close(np.sort(sys.B.ravel()), [1e-12, 1.0])


def test_remove_useless_states_drops_disconnected_state():
    sys = ss([[-1.0, 0.0], [0.0, 0.0]], [[2.0], [0.0]], [[3.0, 0.0]], 0,
             remove_useless_states=True)
    assert sys.nstates == 1
    # 3 * 2 / (1 + 1) = 3
    close(response(sys, 1.0), [[3.0]])


def test_remove_useless_states_setting_is_read_on_each_call(monkeypatch):
    args = ([[-1.0, 0.0], [0.0, 0.0]], [[2.0], [0.0]], [[3.0, 0.0]], 0)
    key = "statesp.remove_useless_states"
    monkeypatch.setitem(ct.config.defaults, key, False)
    assert ss(*args).nstates == 2  # both states kept
    monkeypatch.setitem(ct.config.defaults, key, True)
    assert ss(*args).nstates == 1  # 2 states - 1 disconnected = 1


def test_second_call_with_changed_matrix_and_dt():
    Bm = np.array([[5.0], [7.0]])
    first = ss(A, Bm, C, D)
    Bm[0, 0] = 50.0
    second = ss(A, Bm, C, D, 0.1)
    assert second is not first
    close(second.B, [[50.0], [7.0]])
    close(second.dt, 0.1)


def test_converting_state_space_creates_new_equal_system():
    original = ss(A, B, C, D, 0.1)
    copy = ss(original)
    assert copy is not original
    close(copy.A, A)
    close(copy.B, B)
    close(copy.C, C)
    close(copy.D, D)
    close(copy.dt, 0.1)


def test_convert_transfer_function():
    sys = ss(ct.tf([2.0], [1.0, 3.0]))
    assert isinstance(sys, ct.StateSpace)
    assert sys.dt == 0
    # 2 / (1 + 3) = 0.5
    close(response(sys, 1.0), [[0.5]])


def test_convert_discrete_transfer_function():
    sys = ss(ct.tf([1.0], [1.0, -0.5], 0.1))
    close(sys.dt, 0.1)
    # 1 / (2 - 0.5) = 2/3
    close(response(sys, 2.0), [[2.0 / 3.0]])


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_convert_transfer_function_with_extreme_gain(gain):
    sys = ss(ct.tf([2.0 * gain], [1.0, 3.0]))
    # 2 * gain / (1 + 3) = 0.5 * gain
    close(response(sys, 1.0), [[0.5 * gain]])


@pytest.mark.parametrize("pole", [1e-12, 1e12])
def test_convert_transfer_function_with_extreme_pole(pole):
    sys = ss(ct.tf([2.0], [1.0, pole]))
    # dc gain = 2 / pole: 2e12 for pole 1e-12, 2e-12 for pole 1e12
    close(response(sys, 0), [[2.0 / pole]])


def test_second_conversion_uses_new_transfer_function():
    first = ss(ct.tf([2.0], [1.0, 3.0]))
    second = ss(ct.tf([2.0], [1.0, 7.0]))
    close(response(first, 1.0), [[0.5]])    # 2 / (1 + 3)
    close(response(second, 1.0), [[0.25]])  # 2 / (1 + 7)


def test_default_signal_and_system_names():
    sys = ss(A, B, C, D)
    assert sys.input_labels == ["u[0]"]
    assert sys.output_labels == ["y[0]"]
    assert sys.state_labels == ["x[0]", "x[1]"]
    assert sys.name.startswith("sys[")


def test_explicit_signal_and_system_names():
    sys = ss(A, B, C, D, inputs=["force"], outputs=["pos"],
             states=["p", "v"], name="plant")
    assert sys.input_labels == ["force"]
    assert sys.output_labels == ["pos"]
    assert sys.state_labels == ["p", "v"]
    assert sys.name == "plant"


def test_signal_prefixes():
    sys = ss(A, B, C, D, input_prefix="in", output_prefix="out",
             state_prefix="z")
    assert sys.input_labels == ["in[0]"]
    assert sys.output_labels == ["out[0]"]
    assert sys.state_labels == ["z[0]", "z[1]"]


@pytest.mark.parametrize("matrices", [
    ([[1.0, 2.0]], B, C, D),            # A not square
    (A, [[1.0], [2.0], [3.0]], C, D),   # B has wrong row count
    (A, B, [[1.0, 2.0, 3.0]], D),       # C has wrong column count
    (A, B, C, [[1.0, 2.0]]),            # D has wrong column count
])
def test_inconsistent_sizes_raise_value_error(matrices):
    with pytest.raises(ValueError):
        ss(*matrices)


# NOT SETTLED: "states that have no effect on the input/output dynamics" has no precise criterion; should remove_useless_states also remove uncontrollable or unobservable states with nonzero A entries (e.g. A=diag(-1,-2), B=[1,0]), or only structurally disconnected ones?
