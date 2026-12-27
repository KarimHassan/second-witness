import numpy as np
import pytest
import control
from control.xferfcn import ss2tf


A2 = [[-1.0, -2.0], [3.0, -4.0]]
B2 = [[5.0], [6.0]]
C2 = [[7.0, 8.0]]
D2 = [[9.0]]

POINTS = [0.5, 2.0, 1.0j, 1.0 + 3.0j]


def example_value(s):
    # det(sI-A) = (s+1)(s+4) + 6 = s^2 + 5s + 10
    # adj(sI-A) B = [5(s+4) - 2*6, 3*5 + 6(s+1)] = [5s+8, 6s+21]
    # C adj B = 7(5s+8) + 8(6s+21) = 83s + 224
    # num = 83s + 224 + 9(s^2+5s+10) = 9s^2 + 128s + 314
    return (9 * s**2 + 128 * s + 314) / (s**2 + 5 * s + 10)


def check(sys, expected_fn, points=POINTS):
    got = np.array([complex(np.squeeze(sys(s))) for s in points])
    expected = np.array([complex(expected_fn(s)) for s in points])
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_four_matrices():
    result = ss2tf(A2, B2, C2, D2)
    assert isinstance(result, control.TransferFunction)
    check(result, example_value)


def test_state_space_object():
    sys_ss = control.ss(A2, B2, C2, D2)
    result = ss2tf(sys_ss)
    assert isinstance(result, control.TransferFunction)
    assert result is not sys_ss
    check(result, example_value)


def test_string_matrices():
    result = ss2tf("-1 -2; 3 -4", "5; 6", "7 8", "9")
    check(result, example_value)


def test_first_order():
    # G = 3*4/(s+2) + 0 = 12/(s+2)
    result = ss2tf([[-2.0]], [[3.0]], [[4.0]], [[0.0]])
    check(result, lambda s: 12 / (s + 2))


def test_mimo():
    A = [[-1.0, 0.0], [0.0, -2.0]]
    B = [[1.0, 0.0], [0.0, 1.0]]
    C = [[2.0, 3.0], [4.0, 5.0]]
    D = [[0.0, 1.0], [0.0, 0.0]]
    result = ss2tf(A, B, C, D)
    assert result.ninputs == 2
    assert result.noutputs == 2
    for s in POINTS:
        # G[i][j] = C[i][j]/(s + j + 1) + D[i][j]
        expected = np.array([[2 / (s + 1), 3 / (s + 2) + 1],
                             [4 / (s + 1), 5 / (s + 2)]])
        np.testing.assert_allclose(result(s), expected, rtol=1e-6, atol=0)


def test_very_small_gain():
    B = [[5e-12], [6e-12]]
    result = ss2tf(A2, B, C2, [[0.0]])
    # G = 1e-12 * (83s + 224)/(s^2 + 5s + 10)
    check(result, lambda s: 1e-12 * (83 * s + 224) / (s**2 + 5 * s + 10))


def test_very_large_gain():
    B = [[5e12], [6e12]]
    result = ss2tf(A2, B, C2, [[0.0]])
    # G = 1e12 * (83s + 224)/(s^2 + 5s + 10)
    check(result, lambda s: 1e12 * (83 * s + 224) / (s**2 + 5 * s + 10))


@pytest.mark.parametrize("k", [1e-12, 1e12])
def test_time_unit_scaling(k):
    A = k * np.array(A2)
    B = k * np.array(B2)
    result = ss2tf(A, B, C2, D2)
    # C (sI - kA)^-1 kB + D = G(s/k), so at s = k*p the value is G(p)
    got = np.array([complex(result(k * p)) for p in POINTS])
    expected = np.array([complex(example_value(p)) for p in POINTS])
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_second_call_with_changed_matrix():
    A = np.array(A2)
    B = np.array(B2)
    C = np.array(C2)
    D = np.array(D2)
    first = ss2tf(A, B, C, D)
    D[0, 0] = 11.0
    second = ss2tf(A, B, C, D)
    check(first, example_value)
    # D changes from 9 to 11, so G gains 11 - 9 = 2
    check(second, lambda s: example_value(s) + 2)


def test_second_call_with_new_names():
    sys_ss = control.ss(A2, B2, C2, D2, inputs=["u"], outputs=["y"])
    first = ss2tf(sys_ss, inputs=["a"], outputs=["b"], name="one")
    second = ss2tf(sys_ss)
    assert first.input_labels == ["a"]
    assert first.output_labels == ["b"]
    assert first.name == "one"
    assert second.input_labels == ["u"]
    assert second.output_labels == ["y"]
    check(second, example_value)


def test_names_with_matrices():
    result = ss2tf(A2, B2, C2, D2, inputs="force", outputs="position",
                   name="plant")
    assert result.input_labels == ["force"]
    assert result.output_labels == ["position"]
    assert result.name == "plant"
    check(result, example_value)


def test_discrete_time_system():
    sys_ss = control.ss([[0.5]], [[1.0]], [[2.0]], [[0.0]], 0.1)
    result = ss2tf(sys_ss)
    assert result.dt == 0.1
    # G(z) = 2*1/(z - 0.5)
    check(result, lambda z: 2 / (z - 0.5))


def test_non_state_space_raises_type_error():
    with pytest.raises(TypeError):
        ss2tf(control.tf([1.0], [1.0, 1.0]))


def test_wrong_number_of_arguments_raises_value_error():
    with pytest.raises(ValueError):
        ss2tf(A2, B2)


def test_inconsistent_sizes_raise_value_error():
    with pytest.raises(ValueError):
        ss2tf(A2, [[1.0], [2.0], [3.0]], C2, D2)
