import re

import numpy as np
import pytest

from control import ss, tf
from control.xferfcn import TransferFunction, ss2tf

A = [[-1.0, -2.0], [3.0, -4.0]]
B = [[5.0], [6.0]]
C = [[7.0, 8.0]]
D = [[9.0]]

# det(sI - A) = (s+1)(s+4) - (-2)(3) = s^2 + 5s + 10
DEN = [1.0, 5.0, 10.0]
# adj(sI - A) = [[s+4, -2], [3, s+1]]
# adj * B = [5(s+4) - 12, 15 + 6(s+1)] = [5s+8, 6s+21]
# C * adj * B = 7(5s+8) + 8(6s+21) = 83s + 224
# NUM = 83s + 224 + 9(s^2 + 5s + 10) = 9s^2 + 128s + 314
NUM = [9.0, 128.0, 314.0]

POINTS = np.array([0.0, 0.5, 1j, 2.0 + 3j, 10j])


def evaluate(sys, s, i=0, j=0):
    return np.polyval(sys.num[i][j], s) / np.polyval(sys.den[i][j], s)


def expected_siso(s):
    return np.polyval(NUM, s) / np.polyval(DEN, s)


def check_coefficients(sys, num, den):
    got_num = np.trim_zeros(np.asarray(sys.num[0][0], dtype=float), "f")
    got_den = np.trim_zeros(np.asarray(sys.den[0][0], dtype=float), "f")
    lead = got_den[0]
    np.testing.assert_allclose(got_num / lead, num, rtol=1e-6)
    np.testing.assert_allclose(got_den / lead, den, rtol=1e-6)


def test_four_matrices_coefficients():
    result = ss2tf(A, B, C, D)
    assert isinstance(result, TransferFunction)
    assert (result.noutputs, result.ninputs) == (1, 1)
    check_coefficients(result, NUM, DEN)


def test_state_space_object_coefficients():
    result = ss2tf(ss(A, B, C, D))
    assert isinstance(result, TransferFunction)
    check_coefficients(result, NUM, DEN)


def test_string_matrices():
    result = ss2tf("-1 -2; 3 -4", "5; 6", "7 8", "9")
    check_coefficients(result, NUM, DEN)


def test_first_order_strictly_proper():
    # G = 4 * 3 / (s + 2) = 12 / (s + 2)
    result = ss2tf([[-2.0]], [[3.0]], [[4.0]], [[0.0]])
    check_coefficients(result, [12.0], [1.0, 2.0])


def test_mimo_channels():
    result = ss2tf([[-1, 0], [0, -2]], [[1, 0], [0, 1]],
                   [[1, 2], [3, 4]], [[0, 0], [0, 5]])
    assert (result.noutputs, result.ninputs) == (2, 2)
    s = POINTS
    expected = {
        (0, 0): 1 / (s + 1),        # C[0,0] / (s+1)
        (0, 1): 2 / (s + 2),        # C[0,1] / (s+2)
        (1, 0): 3 / (s + 1),        # C[1,0] / (s+1)
        (1, 1): 4 / (s + 2) + 5,    # C[1,1] / (s+2) + D[1,1]
    }
    for (i, j), value in expected.items():
        np.testing.assert_allclose(evaluate(result, s, i, j), value,
                                   rtol=1e-6)


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_scaled_gain_with_feedthrough(gain):
    # Scaling B and D by gain scales G by gain
    result = ss2tf(A, np.array(B) * gain, C, np.array(D) * gain)
    np.testing.assert_allclose(evaluate(result, POINTS),
                               gain * expected_siso(POINTS), rtol=1e-6)


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_scaled_gain_strictly_proper(gain):
    # G = gain * (83s + 224) / (s^2 + 5s + 10)
    result = ss2tf(ss(A, B, np.array(C) * gain, [[0.0]]))
    expected = (gain * np.polyval([83.0, 224.0], POINTS)
                / np.polyval(DEN, POINTS))
    np.testing.assert_allclose(evaluate(result, POINTS), expected, rtol=1e-6)


@pytest.mark.parametrize("k", [1e-12, 1e12])
def test_scaled_time_units(k):
    # C (sI - kA)^-1 kB + D = G(s / k), so the value at k*s is G(s)
    result = ss2tf(np.array(A) * k, np.array(B) * k, C, D)
    np.testing.assert_allclose(evaluate(result, k * POINTS),
                               expected_siso(POINTS), rtol=1e-6)


def test_second_call_with_changed_matrix():
    D_arr = np.array(D)
    first = ss2tf(A, B, C, D_arr)
    D_arr[0, 0] = 1.0
    second = ss2tf(A, B, C, D_arr)
    check_coefficients(first, NUM, DEN)
    # 83s + 224 + 1*(s^2 + 5s + 10) = s^2 + 88s + 234
    check_coefficients(second, [1.0, 88.0, 234.0], DEN)


def test_always_creates_new_system():
    sys_ss = ss(A, B, C, D)
    first = ss2tf(sys_ss)
    second = ss2tf(sys_ss)
    assert first is not sys_ss
    assert first is not second
    check_coefficients(second, NUM, DEN)


def test_signal_names_inherited_then_overridden():
    sys_ss = ss(A, B, C, D, inputs="force", outputs="position")
    inherited = ss2tf(sys_ss)
    assert inherited.input_labels == ["force"]
    assert inherited.output_labels == ["position"]
    renamed = ss2tf(sys_ss, inputs="u1", outputs="y1", name="plant")
    assert renamed.input_labels == ["u1"]
    assert renamed.output_labels == ["y1"]
    assert renamed.name == "plant"


def test_keywords_with_four_matrices():
    result = ss2tf(A, B, C, D, inputs=["a"], outputs=["b"], name="g")
    assert result.input_labels == ["a"]
    assert result.output_labels == ["b"]
    assert result.name == "g"


def test_generic_name_when_unspecified():
    result = ss2tf(A, B, C, D)
    assert re.fullmatch(r"sys\[\d+\]", result.name)


def test_discrete_time_system_stays_discrete():
    result = ss2tf(ss([[0.5]], [[1.0]], [[2.0]], [[0.0]], 0.1))
    assert result.dt == 0.1
    # G(z) = 2 / (z - 0.5)
    check_coefficients(result, [2.0], [1.0, -0.5])


def test_non_state_space_raises_type_error():
    with pytest.raises(TypeError):
        ss2tf(tf([1], [1, 1]))


@pytest.mark.parametrize("args", [(A, B), (A, B, C), (A, B, C, D, D)])
def test_wrong_number_of_arguments(args):
    with pytest.raises(ValueError):
        ss2tf(*args)


def test_inconsistent_sizes():
    with pytest.raises(ValueError):
        ss2tf(A, [[1.0], [2.0], [3.0]], C, D)
