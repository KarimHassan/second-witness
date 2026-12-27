import numpy as np
import pytest
from filterpy.kalman.kalman_filter import KalmanFilter

X = np.array([[2.0], [3.0]])
P = np.array([[4.0, 1.0], [1.0, 2.0]])
F = np.array([[1.0, 0.5], [0.0, 1.0]])
Q = np.array([[0.1, 0.02], [0.02, 0.3]])
B = np.array([[0.5], [2.0]])
U = np.array([[4.0]])

# F x = [1*2 + 0.5*3, 0*2 + 1*3] = [3.5, 3]
EXPECTED_X = np.array([[3.5], [3.0]])
# F P = [[4.5, 2], [1, 2]]; F P F' = [[5.5, 2], [2, 2]]
# F P F' + Q = [[5.6, 2.02], [2.02, 2.3]]
EXPECTED_P = np.array([[5.6, 2.02], [2.02, 2.3]])


def make_filter(scale=1.0):
    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.x = X * scale
    kf.P = P * scale**2
    kf.F = F.copy()
    kf.Q = Q * scale**2
    return kf


def check(result, x, p):
    got_x, got_p = result
    assert got_x.shape == x.shape
    assert got_p.shape == p.shape
    np.testing.assert_allclose(got_x, x, rtol=1e-9)
    np.testing.assert_allclose(got_p, p, rtol=1e-9)


def test_basic_prediction():
    check(make_filter().get_prediction(), EXPECTED_X, EXPECTED_P)


def test_control_input_with_passed_B():
    # B u = [0.5*4, 2*4] = [2, 8]; x = [3.5+2, 3+8] = [5.5, 11]
    check(make_filter().get_prediction(u=U, B=B),
          np.array([[5.5], [11.0]]), EXPECTED_P)


def test_control_input_uses_self_B():
    kf = make_filter()
    kf.B = B.copy()
    # x = [3.5 + 0.5*4, 3 + 2*4] = [5.5, 11]
    check(kf.get_prediction(u=U), np.array([[5.5], [11.0]]), EXPECTED_P)


def test_omitted_u_means_zero_control():
    kf = make_filter()
    kf.B = B.copy()
    # u defaults to 0, so B u = [0, 0] and x = F x = [3.5, 3]
    check(kf.get_prediction(), EXPECTED_X, EXPECTED_P)


def test_passed_F_overrides_self_F():
    F2 = np.array([[2.0, 0.0], [1.0, 1.0]])
    # F2 x = [2*2, 2+3] = [4, 5]
    x = np.array([[4.0], [5.0]])
    # F2 P = [[8, 2], [5, 3]]; F2 P F2' = [[16, 10], [10, 8]]; then add Q
    p = np.array([[16.1, 10.02], [10.02, 8.3]])
    check(make_filter().get_prediction(F=F2), x, p)


def test_passed_Q_overrides_self_Q():
    Q2 = np.array([[1.0, 0.5], [0.5, 2.0]])
    # [[5.5, 2], [2, 2]] + Q2 = [[6.5, 2.5], [2.5, 4]]
    p = np.array([[6.5, 2.5], [2.5, 4.0]])
    check(make_filter().get_prediction(Q=Q2), EXPECTED_X, p)


def test_scalar_Q_one_dimensional_state():
    kf = KalmanFilter(dim_x=1, dim_z=1)
    kf.x = np.array([[3.0]])
    kf.P = np.array([[5.0]])
    kf.F = np.array([[2.0]])
    # x = 2*3 = 6; P = 2*5*2 + 0.5 = 20.5
    check(kf.get_prediction(Q=0.5), np.array([[6.0]]), np.array([[20.5]]))


def test_fading_memory_alpha():
    kf = make_filter()
    kf.alpha = 1.02
    # Dan Simon: P = alpha^2 F P F' + Q, with alpha^2 = 1.0404
    # [0,0]: 1.0404*5.5 + 0.1 = 5.8222
    # [0,1]: 1.0404*2 + 0.02 = 2.1008
    # [1,1]: 1.0404*2 + 0.3 = 2.3808
    p = np.array([[5.8222, 2.1008], [2.1008, 2.3808]])
    check(kf.get_prediction(), EXPECTED_X, p)


def test_does_not_modify_object_or_inputs():
    kf = make_filter()
    kf.B = B.copy()
    names = ["x", "P", "F", "Q", "B", "x_prior", "P_prior", "x_post", "P_post"]
    before = {name: getattr(kf, name).copy() for name in names}
    u, f, q, b = U.copy(), F.copy(), Q.copy(), B.copy()
    kf.get_prediction(u=u, B=b, F=f, Q=q)
    for name in names:
        np.testing.assert_array_equal(getattr(kf, name), before[name])
    np.testing.assert_array_equal(u, U)
    np.testing.assert_array_equal(f, F)
    np.testing.assert_array_equal(q, Q)
    np.testing.assert_array_equal(b, B)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(scale):
    kf = make_filter(scale)
    # x scales with the unit: [5.5, 11] * scale
    x = np.array([[5.5], [11.0]]) * scale
    # P and Q scale with the unit squared: [[5.6, 2.02], [2.02, 2.3]] * scale^2
    p = EXPECTED_P * scale**2
    check(kf.get_prediction(u=U * scale, B=B), x, p)


def test_second_call_after_changing_x():
    kf = make_filter()
    check(kf.get_prediction(), EXPECTED_X, EXPECTED_P)
    kf.x = np.array([[1.0], [-1.0]])
    # F x = [1 + 0.5*(-1), -1] = [0.5, -1]
    check(kf.get_prediction(), np.array([[0.5], [-1.0]]), EXPECTED_P)


def test_second_call_after_changing_P():
    kf = make_filter()
    check(kf.get_prediction(), EXPECTED_X, EXPECTED_P)
    kf.P = 2 * P
    # 2*[[5.5, 2], [2, 2]] + Q = [[11.1, 4.02], [4.02, 4.3]]
    p = np.array([[11.1, 4.02], [4.02, 4.3]])
    check(kf.get_prediction(), EXPECTED_X, p)


def test_second_call_after_changing_alpha():
    kf = make_filter()
    check(kf.get_prediction(), EXPECTED_X, EXPECTED_P)
    kf.alpha = 2.0
    # 4*[[5.5, 2], [2, 2]] + Q = [[22.1, 8.02], [8.02, 8.3]]
    p = np.array([[22.1, 8.02], [8.02, 8.3]])
    check(kf.get_prediction(), EXPECTED_X, p)


def test_override_is_not_remembered_on_next_call():
    kf = make_filter()
    kf.get_prediction(F=2 * np.eye(2), Q=np.eye(2))
    check(kf.get_prediction(), EXPECTED_X, EXPECTED_P)


# LOOKS WRONG: the class docs list a compute_log_likelihood constructor parameter (default True), I would expect it in __init__ or not documented, because the signature shown is __init__(self, dim_x, dim_z).
# LOOKS WRONG: the example says f.R = 5 is allowed and then that "this must be a 2 dimensional array", I would expect one rule for scalars, because the two statements conflict.
# NOT SETTLED: a scalar Q with dim_x > 1 could mean Q times the identity or Q added to every element; which is intended?
