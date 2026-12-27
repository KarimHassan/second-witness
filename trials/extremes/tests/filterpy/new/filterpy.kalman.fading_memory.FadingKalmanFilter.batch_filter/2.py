import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_scalar(alpha=1.0, x=0.0, P=1.0, Q=1.0, R=1.0):
    f = FadingKalmanFilter(alpha=alpha, dim_x=1, dim_z=1)
    f.x = np.array([[x]], dtype=float)
    f.P = np.array([[P]], dtype=float)
    f.Q = np.array([[Q]], dtype=float)
    f.R = np.array([[R]], dtype=float)
    f.F = np.array([[1.0]])
    f.H = np.array([[1.0]])
    return f


def make_cv():
    f = FadingKalmanFilter(alpha=1.0, dim_x=2, dim_z=1)
    f.x = np.array([[0.0], [0.0]])
    f.P = np.eye(2)
    f.Q = np.zeros((2, 2))
    f.R = np.array([[1.0]])
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    return f


def meas(*values):
    return [None if v is None else np.array([[v]], dtype=float) for v in values]


def check(result, means, covs, means_p, covs_p, rtol=1e-9):
    expected = (means, covs, means_p, covs_p)
    assert len(result) == 4
    for got, values in zip(result, expected):
        n = len(values)
        dim_x = 1 if np.ndim(values[0]) == 0 else len(values[0])
        columns = 1 if len(expected) and got is not None else 1
        if got is result[1] or got is result[3]:
            columns = dim_x
        want = np.array(values, dtype=float).reshape(n, dim_x, columns)
        assert np.shape(got) == want.shape
        np.testing.assert_allclose(got, want, rtol=rtol)


def test_predict_then_update_is_default():
    result = make_scalar().batch_filter(meas(4, 8))
    # step 1: P- = 1+1 = 2; K = 2/(2+1) = 2/3; x = 0 + 2/3*4 = 8/3; P = (1/3)*2 = 2/3
    # step 2: P- = 2/3+1 = 5/3; K = (5/3)/(8/3) = 5/8
    #         x = 8/3 + 5/8*(8-8/3) = 6; P = (3/8)*(5/3) = 5/8
    check(result,
          means=[8 / 3, 6],
          covs=[2 / 3, 5 / 8],
          means_p=[0, 8 / 3],
          covs_p=[2, 5 / 3])


def test_update_first():
    result = make_scalar().batch_filter(meas(4, 8), update_first=True)
    # step 1: K = 1/(1+1) = .5; x = 2; P = .5; predict: x = 2, P = .5+1 = 1.5
    # step 2: K = 1.5/2.5 = .6; x = 2+.6*(8-2) = 5.6; P = .4*1.5 = .6
    #         predict: x = 5.6, P = .6+1 = 1.6
    check(result,
          means=[2, 5.6],
          covs=[0.5, 0.6],
          means_p=[2, 5.6],
          covs_p=[1.5, 1.6])


def test_Rs_overrides_R_and_None_entry_uses_self_R():
    f = make_scalar()
    result = f.batch_filter(meas(4, 8), Rs=[np.array([[3.0]]), None])
    # step 1: P- = 2; K = 2/(2+3) = .4; x = 1.6; P = .6*2 = 1.2
    # step 2: P- = 2.2; K = 2.2/(2.2+1) = .6875
    #         x = 1.6+.6875*6.4 = 6; P = .3125*2.2 = .6875
    check(result,
          means=[1.6, 6],
          covs=[1.2, 0.6875],
          means_p=[0, 1.6],
          covs_p=[2, 2.2])


def test_two_states_with_missing_measurement():
    result = make_cv().batch_filter(meas(3, None))
    # step 1: P- = F F' = [[2,1],[1,1]]; S = 3; K = [2/3, 1/3]
    #         x = K*3 = [2,1]; P = P- - K S K' = [[2/3,1/3],[1/3,2/3]]
    # step 2: x- = F x = [3,1]; P- = F P F' = [[2,1],[1,2/3]]
    #         no measurement, so the posterior equals the prior
    check(result,
          means=[[2, 1], [3, 1]],
          covs=[[[2 / 3, 1 / 3], [1 / 3, 2 / 3]], [[2, 1], [1, 2 / 3]]],
          means_p=[[0, 0], [3, 1]],
          covs_p=[[[2, 1], [1, 1]], [[2, 1], [1, 2 / 3]]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_change_of_units(scale):
    var = scale ** 2
    f = make_scalar(P=var, Q=var, R=var)
    result = f.batch_filter(meas(4 * scale, 8 * scale))
    # same arithmetic as the default-order test; states scale by s, variances by s^2
    check(result,
          means=[8 / 3 * scale, 6 * scale],
          covs=[2 / 3 * var, 5 / 8 * var],
          means_p=[0, 8 / 3 * scale],
          covs_p=[2 * var, 5 / 3 * var])


def test_second_call_with_changed_R():
    f = make_scalar()
    f.batch_filter(meas(4, 8))
    f.x = np.array([[0.0]])
    f.P = np.array([[1.0]])
    f.R = np.array([[2.0]])
    result = f.batch_filter(meas(4, 8))
    # step 1: P- = 2; K = 2/4 = .5; x = 2; P = 1
    # step 2: P- = 2; K = .5; x = 2+.5*6 = 5; P = 1
    check(result,
          means=[2, 5],
          covs=[1, 1],
          means_p=[0, 2],
          covs_p=[2, 2])


def test_second_call_with_changed_measurements():
    f = make_scalar()
    f.batch_filter(meas(4, 8))
    f.x = np.array([[0.0]])
    f.P = np.array([[1.0]])
    result = f.batch_filter(meas(8, 4))
    # gains are unchanged: 2/3, 5/8
    # x1 = 2/3*8 = 16/3; x2 = 16/3 + 5/8*(4-16/3) = 9/2
    check(result,
          means=[16 / 3, 4.5],
          covs=[2 / 3, 5 / 8],
          means_p=[0, 16 / 3],
          covs_p=[2, 5 / 3])


def test_alpha_above_one_forgets_past():
    means, covs, means_p, covs_p = make_scalar(alpha=1.1).batch_filter(meas(4))
    # alpha = 1 gives P- = 2 and x = 8/3; fading memory must trust the past less
    assert covs_p[0, 0, 0] > 2
    assert 8 / 3 < means[0, 0, 0] < 4


# LOOKS WRONG: the attribute list names "S" twice, the second as "Inverse system uncertainty"; I would expect "SI" there, since one name cannot hold both S and its inverse.
# LOOKS WRONG: the means_predictions entry says "`means[k,:]` is the state at step `k`"; I would expect `means_predictions[k,:]`, the state after the prediction.
# LOOKS WRONG: zs is described as measurements at each time step `self.dt`; no dt attribute is documented for this class, so the reference should be removed or dt defined.

# NOT SETTLED: how alpha enters the predicted covariance; should it be P = alpha^2 F P F' + Q, alpha F P F' + Q, or something else?
