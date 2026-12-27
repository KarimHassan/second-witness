import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_scalar(alpha=1.0):
    f = FadingKalmanFilter(alpha=alpha, dim_x=1, dim_z=1)
    f.x = np.array([[0.0]])
    f.P = np.array([[1.0]])
    f.F = np.array([[1.0]])
    f.H = np.array([[1.0]])
    f.Q = np.array([[1.0]])
    f.R = np.array([[1.0]])
    return f


def meas(*values):
    return [None if v is None else np.array([[float(v)]]) for v in values]


def check(result, means, covs, means_p, covs_p):
    n = len(means)
    for actual, expected in zip(result, (means, covs, means_p, covs_p)):
        assert np.asarray(actual).shape == (n, 1, 1)
        np.testing.assert_allclose(
            np.asarray(actual, dtype=float).ravel(), expected, rtol=1e-10)


def test_predict_then_update_is_default_and_matches_kalman_filter():
    result = make_scalar().batch_filter(meas(1, 2, 3))
    check(
        result,
        # x1 = 0 + 2/3*(1-0) = 2/3
        # x2 = 2/3 + 5/8*(2-2/3) = 3/2
        # x3 = 3/2 + 13/21*(3-3/2) = 17/7
        means=[2/3, 3/2, 17/7],
        # P1 = (1-2/3)*2 = 2/3
        # P2 = (1-5/8)*5/3 = 5/8
        # P3 = (1-13/21)*13/8 = 13/21
        covs=[2/3, 5/8, 13/21],
        # xp = previous posterior (F=1): 0, 2/3, 3/2
        means_p=[0, 2/3, 3/2],
        # Pp = previous P + Q: 1+1=2, 2/3+1=5/3, 5/8+1=13/8
        covs_p=[2, 5/3, 13/8],
    )


def test_update_first_order():
    result = make_scalar().batch_filter(meas(1, 2, 3), update_first=True)
    check(
        result,
        # x1 = 0 + 1/2*1 = 0.5
        # x2 = 0.5 + 0.6*(2-0.5) = 1.4
        # x3 = 1.4 + 8/13*(3-1.4) = 31/13
        means=[0.5, 1.4, 31/13],
        # P1 = (1-0.5)*1 = 0.5
        # P2 = (1-0.6)*1.5 = 0.6
        # P3 = (1-8/13)*1.6 = 8/13
        covs=[0.5, 0.6, 8/13],
        # F=1, so each prediction equals the posterior just computed
        means_p=[0.5, 1.4, 31/13],
        # Pp = P + Q: 0.5+1, 0.6+1, 8/13+1
        covs_p=[1.5, 1.6, 21/13],
    )


def test_missing_measurement_skips_update():
    result = make_scalar().batch_filter(meas(1, None, 3))
    check(
        result,
        # x1 = 2/3; x2 = x1 (no update)
        # x3 = 2/3 + 8/11*(3-2/3) = 26/11
        means=[2/3, 2/3, 26/11],
        # P1 = 2/3; P2 = prior = 2/3+1 = 5/3
        # P3 = (1-8/11)*8/3 = 8/11
        covs=[2/3, 5/3, 8/11],
        means_p=[0, 2/3, 2/3],
        # 1+1=2, 2/3+1=5/3, 5/3+1=8/3
        covs_p=[2, 5/3, 8/3],
    )


def test_per_step_R_and_none_uses_self_R():
    Rs = [np.array([[3.0]]), None, np.array([[1.0]])]
    result = make_scalar().batch_filter(meas(1, 2, 3), Rs=Rs)
    check(
        result,
        # K1 = 2/(2+3) = 0.4, x1 = 0.4
        # K2 = 2.2/(2.2+1) = 11/16, x2 = 0.4 + 11/16*1.6 = 1.5
        # K3 = (27/16)/(43/16) = 27/43, x3 = 1.5 + 27/43*1.5 = 105/43
        means=[0.4, 1.5, 105/43],
        # P1 = 0.6*2 = 1.2; P2 = 5/16*2.2 = 11/16; P3 = 16/43*27/16 = 27/43
        covs=[1.2, 11/16, 27/43],
        means_p=[0, 0.4, 1.5],
        # 1+1=2, 1.2+1=2.2, 11/16+1=27/16
        covs_p=[2, 2.2, 27/16],
    )


def test_two_state_position_velocity():
    f = FadingKalmanFilter(alpha=1.0, dim_x=2, dim_z=1)
    f.x = np.array([[0.0], [0.0]])
    f.P = np.eye(2)
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.Q = np.zeros((2, 2))
    f.R = np.array([[1.0]])

    means, covs, means_p, covs_p = f.batch_filter(meas(3))

    assert means.shape == (1, 2, 1)
    assert covs.shape == (1, 2, 2)
    assert means_p.shape == (1, 2, 1)
    assert covs_p.shape == (1, 2, 2)
    # xp = F*0 = 0
    np.testing.assert_allclose(means_p[0], [[0], [0]], atol=1e-12)
    # Pp = F*I*F' = [[2,1],[1,1]]
    np.testing.assert_allclose(covs_p[0], [[2, 1], [1, 1]])
    # S = 2+1 = 3, K = [2/3, 1/3], x = K*3 = [2, 1]
    np.testing.assert_allclose(means[0], [[2], [1]])
    # P = Pp - K*[2,1] = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    np.testing.assert_allclose(covs[0], [[2/3, 1/3], [1/3, 2/3]])


@pytest.mark.parametrize("alpha", [1.01, 2.0])
def test_fading_memory_weights_new_measurement_more(alpha):
    base = make_scalar(1.0).batch_filter(meas(10))
    faded = make_scalar(alpha).batch_filter(meas(10))

    # State prediction is F*x = 0 regardless of alpha
    assert faded[2][0, 0, 0] == pytest.approx(0.0)
    # Forgetting the past means a less certain prior than the alpha=1 value 2
    assert faded[3][0, 0, 0] > base[3][0, 0, 0]
    # so the estimate lies closer to z=10 than 2/3*10, without passing it
    assert base[0][0, 0, 0] < faded[0][0, 0, 0] < 10.0


# LOOKS WRONG: `S` is listed twice in the class attributes, and I would expect the second entry ("Inverse system uncertainty") to be `SI`, since one name cannot hold both S and its inverse.
# LOOKS WRONG: `means_predictions` is explained with "`means[k,:]` is the state at step `k`", where `means_predictions[k,:]` is expected, since `means` holds the post-update states.
# LOOKS WRONG: `zs` is described as measurements at each time step `self.dt`, but no `dt` attribute or constructor argument is documented.

# NOT SETTLED: How does `alpha` enter the predicted covariance (for example alpha*F P F' + Q or alpha**2*F P F' + Q)? The author should give the formula, as values for alpha > 1 are not tested exactly.
