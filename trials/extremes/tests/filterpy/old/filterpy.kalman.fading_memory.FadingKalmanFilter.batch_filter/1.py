import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_1d(alpha=1.0):
    f = FadingKalmanFilter(alpha=alpha, dim_x=1, dim_z=1)
    f.x = np.array([[0.0]])
    f.P = np.array([[1.0]])
    f.F = np.array([[1.0]])
    f.H = np.array([[1.0]])
    f.Q = np.array([[1.0]])
    f.R = np.array([[1.0]])
    return f


def make_2d(alpha=1.0):
    f = FadingKalmanFilter(alpha=alpha, dim_x=2, dim_z=1)
    f.x = np.array([[0.0], [0.0]])
    f.P = np.eye(2)
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.Q = np.zeros((2, 2))
    f.R = np.array([[1.0]])
    return f


def meas(*values):
    return [None if v is None else np.array([[float(v)]]) for v in values]


def check(result, means, covs, means_p, covs_p):
    expected = (means, covs, means_p, covs_p)
    assert len(result) == 4
    for actual, exp in zip(result, expected):
        exp = np.array(exp, dtype=float).reshape(-1, 1, 1)
        assert actual.shape == exp.shape
        np.testing.assert_allclose(actual, exp, rtol=1e-12, atol=1e-12)


def test_alpha_one_predict_then_update_matches_kalman():
    result = make_1d().batch_filter(meas(1, 2))
    check(
        result,
        # k0: K = 2/3, x = 0 + 2/3*(1-0) = 2/3
        # k1: K = (5/3)/(8/3) = 5/8, x = 2/3 + 5/8*(2-2/3) = 3/2
        means=[2 / 3, 3 / 2],
        # k0: (1-2/3)*2 = 2/3; k1: (1-5/8)*5/3 = 5/8
        covs=[2 / 3, 5 / 8],
        # k0: F*x0 = 0; k1: F*2/3 = 2/3
        means_p=[0, 2 / 3],
        # k0: 1+1 = 2; k1: 2/3+1 = 5/3
        covs_p=[2, 5 / 3],
    )


def test_alpha_one_update_first():
    result = make_1d().batch_filter(meas(1, 2), update_first=True)
    check(
        result,
        # k0: K = 1/(1+1) = 0.5, x = 0.5
        # k1: K = 1.5/2.5 = 0.6, x = 0.5 + 0.6*(2-0.5) = 1.4
        means=[0.5, 1.4],
        # k0: (1-0.5)*1 = 0.5; k1: (1-0.6)*1.5 = 0.6
        covs=[0.5, 0.6],
        # F = 1, so each prediction equals the preceding posterior
        means_p=[0.5, 1.4],
        # 0.5+1 = 1.5; 0.6+1 = 1.6
        covs_p=[1.5, 1.6],
    )


def test_missing_measurement_keeps_prediction():
    result = make_1d().batch_filter(meas(1, None, 2))
    check(
        result,
        # k0: 2/3; k1: no update, 2/3
        # k2: K = (8/3)/(11/3) = 8/11, x = 2/3 + 8/11*4/3 = 18/11
        means=[2 / 3, 2 / 3, 18 / 11],
        # k0: 2/3; k1: 2/3+1 = 5/3; k2: (3/11)*(8/3) = 8/11
        covs=[2 / 3, 5 / 3, 8 / 11],
        means_p=[0, 2 / 3, 2 / 3],
        # 1+1 = 2; 2/3+1 = 5/3; 5/3+1 = 8/3
        covs_p=[2, 5 / 3, 8 / 3],
    )


def test_Rs_overrides_R_and_none_entry_uses_self_R():
    Rs = [np.array([[2.0]]), None]
    result = make_1d().batch_filter(meas(1, 2), Rs=Rs)
    check(
        result,
        # k0: R=2, K = 2/(2+2) = 0.5, x = 0.5
        # k1: R=self.R=1, K = 2/3, x = 0.5 + 2/3*1.5 = 1.5
        means=[0.5, 1.5],
        # k0: 0.5*2 = 1; k1: (1/3)*2 = 2/3
        covs=[1, 2 / 3],
        means_p=[0, 0.5],
        # k0: 1+1 = 2; k1: 1+1 = 2
        covs_p=[2, 2],
    )


def test_two_state_constant_velocity():
    means, covs, means_p, covs_p = make_2d().batch_filter(meas(3))

    assert means.shape == (1, 2, 1)
    assert covs.shape == (1, 2, 2)
    assert means_p.shape == (1, 2, 1)
    assert covs_p.shape == (1, 2, 2)
    # F*[0,0] = [0,0]
    np.testing.assert_allclose(means_p[0], [[0], [0]], atol=1e-12)
    # F*I*F' + 0 = [[2,1],[1,1]]
    np.testing.assert_allclose(covs_p[0], [[2, 1], [1, 1]], atol=1e-12)
    # S = 2+1 = 3, K = [2/3, 1/3], x = K*3 = [2, 1]
    np.testing.assert_allclose(means[0], [[2], [1]], atol=1e-12)
    # P - K*H*P = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    np.testing.assert_allclose(
        covs[0], [[2 / 3, 1 / 3], [1 / 3, 2 / 3]], atol=1e-12
    )


@pytest.mark.parametrize("update_first", [False, True])
def test_batch_matches_step_by_step_with_fading(update_first):
    zs = meas(1, 3, None, 4, 7)
    batch = make_2d(alpha=1.05).batch_filter(zs, update_first=update_first)

    f = make_2d(alpha=1.05)
    for k, z in enumerate(zs):
        if update_first:
            f.update(z)
            post = (f.x.copy(), f.P.copy())
            f.predict()
            prior = (f.x.copy(), f.P.copy())
        else:
            f.predict()
            prior = (f.x.copy(), f.P.copy())
            f.update(z)
            post = (f.x.copy(), f.P.copy())
        for actual, exp in zip(batch, post + prior):
            np.testing.assert_allclose(actual[k], exp, rtol=1e-12, atol=1e-12)


def test_fading_memory_weights_new_measurement_more():
    plain = make_1d(alpha=1.0).batch_filter(meas(1, 2))
    fading = make_1d(alpha=1.5).batch_filter(meas(1, 2))

    # forgetting the past means less confidence in the prediction
    assert fading[3][0, 0, 0] > plain[3][0, 0, 0]
    # so the first estimate lies closer to z=1 than 2/3, without passing it
    assert 2 / 3 < fading[0][0, 0, 0] < 1


# LOOKS WRONG: K is documented as numpy.array(dim_x, dim_x), expected (dim_x, dim_z), because a Kalman gain maps a measurement residual to a state correction.
# LOOKS WRONG: S is listed twice, the second time as "Inverse system uncertainty", expected that entry to be named SI, because one attribute cannot hold both S and its inverse.
# LOOKS WRONG: batch_filter says zs are measurements at each time step `self.dt`, expected no reference to it, because the class documents no dt attribute.
# LOOKS WRONG: means_predictions and covariance_predictions are explained with `means[k,:]` and `covariance[k,:,:]`, expected their own names, because those two arrays hold the post-update values.

# NOT SETTLED: how alpha enters the predicted covariance: should it be alpha*F P F' + Q or alpha**2*F P F' + Q (or another form)?
