import numpy as np
import pytest

from filterpy.kalman.kalman_filter import batch_filter


def col(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def mat(value):
    return np.array([[value]], dtype=float)


def check(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def scalar_stack(*values):
    return np.array(values, dtype=float).reshape(-1, 1, 1)


def varying_model():
    return dict(
        x=col(1),
        P=mat(1),
        zs=[col(12), col(10)],
        Fs=[mat(2), mat(0.5)],
        Qs=[mat(1), mat(2)],
        Hs=[mat(1), mat(2)],
        Rs=[mat(5), mat(4)],
    )


def test_predict_then_update_with_time_varying_matrices():
    means, covs, means_p, covs_p = batch_filter(**varying_model())

    # prior0 = 2*1 = 2; prior1 = 0.5*7 = 3.5
    check(means_p, scalar_stack(2, 3.5))
    # P0- = 2*1*2 + 1 = 5; P1- = 0.25*2.5 + 2 = 2.625
    check(covs_p, scalar_stack(5, 2.625))
    # K0 = 5/(5+5) = 0.5; x0 = 2 + 0.5*(12-2) = 7
    # K1 = 2*2.625/(4*2.625+4) = 21/58; x1 = 3.5 + 21/58*(10-7) = 133/29
    check(means, scalar_stack(7, 133 / 29))
    # P0 = (1-0.5)*5 = 2.5; P1 = (1-2*21/58)*21/8 = 21/29
    check(covs, scalar_stack(2.5, 21 / 29))


def test_update_first_order():
    means, covs, means_p, covs_p = batch_filter(**varying_model(), update_first=True)

    # K0 = 1/(1+5) = 1/6; x0 = 1 + (12-1)/6 = 17/6
    # prior for step 1: x = 17/3, P = 13/3
    # K1 = 2*(13/3)/(4*13/3+4) = 13/32; x1 = 17/3 + 13/32*(10-34/3) = 41/8
    check(means, scalar_stack(17 / 6, 41 / 8))
    # P0 = (1-1/6)*1 = 5/6; P1 = (1-2*13/32)*13/3 = 13/16
    check(covs, scalar_stack(5 / 6, 13 / 16))
    # 2*17/6 = 17/3; 0.5*41/8 = 41/16
    check(means_p, scalar_stack(17 / 3, 41 / 16))
    # 4*5/6 + 1 = 13/3; 0.25*13/16 + 2 = 141/64
    check(covs_p, scalar_stack(13 / 3, 141 / 64))


def test_missing_measurement_skips_update():
    means, covs, means_p, covs_p = batch_filter(
        col(1), mat(1), [None, col(26)],
        Fs=[mat(2)] * 2, Qs=[mat(1)] * 2, Hs=[mat(1)] * 2, Rs=[mat(1)] * 2)

    # x0- = 2*1 = 2; x1- = 2*2 = 4
    check(means_p, scalar_stack(2, 4))
    # P0- = 4*1+1 = 5; P1- = 4*5+1 = 21
    check(covs_p, scalar_stack(5, 21))
    # step 0 has no update: 2; step 1: 4 + 21/22*(26-4) = 25
    check(means, scalar_stack(2, 25))
    # step 0: 5; step 1: (1-21/22)*21 = 21/22
    check(covs, scalar_stack(5, 21 / 22))


def test_missing_measurement_with_update_first():
    means, covs, means_p, covs_p = batch_filter(
        col(1), mat(1), [None],
        Fs=[mat(2)], Qs=[mat(1)], Hs=[mat(1)], Rs=[mat(1)],
        update_first=True)

    # no update, so the posterior is the initial state and covariance
    check(means, scalar_stack(1))
    check(covs, scalar_stack(1))
    # x = 2*1 = 2; P = 4*1+1 = 5
    check(means_p, scalar_stack(2))
    check(covs_p, scalar_stack(5))


def test_two_dimensional_state_update():
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    means, covs, means_p, covs_p = batch_filter(
        col(0, 0), np.eye(2), [mat(3)],
        Fs=[F], Qs=[np.zeros((2, 2))], Hs=[np.array([[1.0, 0.0]])], Rs=[mat(1)])

    # F*[0,0] = [0,0]
    check(means_p, [[[0], [0]]])
    # F*I*F' = [[2,1],[1,1]]
    check(covs_p, [[[2, 1], [1, 1]]])
    # S = 2+1 = 3; K = [2/3, 1/3]; x = K*3 = [2, 1]
    check(means, [[[2], [1]]])
    # P - K*H*P = [[2-4/3, 1-2/3], [1-2/3, 1-1/3]]
    check(covs, [[[2 / 3, 1 / 3], [1 / 3, 2 / 3]]])


def test_control_input_and_none_control_entry():
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.5], [1.0]])
    means, covs, means_p, covs_p = batch_filter(
        col(1, 2), np.eye(2), [None, None],
        Fs=[F, F], Qs=[np.zeros((2, 2))] * 2,
        Hs=[np.array([[1.0, 0.0]])] * 2, Rs=[mat(1)] * 2,
        Bs=[B, B], us=[mat(2), None])

    # step 0: F*[1,2] + B*2 = [3,2] + [1,2] = [4,4]
    # step 1: u is 0, so F*[4,4] = [8,4]
    expected_x = [[[4], [4]], [[8], [4]]]
    # F*I*F' = [[2,1],[1,1]]; F*that*F' = [[5,2],[2,1]]
    expected_P = [[[2, 1], [1, 1]], [[5, 2], [2, 1]]]
    check(means_p, expected_x)
    check(means, expected_x)
    check(covs_p, expected_P)
    check(covs, expected_P)


@pytest.mark.parametrize("update_first", [False, True])
def test_output_shapes(update_first):
    n, dim_x = 3, 2
    result = batch_filter(
        col(0, 0), np.eye(2), [mat(1), None, mat(2)],
        Fs=[np.eye(2)] * n, Qs=[np.eye(2)] * n,
        Hs=[np.array([[1.0, 0.0]])] * n, Rs=[mat(1)] * n,
        update_first=update_first)

    assert len(result) == 4
    means, covs, means_p, covs_p = result
    assert means.shape == (n, dim_x, 1)
    assert covs.shape == (n, dim_x, dim_x)
    assert means_p.shape == (n, dim_x, 1)
    assert covs_p.shape == (n, dim_x, dim_x)


@pytest.mark.parametrize("update_first", [False, True])
def test_saver_called_after_every_epoch(update_first):
    class CountingSaver:
        calls = 0

        def save(self):
            self.calls += 1

    saver = CountingSaver()
    batch_filter(**varying_model(), update_first=update_first, saver=saver)

    # two measurements, so two epochs
    assert saver.calls == 2


# LOOKS WRONG: a None entry in Bs makes the filter use `self.B`, I would expect a stated default such as no control, because this is a function with no `self`.
# LOOKS WRONG: the example calls `kf.batch_filter` without x or P and with Qs=None, I would expect `batch_filter(x, P, zs, Fs, Qs, Hs, Rs)` with a list for Qs, because the signature requires these arguments.
# LOOKS WRONG: the prediction outputs are explained with `means[k,:]` and `covariance[k,:,:]`, I would expect `means_predictions[k,:]` and `covariance_predictions[k,:,:]`, because the former are the post-update outputs.

# NOT SETTLED: the control matrix when Bs, or one of its entries, is None but a control input is given: should it be zero, identity or an error?
