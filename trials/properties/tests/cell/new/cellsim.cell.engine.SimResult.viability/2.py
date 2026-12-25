import numpy as np
import pytest

from cellsim.cell.engine import SimResult


def make_result(alive_weight):
    # Every matrix used here is square and symmetric (n_times == n_groups), so the
    # last row equals the last column. The expected values therefore do not depend
    # on which axis of alive_weight is time.
    w = np.array(alive_weight, dtype=float)
    assert w.ndim == 2 and np.array_equal(w, w.T)
    n = w.shape[0]
    return SimResult(
        t_h=np.arange(n, dtype=float) * 24.0,
        alive_weight=w,
        groups=np.arange(n),
        group_C_out=np.zeros((n, n)),
        mean_p53=np.zeros((n, n)),
        phase_frac=np.zeros((n, n, 4)),
        deaths=np.zeros((n, n)),
        final=None,
    )


BASE = [
    [100.0, 100.0, 200.0],
    [100.0, 150.0, 50.0],
    [200.0, 50.0, 20.0],
]


def test_ratio_of_final_weights_to_group_zero():
    v = make_result(BASE).viability()
    # final weights [200, 50, 20]; 200/200 = 1, 50/200 = 0.25, 20/200 = 0.1
    np.testing.assert_allclose(v, [1.0, 0.25, 0.1])


def test_returns_one_value_per_group():
    v = make_result(BASE).viability()
    # three groups give three values
    assert isinstance(v, np.ndarray)
    assert v.shape == (3,)


def test_group_zero_is_exactly_the_reference():
    w = [
        [9.0, 8.0, 7.0],
        [8.0, 6.0, 5.0],
        [7.0, 5.0, 3.0],
    ]
    v = make_result(w).viability()
    # final weights [7, 5, 3]; 7/7 = 1, 5/7, 3/7
    np.testing.assert_allclose(v, [1.0, 5.0 / 7.0, 3.0 / 7.0])


def test_groups_above_reference_are_not_clipped():
    w = [
        [1.0, 2.0, 10.0],
        [2.0, 3.0, 30.0],
        [10.0, 30.0, 15.0],
    ]
    v = make_result(w).viability()
    # final weights [10, 30, 15]; 10/10 = 1, 30/10 = 3, 15/10 = 1.5
    np.testing.assert_allclose(v, [1.0, 3.0, 1.5])


def test_only_final_weights_matter():
    changed = [
        [7.0, 900.0, 200.0],
        [900.0, 3.0, 50.0],
        [200.0, 50.0, 20.0],
    ]
    v = make_result(changed).viability()
    # same final weights as BASE, [200, 50, 20], so [1, 50/200, 20/200]
    np.testing.assert_allclose(v, [1.0, 0.25, 0.1])


@pytest.mark.parametrize("scale", [1e-3, 7.0, 1e6])
def test_independent_of_weight_scale(scale):
    v = make_result(np.array(BASE) * scale).viability()
    # (50*s)/(200*s) = 0.25 and (20*s)/(200*s) = 0.1
    np.testing.assert_allclose(v, [1.0, 0.25, 0.1])


def test_extinct_treated_group_has_zero_viability():
    w = [
        [10.0, 10.0, 80.0],
        [10.0, 10.0, 0.0],
        [80.0, 0.0, 40.0],
    ]
    v = make_result(w).viability()
    # final weights [80, 0, 40]; 80/80 = 1, 0/80 = 0, 40/80 = 0.5
    np.testing.assert_allclose(v, [1.0, 0.0, 0.5])


def test_four_groups():
    w = [
        [1.0, 2.0, 3.0, 8.0],
        [2.0, 4.0, 5.0, 4.0],
        [3.0, 5.0, 6.0, 2.0],
        [8.0, 4.0, 2.0, 1.0],
    ]
    v = make_result(w).viability()
    # final weights [8, 4, 2, 1]; 8/8, 4/8, 2/8, 1/8
    np.testing.assert_allclose(v, [1.0, 0.5, 0.25, 0.125])


def test_single_group_is_one():
    v = make_result([[42.0]]).viability()
    # 42/42 = 1
    np.testing.assert_allclose(v, [1.0])


def test_does_not_modify_alive_weight():
    result = make_result(BASE)
    result.viability()
    # computing a ratio is a query, so the stored weights stay as given
    np.testing.assert_array_equal(result.alive_weight, np.array(BASE))


# NOT SETTLED: the layout of alive_weight is not stated; is it (n_times, n_groups) or (n_groups, n_times)?
# NOT SETTLED: "group 0" could mean the first position or the entry labelled 0 in groups; which is the reference if groups is unordered or has no 0?
