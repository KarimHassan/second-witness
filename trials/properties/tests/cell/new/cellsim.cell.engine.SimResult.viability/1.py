import numpy as np
import pytest

from cellsim.cell.engine import SimResult


def make_result(alive_weight):
    # Assumed layout: alive_weight[time, group], with group ids 0..G-1 in column order.
    w = np.array(alive_weight, dtype=float)
    n_t, n_g = w.shape
    return SimResult(
        t_h=np.arange(n_t, dtype=float),
        alive_weight=w,
        groups=np.arange(n_g),
        group_C_out=np.zeros((n_t, n_g)),
        mean_p53=np.zeros((n_t, n_g)),
        phase_frac=np.zeros((n_t, n_g, 4)),
        deaths=np.zeros((n_t, n_g)),
        final=None,
    )


def test_viability_is_final_weight_divided_by_group_zero():
    res = make_result([
        [100.0, 100.0, 100.0],
        [200.0, 150.0, 50.0],
    ])
    # [200/200, 150/200, 50/200] = [1.0, 0.75, 0.25]
    np.testing.assert_allclose(res.viability(), [1.0, 0.75, 0.25])


def test_viability_returns_one_value_per_group():
    res = make_result(np.full((6, 4), 10.0))
    out = res.viability()
    assert isinstance(out, np.ndarray)
    assert out.shape == (4,)  # 4 groups, 6 time points
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0, 1.0])  # each 10/10


def test_viability_uses_only_the_final_time_point():
    res = make_result([
        [10.0, 90.0],
        [70.0, 5.0],
        [40.0, 10.0],
    ])
    # final row: [40/40, 10/40] = [1.0, 0.25]
    np.testing.assert_allclose(res.viability(), [1.0, 0.25])


def test_viability_normalises_to_group_zero_not_to_the_maximum():
    res = make_result([
        [10.0, 10.0, 10.0],
        [20.0, 60.0, 30.0],
    ])
    # [20/20, 60/20, 30/20] = [1.0, 3.0, 1.5]
    np.testing.assert_allclose(res.viability(), [1.0, 3.0, 1.5])


def test_viability_is_not_normalised_to_each_groups_initial_weight():
    res = make_result([
        [100.0, 400.0],
        [200.0, 400.0],
    ])
    # relative to group 0 at the end: [200/200, 400/200] = [1.0, 2.0]
    np.testing.assert_allclose(res.viability(), [1.0, 2.0])


def test_viability_of_a_group_with_no_survivors_is_zero():
    res = make_result([
        [50.0, 50.0],
        [80.0, 0.0],
    ])
    # [80/80, 0/80] = [1.0, 0.0]
    np.testing.assert_allclose(res.viability(), [1.0, 0.0])


@pytest.mark.parametrize("scale", [1e-6, 3.0, 1e9])
def test_viability_is_independent_of_the_weight_unit(scale):
    w = np.array([[8.0, 8.0, 8.0], [16.0, 4.0, 12.0]])
    res = make_result(w * scale)
    # the scale cancels: [16/16, 4/16, 12/16] = [1.0, 0.25, 0.75]
    np.testing.assert_allclose(res.viability(), [1.0, 0.25, 0.75])


def test_viability_does_not_modify_alive_weight():
    res = make_result([[5.0, 5.0], [8.0, 2.0]])
    before = res.alive_weight.copy()
    first = res.viability()
    second = res.viability()
    np.testing.assert_array_equal(res.alive_weight, before)
    # [8/8, 2/8] = [1.0, 0.25] on both calls
    np.testing.assert_allclose(first, [1.0, 0.25])
    np.testing.assert_allclose(second, [1.0, 0.25])


# NOT SETTLED: the layout of alive_weight is not stated (these tests assume [time, group]); is time the first axis and group the second?
# NOT SETTLED: "group 0" could mean the first column or the entry labelled 0 in `groups`; which is the reference if `groups` is unordered or has no 0?
