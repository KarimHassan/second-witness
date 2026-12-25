import numpy as np
import pytest

from cellsim.cell.engine import SimResult


def make_result(alive_weight):
    # Assumes alive_weight is laid out as (time, group), with time matching t_h.
    alive_weight = np.asarray(alive_weight, dtype=float)
    n_t, n_g = alive_weight.shape
    return SimResult(
        t_h=np.arange(n_t, dtype=float),
        alive_weight=alive_weight,
        groups=np.arange(n_g),
        group_C_out=np.zeros(n_g),
        mean_p53=np.zeros((n_t, n_g)),
        phase_frac=np.zeros((n_t, n_g, 4)),
        deaths=np.zeros((n_t, n_g)),
        final=None,
    )


def test_viability_is_final_weight_divided_by_group_0():
    result = make_result([
        [100.0, 100.0, 100.0],
        [120.0, 90.0, 60.0],
        [200.0, 100.0, 50.0],
    ])
    # 200/200 = 1.0, 100/200 = 0.5, 50/200 = 0.25
    expected = np.array([1.0, 0.5, 0.25])
    np.testing.assert_allclose(result.viability(), expected)


def test_viability_has_one_value_per_group():
    result = make_result([
        [10.0, 10.0, 10.0, 10.0],
        [8.0, 6.0, 4.0, 2.0],
    ])
    # 4 groups -> shape (4,)
    assert np.shape(result.viability()) == (4,)


def test_viability_uses_final_time_not_earlier_times():
    result = make_result([
        [50.0, 500.0],
        [60.0, 300.0],
        [80.0, 20.0],
    ])
    # final row: 80/80 = 1.0, 20/80 = 0.25
    expected = np.array([1.0, 0.25])
    np.testing.assert_allclose(result.viability(), expected)


def test_viability_is_relative_to_each_groups_final_weight_not_its_initial_weight():
    result = make_result([
        [100.0, 400.0],
        [50.0, 100.0],
    ])
    # 50/50 = 1.0, 100/50 = 2.0
    expected = np.array([1.0, 2.0])
    np.testing.assert_allclose(result.viability(), expected)


def test_viability_can_exceed_one_and_is_not_normalised_to_the_maximum():
    result = make_result([
        [1.0, 1.0, 1.0],
        [4.0, 10.0, 2.0],
    ])
    # 4/4 = 1.0, 10/4 = 2.5, 2/4 = 0.5
    expected = np.array([1.0, 2.5, 0.5])
    np.testing.assert_allclose(result.viability(), expected)


def test_viability_of_group_with_no_survivors_is_zero():
    result = make_result([
        [30.0, 30.0],
        [45.0, 0.0],
    ])
    # 45/45 = 1.0, 0/45 = 0.0
    expected = np.array([1.0, 0.0])
    np.testing.assert_allclose(result.viability(), expected)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e9])
def test_viability_does_not_depend_on_the_scale_of_the_weights(scale):
    result = make_result(np.array([
        [8.0, 8.0, 8.0],
        [16.0, 12.0, 4.0],
    ]) * scale)
    # 16/16 = 1.0, 12/16 = 0.75, 4/16 = 0.25; the common scale cancels
    expected = np.array([1.0, 0.75, 0.25])
    np.testing.assert_allclose(result.viability(), expected)


def test_viability_with_single_group_is_one():
    result = make_result([
        [5.0],
        [3.0],
    ])
    # 3/3 = 1.0
    np.testing.assert_allclose(result.viability(), np.array([1.0]))


# NOT SETTLED: the layout of alive_weight is not given (these tests assume (time, group), last row = final); what are its axes, and does it hold one column per group or per cell, with `groups` mapping cells to groups?
