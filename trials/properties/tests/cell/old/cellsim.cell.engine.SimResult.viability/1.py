import numpy as np
import pytest

from cellsim.cell.engine import SimResult


def make_result(alive_weight):
    """Build a SimResult with alive_weight laid out as (time, group)."""
    alive = np.asarray(alive_weight, dtype=float)
    n_t, n_g = alive.shape
    return SimResult(
        t_h=np.arange(n_t, dtype=float),
        alive_weight=alive,
        groups=np.arange(n_g),
        group_C_out=np.zeros((n_t, n_g)),
        mean_p53=np.zeros((n_t, n_g)),
        phase_frac=np.zeros((n_t, n_g, 4)),
        deaths=np.zeros((n_t, n_g)),
        final=None,
    )


def test_final_weight_of_each_group_divided_by_group_zero():
    result = make_result([
        [100.0, 100.0, 100.0, 100.0],
        [200.0, 100.0, 50.0, 250.0],
    ])
    expected = np.array([
        1.0,   # 200 / 200
        0.5,   # 100 / 200
        0.25,  # 50 / 200
        1.25,  # 250 / 200
    ])
    np.testing.assert_allclose(result.viability(), expected)


def test_returns_one_value_per_group():
    result = make_result([
        [10.0, 10.0, 10.0],
        [20.0, 10.0, 5.0],
    ])
    assert np.shape(result.viability()) == (3,)  # 3 groups


def test_group_zero_is_one():
    result = make_result([
        [10.0, 30.0],
        [37.0, 11.0],
    ])
    assert result.viability()[0] == pytest.approx(1.0)  # 37 / 37


def test_only_final_time_point_is_used():
    result = make_result([
        [100.0, 100.0],
        [400.0, 40.0],
        [80.0, 60.0],
    ])
    expected = np.array([
        1.0,   # 80 / 80
        0.75,  # 60 / 80
    ])
    np.testing.assert_allclose(result.viability(), expected)


def test_reference_is_group_zero_not_largest_group():
    result = make_result([
        [10.0, 10.0, 10.0],
        [20.0, 80.0, 10.0],
    ])
    expected = np.array([
        1.0,  # 20 / 20
        4.0,  # 80 / 20
        0.5,  # 10 / 20
    ])
    np.testing.assert_allclose(result.viability(), expected)


def test_group_with_no_survivors_is_zero():
    result = make_result([
        [50.0, 50.0],
        [90.0, 0.0],
    ])
    expected = np.array([
        1.0,  # 90 / 90
        0.0,  # 0 / 90
    ])
    np.testing.assert_allclose(result.viability(), expected)


def test_single_group_is_one():
    result = make_result([
        [5.0],
        [12.0],
    ])
    np.testing.assert_allclose(result.viability(), [1.0])  # 12 / 12


def test_unchanged_when_all_weights_are_scaled():
    base = [
        [1.0, 1.0, 1.0],
        [8.0, 2.0, 6.0],
    ]
    expected = np.array([
        1.0,   # 8 / 8 = 8000 / 8000
        0.25,  # 2 / 8 = 2000 / 8000
        0.75,  # 6 / 8 = 6000 / 8000
    ])
    np.testing.assert_allclose(make_result(base).viability(), expected)
    np.testing.assert_allclose(
        make_result(np.array(base) * 1000.0).viability(), expected
    )


def test_does_not_modify_alive_weight():
    alive = np.array([
        [10.0, 10.0],
        [40.0, 30.0],
    ])
    result = make_result(alive.copy())
    result.viability()
    np.testing.assert_array_equal(result.alive_weight, alive)


# NOT SETTLED: the shape of alive_weight and the source of "final alive weight" are not given; is it the last row of a (time, group) array, as these tests assume, rather than something computed from `final`?
# NOT SETTLED: "group 0" could mean the first column or the group labelled 0 in `groups`; which is meant when they differ?
